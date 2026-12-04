"""Thin Gemini REST client with JSON mode, retries, model fallback and token accounting."""
from __future__ import annotations

import json
import re
import time

import requests

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Free-tier-friendly models first. The app tries the chosen model, then falls back down this list.
MODELS = ["gemini-flash-latest", "gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.1-flash-lite",
          "gemini-2.5-flash"]


class LLMError(Exception):
    pass


class GeminiClient:
    def __init__(self, api_key: str, model: str = MODELS[0], temperature: float = 0.2, timeout: int = 90,
                 min_interval: float = 1.0, think_budget: int = 512):
        self.api_key = api_key.strip()
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self.min_interval = min_interval  # crude throttle for free-tier RPM limits
        self._last = 0.0
        # Cap the model's hidden "thinking" so each call answers in seconds, not tens of seconds.
        self.think_budget = think_budget
        self._think_ok = True  # switched off automatically if a model rejects the setting
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "retries": 0}

    def _post(self, model, body):
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        return requests.post(API.format(model=model), json=body, timeout=self.timeout,
                             headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"})

    def generate(self, system: str, user: str, json_mode: bool = True) -> tuple[str, dict]:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": self.temperature},
        }
        if json_mode:
            body["generationConfig"]["responseMimeType"] = "application/json"
        if self._think_ok and self.think_budget is not None:
            body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": self.think_budget}
        models = [self.model] + [m for m in MODELS if m != self.model]
        last_err = None
        for model in models:
            for attempt in range(4):
                try:
                    r = self._post(model, body)
                except requests.RequestException as e:
                    last_err = f"network error: {e}"
                    self.usage["retries"] += 1
                    time.sleep(2 * (attempt + 1))
                    continue
                if r.status_code == 200:
                    data = r.json()
                    cands = data.get("candidates") or []
                    if not cands:
                        last_err = f"no candidates (blocked?): {str(data)[:300]}"
                        break
                    parts = cands[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    um = data.get("usageMetadata", {})
                    meta = {"model": model, "input_tokens": um.get("promptTokenCount", 0),
                            "output_tokens": um.get("candidatesTokenCount", 0) + um.get("thoughtsTokenCount", 0)}
                    self.usage["calls"] += 1
                    self.usage["input_tokens"] += meta["input_tokens"]
                    self.usage["output_tokens"] += meta["output_tokens"]
                    if model != self.model:
                        self.model = model  # remember the model that works
                    return text, meta
                if r.status_code in (429, 500, 503):
                    self.usage["retries"] += 1
                    delay = 5 * (attempt + 1)
                    m = re.search(r'"retryDelay":\s*"(\d+)', r.text)
                    if m:
                        delay = min(int(m.group(1)) + 1, 60)
                    last_err = f"{r.status_code}: {r.text[:200]}"
                    if r.status_code == 429 and "PerDay" in r.text:
                        break  # daily quota for this model gone; try next model
                    time.sleep(delay)
                    continue
                if r.status_code == 400 and "thinking" in r.text.lower() and "thinkingConfig" in body["generationConfig"]:
                    body["generationConfig"].pop("thinkingConfig", None)  # model doesn't accept it: retry without
                    self._think_ok = False
                    continue
                if r.status_code in (400, 401, 403):
                    msg = r.text[:300]
                    if "API key" in msg or r.status_code in (401, 403):
                        raise LLMError(f"API key rejected ({r.status_code}). Check the key. {msg}")
                    last_err = f"{r.status_code}: {msg}"
                    break
                last_err = f"{r.status_code}: {r.text[:200]}"  # 404 model not found etc.
                break
        raise LLMError(f"All models failed. Last error: {last_err}")

    def generate_json(self, system: str, user: str) -> tuple[dict, dict]:
        text, meta = self.generate(system, user, json_mode=True)
        return parse_json(text), meta

    # ------------------------------------------------ embeddings
    EMBED_MODELS = ["gemini-embedding-2", "gemini-embedding-001"]
    embed_model_hint = "gemini-embedding-2"

    def embed(self, texts: list[str], kind: str = "doc", titles: list[str] | None = None, dim: int = 768):
        """Returns (list of unit-length vectors, model used). kind = 'doc' or 'query'."""
        order = [self.embed_model_hint] + [m for m in self.EMBED_MODELS if m != self.embed_model_hint]
        last = None
        for model in order:
            try:
                vecs = []
                for start in range(0, len(texts), 50):
                    batch = texts[start:start + 50]
                    reqs = []
                    for j, t in enumerate(batch):
                        r = {"model": f"models/{model}", "output_dimensionality": dim}
                        if model == "gemini-embedding-2":
                            if kind == "query":
                                t = f"task: search result | query: {t}"
                            else:
                                ttl = (titles[start + j] if titles else None) or "none"
                                t = f"title: {ttl} | text: {t}"
                        else:
                            r["taskType"] = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
                        r["content"] = {"parts": [{"text": t}]}
                        reqs.append(r)
                    url = API.replace(":generateContent", ":batchEmbedContents").format(model=model)
                    for attempt in range(4):
                        resp = requests.post(url, json={"requests": reqs}, timeout=self.timeout,
                                             headers={"x-goog-api-key": self.api_key})
                        if resp.status_code in (429, 500, 503):
                            time.sleep(5 * (attempt + 1)); continue
                        break
                    if resp.status_code != 200:
                        raise LLMError(f"{model} {resp.status_code}: {resp.text[:200]}")
                    for e in resp.json().get("embeddings", []):
                        v = e.get("values", [])
                        n = sum(x * x for x in v) ** 0.5 or 1.0
                        vecs.append([x / n for x in v])
                if len(vecs) != len(texts):
                    raise LLMError(f"{model}: expected {len(texts)} vectors, got {len(vecs)}")
                self.embed_model_hint = model
                return vecs, model
            except (LLMError, requests.RequestException) as e:
                last = e
        raise LLMError(f"Embedding failed on all models. Last error: {last}")

    def ping(self) -> str:
        """Connection check. Tries every model; if Google is only rate-limiting, keeps
        waiting and retrying for up to about a minute before giving up."""
        deadline = time.time() + 75
        while True:
            last, limited, daily, wait = None, [], False, 10
            for model in [self.model] + [m for m in MODELS if m != self.model]:
                for think in (True, False):
                    cfg = {"maxOutputTokens": 20}
                    if think:
                        cfg["thinkingConfig"] = {"thinkingBudget": 0}
                    body = {"contents": [{"role": "user", "parts": [{"text": "Reply with the word ok."}]}],
                            "generationConfig": cfg}
                    try:
                        r = requests.post(API.format(model=model), json=body, timeout=30,
                                          headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"})
                    except requests.RequestException as e:
                        last = f"network error: {e}"
                        break
                    if r.status_code == 200:
                        self.model = model
                        return model
                    if r.status_code == 400 and think and "thinking" in r.text.lower():
                        continue  # this model needs thinking on; retry once without the setting
                    if r.status_code in (401, 403) or (r.status_code == 400 and "API key" in r.text):
                        raise LLMError(f"API key rejected ({r.status_code}). Check the key.")
                    if r.status_code == 429:
                        limited.append(model)
                        daily = daily or "PerDay" in r.text
                        m = re.search(r'"retryDelay":\s*"(\d+)', r.text)
                        if m:
                            wait = min(wait, int(m.group(1)) + 1)
                    last = f"{model}: {r.status_code}"
                    break  # try the next model
            busy = limited and not daily
            if not busy or time.time() + wait > deadline:
                break
            time.sleep(wait)  # only rate-limited: wait and try again, like the alert runs do
        if limited and daily:
            raise LLMError("Key works, but today's free quota is used up on every model. "
                           "Use a key from a new Google project, or try again tomorrow.")
        if limited:
            raise LLMError("Key works, but Google kept rate-limiting it for over a minute. Wait 2-3 minutes and try again.")
        raise LLMError(f"Could not reach a working model. Last reply: {last}")

def parse_json(text: str) -> dict:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if m:
            return json.loads(m.group(0))
        raise LLMError(f"Model did not return valid JSON: {text[:300]}")
