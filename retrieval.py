"""Regulatory RAG: hybrid retrieval over the regulation library.

Two retrievers run side by side and are merged with Reciprocal Rank Fusion (RRF),
the same pattern banks use in production RAG:
  * BM25 keyword search  - exact terms ("10 lakh", "PEP"), explainable, works offline
  * Embedding search     - meaning-based, via Gemini embeddings (cosine similarity)
If no API key is set, the library falls back to BM25 alone.

The library = built-in clauses (regulations.json) + any documents the user uploads.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

_STOP = set("""a an the of to in and or for on by with is are be been shall must any all such as that which
this these those it its from at not no into under than other where when whether may can each per""".split())

RULE_QUERIES = {
    "R01": "structuring cash deposits below threshold 50000 fifty thousand connected transactions multiple small deposits across branches",
    "R02": "cash transactions monthly aggregate ten lakh ctr integrally connected reporting deadline 15th",
    "R03": "money mule pass-through rapid outflow many senders upi high turnover inconsistent with balance",
    "R04": "dormant inoperative reactivation foreign inward remittance rapid withdrawal source of funds wire transfer",
    "R05": "profile mismatch inconsistent with declared income ongoing due diligence source of funds large complex transactions",
    "R06": "pep politically exposed enhanced due diligence source of wealth family members close associates",
    "R07": "third party cheques deposit followed by cash withdrawals large amounts",
    "R08": "sanctions watchlist name match unsc screening uapa",
    "R09": "npo non-profit trust receipts ten lakh ntr reporting donations",
    "R10": "large cash withdrawal after credit source of funds unusual pattern no economic rationale",
}
MANDATORY = ("AWB-SOP-01", "AWB-SOP-04", "PMLR-3(1)(D)", "PMLR-8-STR", "KYC-MD-49")
RRF_K = 60


def _tok(s: str):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower().replace("-", " ")) if w not in _STOP and len(w) > 1]


def _doc_text(d):
    return f"{d['title']}. {d['text']}"


class EmbeddingCache:
    """Stores document vectors on disk so each chunk is embedded only once."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            self.data = {}

    @staticmethod
    def key(model, kind, text):
        return hashlib.sha1(f"{model}|{kind}|{text}".encode()).hexdigest()

    def get(self, k):
        return self.data.get(k)

    def put_many(self, items):
        self.data.update(items)
        self.path.write_text(json.dumps(self.data), encoding="utf-8")


class RegIndex:
    def __init__(self, docs: list[dict], k1=1.5, b=0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.toks = [_tok(d["title"] + " " + d["text"] + " " + " ".join(d.get("tags", [])) * 2) for d in self.docs]
        self.avgdl = sum(map(len, self.toks)) / max(len(self.toks), 1)
        df = Counter()
        for t in self.toks:
            df.update(set(t))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.toks]
        self.by_id = {d["id"]: d for d in self.docs}
        self.active = True
        self.vectors = None      # list aligned with self.docs, when embeddings are available
        self.embedder = None
        self.embed_model = None

    # ------------------------------------------------ embeddings
    def enable_embeddings(self, embedder, cache: EmbeddingCache):
        """embedder: object with .embed(texts, kind) -> (vectors, model_name). Embeds only uncached docs."""
        embedder.embed(["connection check"], kind="query")   # settles which embedding model works
        model = embedder.embed_model_hint
        missing, keys = [], []
        for d in self.docs:
            k = EmbeddingCache.key(model, "doc", _doc_text(d))
            keys.append(k)
            if cache.get(k) is None:
                missing.append((k, d))
        if missing:
            vecs, used = embedder.embed([_doc_text(d) for _, d in missing], kind="doc",
                                        titles=[d["title"] for _, d in missing])
            cache.put_many({k: v for (k, _), v in zip(missing, vecs)})
        self.vectors = [cache.get(k) for k in keys]
        self.embedder, self.embed_cache, self.embed_model = embedder, cache, model
        return len(missing)

    def _query_vec(self, q):
        k = EmbeddingCache.key(self.embed_model, "query", q)
        v = self.embed_cache.get(k)
        if v is None:
            v = self.embedder.embed([q], kind="query")[0][0]
            self.embed_cache.put_many({k: v})
        return v

    @property
    def mode(self):
        return "hybrid" if (self.vectors and self.active) else "keyword"

    # ------------------------------------------------ search
    def _bm25(self, query):
        q = _tok(query)
        out = []
        for i, tf in enumerate(self.tf):
            dl = len(self.toks[i])
            s, matched = 0.0, []
            for w in set(q):
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                    matched.append(w)
            if s > 0:
                out.append((s, i, matched))
        out.sort(reverse=True)
        return out

    def search(self, query: str, k=6):
        bm = self._bm25(query)
        bm_rank = {i: r for r, (_, i, _) in enumerate(bm)}
        bm_info = {i: (round(s, 2), sorted(m)) for s, i, m in bm}
        sem_rank, sem_score = {}, {}
        if self.vectors and self.active:
            qv = self._query_vec(query)
            sims = sorted(((sum(a * b for a, b in zip(qv, v)), i) for i, v in enumerate(self.vectors) if v),
                          reverse=True)
            sem_rank = {i: r for r, (_, i) in enumerate(sims)}
            sem_score = {i: round(s, 3) for s, i in sims}
        fused = []
        for i in set(bm_rank) | set(sem_rank):
            score = 0.0
            if i in bm_rank:
                score += 1 / (RRF_K + bm_rank[i] + 1)
            if i in sem_rank and sem_rank[i] < 15:   # only the semantic top-15 contribute
                score += 1 / (RRF_K + sem_rank[i] + 1)
            fused.append((score, i))
        fused.sort(reverse=True)
        res = []
        for s, i in fused[:k]:
            b, m = bm_info.get(i, (0, []))
            res.append(dict(self.docs[i], score=b, semantic=sem_score.get(i), rrf=round(s, 4), matched_terms=m,
                            method=self.mode))
        return res

    def for_rules(self, rule_ids: list[str], extra: str = "", k=7):
        """One retrieval pass per triggered rule, merged and de-duplicated, plus mandatory policy clauses."""
        seen, out = set(), []
        for rid in rule_ids:
            for d in self.search(RULE_QUERIES.get(rid, rid) + " " + extra, k=3):
                if d["id"] not in seen:
                    seen.add(d["id"]); d["retrieved_for"] = rid; out.append(d)
        out = out[:k + 2]
        for must in MANDATORY:
            if must not in seen and must in self.by_id:
                out.append(dict(self.by_id[must], score=0, matched_terms=[], retrieved_for="mandatory"))
                seen.add(must)
        return out
