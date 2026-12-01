"""Regulatory RAG: BM25 retrieval over a curated corpus of PMLA Rules, RBI KYC Master
Direction paragraphs and the (simulated) bank's internal SOP.

BM25 is used deliberately: it is deterministic, explainable (you can show which
words matched), needs no embedding API, and runs offline.
"""
from __future__ import annotations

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
}
ALWAYS = "suspicious transaction str deadline principal officer disposition false positive tipping off"


def _tok(s: str):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower().replace("-", " ")) if w not in _STOP and len(w) > 1]


class RegIndex:
    def __init__(self, path: Path, k1=1.5, b=0.75):
        self.docs = json.loads(Path(path).read_text(encoding="utf-8"))
        self.k1, self.b = k1, b
        self.toks = [_tok(d["title"] + " " + d["text"] + " " + " ".join(d["tags"]) * 2) for d in self.docs]
        self.avgdl = sum(map(len, self.toks)) / len(self.toks)
        df = Counter()
        for t in self.toks:
            df.update(set(t))
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.tf = [Counter(t) for t in self.toks]
        self.by_id = {d["id"]: d for d in self.docs}

    def search(self, query: str, k=6):
        q = _tok(query)
        scores = []
        for i, tf in enumerate(self.tf):
            dl = len(self.toks[i])
            s, matched = 0.0, []
            for w in set(q):
                if w in tf:
                    f = tf[w]
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
                    matched.append(w)
            if s > 0:
                scores.append((s, i, matched))
        scores.sort(reverse=True)
        return [dict(self.docs[i], score=round(s, 2), matched_terms=sorted(m)) for s, i, m in scores[:k]]

    def for_rules(self, rule_ids: list[str], extra: str = "", k=7):
        """One retrieval pass per triggered rule, merged and de-duplicated, plus mandatory SOP docs."""
        seen, out = set(), []
        for rid in rule_ids:
            for d in self.search(RULE_QUERIES.get(rid, "") + " " + extra, k=3):
                if d["id"] not in seen:
                    seen.add(d["id"]); d["retrieved_for"] = rid; out.append(d)
        out = out[:k + 2]
        # Policy documents every triage must be grounded in, regardless of retrieval score
        for must in ("AWB-SOP-01", "AWB-SOP-04", "PMLR-3(1)(D)", "PMLR-8-STR", "KYC-MD-49"):
            if must not in seen:
                d = dict(self.by_id[must], score=0, matched_terms=[], retrieved_for="mandatory")
                out.append(d); seen.add(must)
        return out
