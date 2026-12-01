"""No-code monitoring rules: a small, safe JSON rule language (no code is ever executed from user input).

A rule = filter the transactions -> measure them over a rolling window -> alert if the measure crosses a threshold.
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pandas as pd

from detection import RuleHit
from util import inr

MEASURES = {"count": "Number of matching transactions", "sum": "Total amount of matching transactions",
            "distinct_counterparties": "Number of different counterparties", "max_single": "Largest single transaction"}
CHANNELS = ["CASH", "UPI", "IMPS", "NEFT", "RTGS", "CHEQUE", "ATM", "SWIFT_IN", "CARD", "INTERNAL", "OTHER"]

TEMPLATE = {
    "id": "C01", "name": "", "description": "",
    "filter": {"direction": "ANY", "channels": [], "min_amount": None, "max_amount": None,
               "counterparty_type": "ANY", "narration_contains": ""},
    "measure": "count", "window_days": 7, "threshold": 5, "severity": 3, "hard_stop": False,
    "regulation_hint": "",
}

NL_SYS = """You convert an AML compliance officer's plain-English monitoring rule into a JSON rule for a bank's
transaction monitoring engine. The engine can ONLY do this: filter transactions, then compute one measure over a
rolling window of N days per account, and alert when the measure is >= threshold.

Schema (return exactly these keys):
{"name": short name (max 60 chars),
 "description": one sentence restating the rule,
 "filter": {"direction": "CR" (money in) | "DR" (money out) | "ANY",
            "channels": list from ["CASH","UPI","IMPS","NEFT","RTGS","CHEQUE","ATM","SWIFT_IN","CARD","INTERNAL","OTHER"] or [] for all,
            "min_amount": number in rupees or null, "max_amount": number in rupees or null,
            "counterparty_type": "ANY" | "individual" | "company" | "foreign_entity",
            "narration_contains": a keyword or ""},
 "measure": "count" | "sum" | "distinct_counterparties" | "max_single",
 "window_days": integer 1-365,
 "threshold": number,
 "severity": 1-5 (5 = most serious),
 "hard_stop": true only for rules that should never be auto-closed (e.g. terrorism, sanctions, mule),
 "regulation_hint": 8-15 keywords to look up the relevant regulation,
 "cannot_express": "" or a short explanation if part of the request cannot be expressed in this schema}
Indian amounts: 1 lakh = 100000, 1 crore = 10000000. "Just below X" means max_amount slightly below X and
min_amount about 10% below X. Return JSON only."""


def validate(rule: dict) -> dict:
    r = json.loads(json.dumps(TEMPLATE))
    for k, v in (rule or {}).items():
        if k == "filter" and isinstance(v, dict):
            r["filter"].update({kk: vv for kk, vv in v.items() if kk in r["filter"]})
        elif k in r or k == "cannot_express":
            r[k] = v
    f = r["filter"]
    f["direction"] = f["direction"] if f["direction"] in ("CR", "DR", "ANY") else "ANY"
    f["channels"] = [c for c in (f.get("channels") or []) if c in CHANNELS]
    for key in ("min_amount", "max_amount"):
        try:
            f[key] = float(f[key]) if f[key] not in (None, "", "null") else None
        except (TypeError, ValueError):
            f[key] = None
    f["counterparty_type"] = f["counterparty_type"] if f["counterparty_type"] in (
        "ANY", "individual", "company", "foreign_entity", "self") else "ANY"
    f["narration_contains"] = str(f.get("narration_contains") or "")[:40]
    r["measure"] = r["measure"] if r["measure"] in MEASURES else "count"
    r["window_days"] = int(min(365, max(1, float(r.get("window_days") or 7))))
    r["threshold"] = float(r.get("threshold") or 1)
    r["severity"] = int(min(5, max(1, float(r.get("severity") or 3))))
    r["hard_stop"] = bool(r.get("hard_stop"))
    r["name"] = str(r.get("name") or "Custom rule")[:60]
    return r


def from_english(text: str, llm) -> dict:
    out, _ = llm.generate_json(NL_SYS, text)
    return validate(out)


def describe(r: dict) -> str:
    f = r["filter"]
    what = {"CR": "credits", "DR": "debits", "ANY": "transactions"}[f["direction"]]
    parts = [what]
    if f["channels"]:
        parts.append("via " + "/".join(f["channels"]))
    if f["min_amount"] is not None and f["max_amount"] is not None:
        parts.append(f"between {inr(f['min_amount'])} and {inr(f['max_amount'])}")
    elif f["min_amount"] is not None:
        parts.append(f"of {inr(f['min_amount'])} or more")
    elif f["max_amount"] is not None:
        parts.append(f"up to {inr(f['max_amount'])}")
    if f["counterparty_type"] != "ANY":
        parts.append(f"with {f['counterparty_type']} counterparties")
    if f["narration_contains"]:
        parts.append(f"narration containing '{f['narration_contains']}'")
    thr = inr(r["threshold"]) if r["measure"] in ("sum", "max_single") else f"{r['threshold']:g}"
    return f"Alert when {MEASURES[r['measure']].lower()} of {' '.join(parts)} reaches {thr} within {r['window_days']} day(s)."


def _filter(tx: pd.DataFrame, f: dict) -> pd.DataFrame:
    m = pd.Series(True, index=tx.index)
    if f["direction"] != "ANY":
        m &= tx.direction == f["direction"]
    if f["channels"]:
        m &= tx.channel.isin(f["channels"])
    if f["min_amount"] is not None:
        m &= tx.amount >= f["min_amount"]
    if f["max_amount"] is not None:
        m &= tx.amount <= f["max_amount"]
    if f["counterparty_type"] != "ANY":
        m &= tx.counterparty_type == f["counterparty_type"]
    if f["narration_contains"]:
        m &= tx.narration.astype(str).str.contains(f["narration_contains"], case=False, regex=False)
    return tx[m]


def evaluate(rule: dict, tx: pd.DataFrame) -> RuleHit | None:
    t = _filter(tx, rule["filter"]).sort_values("ts")
    if t.empty:
        return None
    w = timedelta(days=rule["window_days"])
    best_val, best_ids = None, []
    ts = t.ts.tolist()
    j = 0
    for i in range(len(t)):
        while j < len(t) and ts[j] < ts[i] + w:
            j += 1
        win = t.iloc[i:j]
        meas = rule["measure"]
        val = (len(win) if meas == "count" else win.amount.sum() if meas == "sum"
               else win.counterparty.replace("", pd.NA).dropna().nunique() if meas == "distinct_counterparties"
               else win.amount.max())
        if best_val is None or val > best_val:
            best_val, best_ids = val, win.txn_id.tolist()
    if best_val is None or best_val < rule["threshold"]:
        return None
    shown = inr(best_val) if rule["measure"] in ("sum", "max_single") else f"{best_val:g}"
    return RuleHit(rule["id"], rule["name"], rule["severity"], rule["hard_stop"], False,
                   f"{MEASURES[rule['measure']]} reached {shown} within {rule['window_days']} day(s) "
                   f"(threshold {rule['threshold']:g}). Custom rule: {describe(rule)}", best_ids[:60])


class RuleStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> list[dict]:
        try:
            return [validate(r) | {"id": r["id"]} for r in json.loads(self.path.read_text(encoding="utf-8"))]
        except Exception:
            return []

    def save_all(self, rules):
        self.path.write_text(json.dumps(rules, ensure_ascii=False, indent=1), encoding="utf-8")

    def add(self, rule):
        rules = self.load()
        n = max([int(r["id"][1:]) for r in rules if r["id"][1:].isdigit()] or [0]) + 1
        rule = validate(rule)
        rule["id"] = f"C{n:02d}"
        rules.append(rule)
        self.save_all(rules)
        return rule

    def remove(self, rid):
        self.save_all([r for r in self.load() if r["id"] != rid])
