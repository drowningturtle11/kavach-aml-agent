"""Detection Agent: deterministic transaction-monitoring rules (the 'legacy TMS' layer).

Rules are intentionally broad, as real TMS scenarios are. They over-alert; the
agentic layer downstream is what separates genuine suspicion from noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import timedelta
from difflib import SequenceMatcher

import pandas as pd

from util import inr

LAKH = 100000


@dataclass
class RuleHit:
    rule_id: str
    name: str
    severity: int            # 1-5
    hard_stop: bool          # blocks auto-closure under the autonomy matrix
    reporting_only: bool     # a statutory reporting trigger (CTR/NTR), not suspicion by itself
    detail: str
    txn_ids: list = field(default_factory=list)


@dataclass
class Alert:
    alert_id: str
    cust_id: str
    customer_name: str
    priority: int
    hits: list
    window: str

    def to_dict(self):
        d = asdict(self)
        return d


RULES = {
    "R01": "Cash deposits just below Rs 50,000 (possible structuring)",
    "R02": "Monthly cash summation above Rs 10 lakh (CTR threshold)",
    "R03": "Rapid pass-through / fan-in fan-out (possible money mule)",
    "R04": "Dormant account reactivated with large credit",
    "R05": "Credits inconsistent with declared profile",
    "R06": "PEP account - large single credit",
    "R07": "Third-party cheques followed by large cash withdrawal",
    "R08": "Name similarity to watchlist entry",
    "R09": "NPO receipts above Rs 10 lakh in a month",
}


def _r01(tx):
    c = tx[(tx.direction == "CR") & (tx.channel == "CASH") & (tx.amount >= 45000) & (tx.amount < 50000)]
    if len(c) < 4:
        return None
    c = c.sort_values("ts")
    best = None
    for i in range(len(c)):
        w = c[(c.ts >= c.ts.iloc[i]) & (c.ts < c.ts.iloc[i] + timedelta(days=14))]
        if best is None or len(w) > len(best):
            best = w
    if len(best) < 4:
        return None
    return RuleHit("R01", RULES["R01"], 4, False, False,
                   f"{len(c)} cash deposits between Rs 45,000-49,999 in the window (peak {len(best)} in 14 days) "
                   f"across {c.branch.nunique()} branches; total {inr(c.amount.sum())}.",
                   c.txn_id.tolist()[:60])


def _r02(tx):
    cash = tx[tx.channel == "CASH"].copy()
    if cash.empty:
        return None
    cash["month"] = cash.ts.dt.to_period("M").astype(str)
    g = cash.groupby(["month", "direction"]).amount.sum()
    over = g[g > 10 * LAKH]
    if over.empty:
        return None
    parts = [f"{m} {d}: {inr(v)}" for (m, d), v in over.items()]
    ids = cash[cash.set_index(["month", "direction"]).index.isin(over.index)].txn_id.tolist()
    return RuleHit("R02", RULES["R02"], 2, False, True, "Cash summation above Rs 10 lakh - " + "; ".join(parts),
                   ids[:60])


def _r03(tx):
    cr = tx[tx.direction == "CR"]
    dr = tx[tx.direction == "DR"]
    if len(cr) < 15 or cr.amount.sum() < 3 * LAKH:
        return None
    senders = cr[cr.counterparty_type == "individual"].counterparty.nunique()
    moved = 0.0
    for _, r in cr.iterrows():
        nxt = dr[(dr.ts > r.ts) & (dr.ts <= r.ts + timedelta(hours=24))]
        if not nxt.empty:
            moved += r.amount
    share = moved / cr.amount.sum()
    avg_bal = tx.balance_after.mean()
    turnover = cr.amount.sum() / max(avg_bal, 1000)
    if share >= 0.6 and turnover >= 15 and senders >= 10:
        return RuleHit("R03", RULES["R03"], 5, True, False,
                       f"{share:.0%} of credits moved out within 24h; {senders} distinct individual senders; "
                       f"credit turnover {turnover:.0f}x average balance ({inr(avg_bal)}).",
                       cr.sort_values("amount", ascending=False).txn_id.tolist()[:40])
    return None


def _r04(tx, cust):
    last = cust.get("last_txn_before_window")
    if not last or pd.isna(last):
        return None
    first = tx.ts.min()
    gap = (first - pd.Timestamp(last)).days
    big = tx[(tx.direction == "CR") & (tx.amount >= 5 * LAKH)]
    if gap >= 730 and not big.empty:
        return RuleHit("R04", RULES["R04"], 5, True, False,
                       f"No activity for {gap} days, then credit(s) totalling {inr(big.amount.sum())} "
                       f"via {', '.join(big.channel.unique())}.", big.txn_id.tolist() + tx[tx.direction == 'DR']
                       .sort_values('amount', ascending=False).txn_id.tolist()[:8])
    return None


def _r05(tx, cust):
    cr = tx[tx.direction == "CR"]
    total = cr.amount.sum()
    months = max(1.0, (tx.ts.max() - tx.ts.min()).days / 30.4)
    monthly = max(float(cust["expected_monthly_turnover"] or 0), float(cust["declared_annual_income"] or 0) / 12)
    if monthly <= 0:          # no declared profile (e.g. uploaded data without KYC file)
        return None
    expected = monthly * months
    if total > 10 * LAKH and total > 3 * expected:
        top = cr.sort_values("amount", ascending=False).head(10)
        return RuleHit("R05", RULES["R05"], 3, False, False,
                       f"Credits of {inr(total)} in {months:.0f} months vs expected ~{inr(expected)} "
                       f"({total / expected:.1f}x) based on declared income/turnover.", top.txn_id.tolist())
    return None


def _r06(tx, cust):
    if not cust["pep"]:
        return None
    big = tx[(tx.direction == "CR") & (tx.amount >= 10 * LAKH)]
    if big.empty:
        return None
    return RuleHit("R06", RULES["R06"], 5, True, False,
                   f"PEP account received {len(big)} credit(s) of Rs 10 lakh+ totalling {inr(big.amount.sum())}.",
                   big.txn_id.tolist() + tx[(tx.direction == "DR") & (tx.amount >= 5 * LAKH)].txn_id.tolist())


def _r07(tx):
    chq = tx[(tx.direction == "CR") & (tx.channel == "CHEQUE") & (tx.counterparty_type == "individual")]
    wd = tx[(tx.direction == "DR") & (tx.channel == "CASH") & (tx.amount >= 2 * LAKH)]
    ids, n = [], 0
    for _, w in wd.iterrows():
        prior = chq[(chq.ts < w.ts) & (chq.ts >= w.ts - timedelta(days=7))]
        if len(prior) >= 3:
            n += 1
            ids += prior.txn_id.tolist() + [w.txn_id]
    if n >= 1:
        return RuleHit("R07", RULES["R07"], 4, False, False,
                       f"{n} instance(s) of 3+ third-party cheque deposits followed within 7 days by cash "
                       f"withdrawal of Rs 2 lakh+.", list(dict.fromkeys(ids))[:60])
    return None


def _r08(cust, watchlist):
    if not cust["name"] or cust["name"] == cust["cust_id"]:
        return None
    best, score = None, 0.0
    for w in watchlist:
        s = SequenceMatcher(None, cust["name"].lower().replace(".", ""), w["name"].lower()).ratio()
        if s > score:
            best, score = w, s
    if score >= 0.85:
        return RuleHit("R08", RULES["R08"], 5, True, False,
                       f"Name similarity {score:.2f} with watchlist entry {best['list_id']} '{best['name']}' "
                       f"(list DOB {best['dob'] or 'n/a'}, nationality {best['nationality']}). "
                       f"Customer DOB {cust['dob']}.", [])
    return None


def _r09(tx, cust):
    if not str(cust["segment"]).startswith("NPO"):
        return None
    cr = tx[tx.direction == "CR"].copy()
    cr["month"] = cr.ts.dt.to_period("M").astype(str)
    g = cr.groupby("month").amount.sum()
    over = g[g > 10 * LAKH]
    if over.empty:
        return None
    return RuleHit("R09", RULES["R09"], 2, False, True,
                   "NPO receipts above Rs 10 lakh: " + "; ".join(f"{m}: {inr(v)}" for m, v in over.items()),
                   cr[cr.month.isin(over.index)].sort_values("amount", ascending=False).txn_id.tolist()[:20])


def run_detection(customers: pd.DataFrame, txns: pd.DataFrame, watchlist: list, custom_rules: list | None = None,
                  disabled: set | None = None) -> list[Alert]:
    from custom_rules import evaluate  # local import avoids a circular import
    disabled = disabled or set()
    alerts = []
    n = 0
    for _, cust in customers.iterrows():
        tx = txns[txns.cust_id == cust.cust_id]
        if tx.empty:
            continue
        builtin = {"R01": lambda: _r01(tx), "R02": lambda: _r02(tx), "R03": lambda: _r03(tx),
                   "R04": lambda: _r04(tx, cust), "R05": lambda: _r05(tx, cust), "R06": lambda: _r06(tx, cust),
                   "R07": lambda: _r07(tx), "R08": lambda: _r08(cust, watchlist), "R09": lambda: _r09(tx, cust)}
        hits = []
        for rid, fn in builtin.items():
            if rid not in disabled:
                h = fn()
                if h:
                    hits.append(h)
        for rule in custom_rules or []:
            if rule["id"] not in disabled:
                h = evaluate(rule, tx)
                if h:
                    hits.append(h)
        if hits:
            n += 1
            prio = min(100, sum(h.severity for h in hits) * 12 + (15 if any(h.hard_stop for h in hits) else 0))
            alerts.append(Alert(f"ALT-26-{n:04d}", cust.cust_id, cust["name"], prio, hits,
                                f"{txns.ts.min():%d %b %Y} - {txns.ts.max():%d %b %Y}"))
    alerts.sort(key=lambda a: -a.priority)
    for i, a in enumerate(alerts, 1):
        a.alert_id = f"ALT-26-{i:04d}"
    return alerts
