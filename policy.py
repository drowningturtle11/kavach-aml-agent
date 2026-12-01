"""Autonomy policy: the bank (not the model) decides what the agents may do alone.

Everything here is editable in the app's Autonomy Policy page, versioned, and audit-logged. The Policy Engine
applies it after the agents finish; the model never sees or changes it.
"""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import date, datetime, timedelta
from pathlib import Path

AUTONOMOUS, APPROVAL, NEVER = "Agent decides alone", "Human approval required", "Never allowed"
HUMAN_IF_MISSING, NOTE_GAP, NOT_NEEDED = "Human review if missing", "Agent proceeds, notes the gap", "Not needed"

ACTIONS = {
    "CLOSE_ALERT": {"label": "Close alert as false positive", "allowed": [AUTONOMOUS, APPROVAL],
                    "default": AUTONOMOUS, "note": "Only within the auto-decision limits below."},
    "ENHANCED_MONITORING": {"label": "Put account on enhanced monitoring (90 days)", "allowed": [AUTONOMOUS, APPROVAL],
                            "default": APPROVAL, "note": ""},
    "KYC_REFRESH": {"label": "Trigger periodic KYC refresh", "allowed": [AUTONOMOUS, APPROVAL, NEVER],
                    "default": AUTONOMOUS, "note": "Routine RBI KYC MD para 38 process."},
    "WATCHLIST_ADD": {"label": "Add account to internal watchlist", "allowed": [AUTONOMOUS, APPROVAL, NEVER],
                      "default": AUTONOMOUS, "note": "Internal only; customer not affected."},
    "ESCALATE_STR": {"label": "Escalate for STR / report to FIU-IND", "allowed": [APPROVAL],
                     "default": APPROVAL, "locked": "Locked by law: only the Principal Officer concludes suspicion "
                                                    "and files an STR (PML Rules r.8)."},
    "RESTRICT_ACCOUNT": {"label": "Restrict / freeze / block the account", "allowed": [APPROVAL, NEVER],
                         "default": APPROVAL, "locked": "Agent can never do this alone: affects the customer, and RBI "
                                                       "bars restriction merely because an STR is filed (KYC MD para 49)."},
    "CUSTOMER_CONTACT": {"label": "Contact the customer for information", "allowed": [APPROVAL, NEVER],
                         "default": NEVER, "locked": "Agent can never do this alone: tipping-off risk (KYC MD para 49)."},
}

# fields the agents look at; tx fields are measured as % of the account's transactions missing the value
DATA_FIELDS = {
    "declared_income": ("Customer", "Declared income / expected turnover"),
    "occupation": ("Customer", "Occupation / business"),
    "dob": ("Customer", "Date of birth / incorporation"),
    "risk_category": ("Customer", "Risk category"),
    "pep_flag": ("Customer", "PEP flag"),
    "kyc_date": ("Customer", "Last KYC update date"),
    "account_open_date": ("Customer", "Account opening date"),
    "documents": ("Customer", "Documents on file"),
    "pan": ("Customer", "PAN"),
    "channel": ("Transactions", "Channel / mode"),
    "counterparty": ("Transactions", "Counterparty name"),
    "narration": ("Transactions", "Narration / description"),
    "balance": ("Transactions", "Running balance (from bank, not reconstructed)"),
    "branch": ("Transactions", "Branch"),
}

DEFAULT_POLICY = {
    "version": 1,
    "updated": None,
    "actions": {k: v["default"] for k, v in ACTIONS.items()},
    "auto": {"max_score": 25, "min_confidence": 0.80, "max_single_txn": 5_000_000, "max_alert_total": 20_000_000,
             "qa_sample_pct": 10, "require_qa_pass": True, "require_all_guardrails": True},
    "human_triggers": {"hard_stop_rules": ["R03", "R04", "R06", "R08"], "pep": True, "high_risk": True,
                       "new_account_days": 90, "min_customer_age": 18, "kyc_overdue": False},
    "data": {
        "declared_income": {"level": HUMAN_IF_MISSING, "tolerance": 0},
        "occupation": {"level": NOTE_GAP, "tolerance": 0},
        "dob": {"level": NOTE_GAP, "tolerance": 0},
        "risk_category": {"level": HUMAN_IF_MISSING, "tolerance": 0},
        "pep_flag": {"level": HUMAN_IF_MISSING, "tolerance": 0},
        "kyc_date": {"level": NOTE_GAP, "tolerance": 0},
        "account_open_date": {"level": NOTE_GAP, "tolerance": 0},
        "documents": {"level": NOTE_GAP, "tolerance": 0},
        "pan": {"level": NOT_NEEDED, "tolerance": 0},
        "channel": {"level": HUMAN_IF_MISSING, "tolerance": 30},
        "counterparty": {"level": NOTE_GAP, "tolerance": 40},
        "narration": {"level": NOTE_GAP, "tolerance": 50},
        "balance": {"level": NOT_NEEDED, "tolerance": 100},
        "branch": {"level": NOT_NEEDED, "tolerance": 100},
    },
    "file": {"max_unreadable_rows_pct": 5},
}


class PolicyStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict:
        p = copy.deepcopy(DEFAULT_POLICY)
        try:
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            for k, v in saved.items():
                if isinstance(v, dict) and isinstance(p.get(k), dict):
                    for kk, vv in v.items():
                        if isinstance(vv, dict) and isinstance(p[k].get(kk), dict):
                            p[k][kk].update(vv)
                        else:
                            p[k][kk] = vv
                else:
                    p[k] = v
        except Exception:
            pass
        for a, spec in ACTIONS.items():  # enforce locks even if the file was edited by hand
            if p["actions"].get(a) not in spec["allowed"]:
                p["actions"][a] = spec["default"]
        return p

    def save(self, policy: dict) -> dict:
        old = self.load()
        policy = copy.deepcopy(policy)
        policy["version"] = int(old.get("version", 1)) + 1
        policy["updated"] = datetime.now().isoformat(timespec="seconds")
        self.path.write_text(json.dumps(policy, indent=1), encoding="utf-8")
        return policy

    def reset(self):
        self.path.unlink(missing_ok=True)


def diff(old: dict, new: dict, prefix="") -> list[str]:
    out = []
    for k in sorted(set(old) | set(new)):
        if k in ("version", "updated"):
            continue
        a, b = old.get(k), new.get(k)
        if isinstance(a, dict) and isinstance(b, dict):
            out += diff(a, b, f"{prefix}{k}.")
        elif a != b:
            out.append(f"{prefix}{k}: {a} -> {b}")
    return out


# ------------------------------------------------------------------ data quality per case
def data_gaps(case: dict, policy: dict) -> list[dict]:
    """Returns one entry per field that is missing beyond its tolerance, with the policy level."""
    dq = case.get("data_quality", {})
    out = []
    for f, rule in policy["data"].items():
        if rule["level"] == NOT_NEEDED or f not in dq:
            continue
        miss = dq[f]  # % missing, 0-100
        if miss > rule["tolerance"]:
            grp, label = DATA_FIELDS[f]
            out.append({"field": f, "label": label, "group": grp, "missing_pct": miss, "tolerance": rule["tolerance"],
                        "level": rule["level"]})
    return out


# ------------------------------------------------------------------ the policy engine
def working_days_after(d: date, n: int) -> date:
    while n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def apply_policy(triage: dict | None, qa: dict | None, checks: list, case: dict, alert_id: str, policy: dict) -> dict:
    gaps = data_gaps(case, policy)
    base = {"policy_version": policy.get("version", 1), "data_gaps": gaps, "actions": []}
    if triage is None:
        return base | {"route": "L2_HUMAN_REVIEW", "label": "Human L2 review (no AI assessment)",
                       "reasons": ["AI agents not run - legacy path: every alert goes to a human analyst."],
                       "triggers": [], "qa_sample": False}

    pa, auto, ht = policy["actions"], policy["auto"], policy["human_triggers"]
    d, s, conf = triage["disposition"], triage["risk_score"], triage.get("confidence", 0)
    cust, rules = case["customer"], case["alert"]["rules"]
    amounts = [t["amount_raw"] for t in case["transactions"] if "amount_raw" in t]
    triggers = []

    def trig(kind, text):
        triggers.append({"type": kind, "detail": text})

    # --- human-review triggers set by the bank
    hard = [r["rule_id"] for r in rules if r["rule_id"] in set(ht["hard_stop_rules"])]
    if hard:
        trig("Hard-stop rule", f"Rule(s) {', '.join(hard)} are set as hard stops")
    if ht["pep"] and cust.get("pep"):
        trig("Customer", "Customer is a PEP")
    if ht["high_risk"] and cust.get("risk_category") == "High":
        trig("Customer", "Customer risk category is High")
    if ht["new_account_days"] and cust.get("account_age_days") is not None and \
            cust["account_age_days"] < ht["new_account_days"]:
        trig("Customer", f"Account is {cust['account_age_days']} days old (policy: under {ht['new_account_days']} days needs a human)")
    if ht["min_customer_age"] and cust.get("age") is not None and cust["age"] < ht["min_customer_age"]:
        trig("Customer", f"Customer age {cust['age']} is below {ht['min_customer_age']}")
    if ht["kyc_overdue"] and cust.get("kyc_periodic_update_overdue"):
        trig("Customer", "Periodic KYC update is overdue")
    for g in gaps:
        if g["level"] == HUMAN_IF_MISSING:
            trig("Missing data", f"{g['label']}: {g['missing_pct']:.0f}% missing (allowed {g['tolerance']}%)")

    # --- auto-decision limits
    limits = []
    if s > auto["max_score"]:
        limits.append(f"risk score {s} above {auto['max_score']}")
    if conf < auto["min_confidence"]:
        limits.append(f"confidence {conf:.2f} below {auto['min_confidence']:.2f}")
    if amounts and max(amounts) > auto["max_single_txn"]:
        limits.append(f"a flagged transaction of Rs {max(amounts):,.0f} exceeds Rs {auto['max_single_txn']:,.0f}")
    if amounts and sum(amounts) > auto["max_alert_total"]:
        limits.append(f"flagged total Rs {sum(amounts):,.0f} exceeds Rs {auto['max_alert_total']:,.0f}")
    if auto["require_qa_pass"] and (qa is None or qa.get("verdict") != "PASS"):
        limits.append("QA agent did not pass the memo")
    if auto["require_all_guardrails"] and not all(c["passed"] for c in checks):
        limits.append("a code guardrail failed: " + ", ".join(c["id"] for c in checks if not c["passed"]))

    # --- proposed actions -> permission
    proposed = [{"action": a.get("action"), "reason": a.get("reason", "")} for a in triage.get("proposed_actions", [])
                if a.get("action") in ACTIONS]
    implied = {"CLOSE_FALSE_POSITIVE": "CLOSE_ALERT", "ENHANCED_MONITORING": "ENHANCED_MONITORING",
               "ESCALATE_STR_REVIEW": "ESCALATE_STR"}[d]
    if implied not in [p["action"] for p in proposed]:
        proposed.insert(0, {"action": implied, "reason": f"Follows from the disposition ({d})."})
    if d == "CLOSE_FALSE_POSITIVE":  # can't close and escalate at once
        proposed = [p for p in proposed if p["action"] != "ESCALATE_STR"]

    blockers = [t["detail"] for t in triggers] + limits
    actions = []
    for p in proposed:
        perm = pa.get(p["action"], APPROVAL)
        if perm == NEVER:
            status = "Blocked by policy"
        elif perm == AUTONOMOUS and not blockers:
            status = "Done by agent"
        else:
            status = "Awaiting human approval"
        actions.append({"action": p["action"], "label": ACTIONS[p["action"]]["label"], "reason": p["reason"],
                        "permission": perm, "status": status})

    pending = [a for a in actions if a["status"] == "Awaiting human approval"]
    reasons = []
    if d == "ESCALATE_STR_REVIEW" or any(a["action"] in ("ESCALATE_STR", "RESTRICT_ACCOUNT") for a in pending):
        due = working_days_after(date.today(), 7)
        route, label = "PRINCIPAL_OFFICER", "Principal Officer decision required"
        reasons.append("Agent proposes STR escalation and/or account restriction: these are human-only decisions.")
        if d == "ESCALATE_STR_REVIEW":
            reasons.append(f"If suspicion is concluded today, the STR is due by {due:%d %b %Y} (7 working days).")
    elif pending:
        route, label = "L2_HUMAN_REVIEW", "Human L2 review required"
    else:
        route = "AUTO_CLOSE" if d == "CLOSE_FALSE_POSITIVE" else "AUTO_ACTION"
        label = "Auto-closed by agent" if route == "AUTO_CLOSE" else "Handled by agent within policy"
        reasons.append(f"All proposed actions are permitted for the agent under policy v{policy.get('version', 1)}, "
                       f"and no human-review trigger or limit was hit.")
    if pending and route != "AUTO_CLOSE":
        if triggers:
            reasons.append("Human needed because: " + "; ".join(t["detail"] for t in triggers))
        if limits:
            reasons.append("Outside the agent's auto-decision limits: " + "; ".join(limits))
        if not triggers and not limits:
            reasons.append("Policy requires human approval for: " + ", ".join(a["label"] for a in pending))
    blocked = [a for a in actions if a["status"] == "Blocked by policy"]
    if blocked:
        reasons.append("Blocked by policy (logged, not executed): " + ", ".join(a["label"] for a in blocked))
    sample = route in ("AUTO_CLOSE", "AUTO_ACTION") and \
        int(hashlib.sha256(alert_id.encode()).hexdigest(), 16) % 100 < auto["qa_sample_pct"]
    if sample:
        reasons.append(f"Selected for the {auto['qa_sample_pct']}% random human QA sample.")
    return base | {"route": route, "label": label, "reasons": reasons, "triggers": triggers, "limits": limits,
                   "actions": actions, "qa_sample": sample,
                   "str_due_if_concluded_today": working_days_after(date.today(), 7).isoformat()}
