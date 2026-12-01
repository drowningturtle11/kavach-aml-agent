"""The agent team and its orchestrator.

Pipeline (one alert = one case):
  1. Detection Agent        (deterministic rules)              -> alert + triggered rules
  2. Context Agent          (deterministic data pull)          -> case file with computed evidence
  3. Privacy Guard          (deterministic)                    -> masked case file, PII never leaves
  4. Regulatory RAG Agent   (BM25 retrieval)                   -> relevant PMLA / RBI / SOP clauses
  5. Triage Analyst Agent   (LLM)                              -> risk score, disposition, cited reasoning
  6. Memo Drafting Agent    (LLM)                              -> audit memo for the human reviewer
  7. QA / Critic Agent      (LLM + deterministic guardrails)   -> pass/fail; one revision loop on fail
  8. Policy Engine          (deterministic autonomy matrix)    -> route: auto-close / L2 / Principal Officer
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, date, timedelta

import pandas as pd

from detection import Alert
from llm import GeminiClient, LLMError
from util import inr

AS_OF = date(2026, 11, 1)  # the 'today' of the simulated bank: alerts generated on the Oct-31 batch


# ------------------------------------------------------------------ Context Agent
def build_case_file(alert: Alert, cust: pd.Series, tx: pd.DataFrame, peers: pd.DataFrame) -> dict:
    tx = tx.sort_values("ts")
    cr, dr = tx[tx.direction == "CR"], tx[tx.direction == "DR"]
    moved = 0.0
    for _, r in cr.iterrows():
        if not dr[(dr.ts > r.ts) & (dr.ts <= r.ts + timedelta(hours=24))].empty:
            moved += r.amount
    dob = pd.Timestamp(cust["dob"]).date() if cust.get("dob") else None
    age = (AS_OF - dob).days // 365 if dob and not str(cust["segment"]).startswith("NPO") else None
    risk = cust["risk_category"]
    kyc_age = (AS_OF - pd.Timestamp(cust["last_kyc_update"]).date()).days / 365
    kyc_due = {"High": 2, "Medium": 8, "Low": 10}.get(risk, 8)
    by_ch = tx.groupby(["channel", "direction"]).amount.agg(["count", "sum"]).reset_index()
    monthly = tx.assign(m=tx.ts.dt.strftime("%Y-%m")).groupby(["m", "direction"]).amount.sum().unstack(fill_value=0)

    flagged_ids = []
    for h in alert.hits:
        flagged_ids += h.txn_ids
    flagged_ids = list(dict.fromkeys(flagged_ids))
    key = tx[tx.txn_id.isin(flagged_ids[:30])]
    largest = tx.sort_values("amount", ascending=False).head(10)
    show = pd.concat([key, largest]).drop_duplicates("txn_id").sort_values("ts").head(40)

    peer_med = peers.median() if len(peers) else 0
    return {
        "alert": {"alert_id": alert.alert_id, "window": alert.window, "priority": alert.priority,
                  "rules": [{"rule_id": h.rule_id, "name": h.name, "detail": h.detail, "hard_stop": h.hard_stop,
                             "reporting_only": h.reporting_only} for h in alert.hits]},
        "customer": {
            "cust_id": cust["cust_id"], "name": cust["name"], "account_no": cust["account_no"], "pan": cust["pan"],
            "segment": cust["segment"], "occupation": cust["occupation"], "age": age,
            "declared_annual_income": inr(cust["declared_annual_income"]),
            "expected_monthly_turnover": inr(cust["expected_monthly_turnover"]),
            "risk_category": risk, "pep": bool(cust["pep"]),
            "account_open_date": cust["account_open_date"],
            "account_age_years": round((AS_OF - pd.Timestamp(cust["account_open_date"]).date()).days / 365, 1),
            "last_kyc_update": cust["last_kyc_update"],
            "kyc_periodic_update_overdue": kyc_age > kyc_due,
            "documents_on_file": cust["documents_on_file"], "kyc_notes": cust["kyc_notes"],
            "home_branch": cust["home_branch"],
        },
        "activity_92d": {
            "n_txns": int(len(tx)), "total_credits": inr(cr.amount.sum()), "total_debits": inr(dr.amount.sum()),
            "credits_raw": float(cr.amount.sum()),
            "cash_credits": inr(cr[cr.channel == "CASH"].amount.sum()),
            "cash_debits": inr(dr[dr.channel == "CASH"].amount.sum()),
            "distinct_credit_counterparties": int(cr.counterparty.replace("", pd.NA).dropna().nunique()),
            "distinct_debit_counterparties": int(dr.counterparty.replace("", pd.NA).dropna().nunique()),
            "branches_used": int(tx.branch.nunique()),
            "avg_balance": inr(tx.balance_after.mean()), "min_balance": inr(tx.balance_after.min()),
            "credit_turnover_to_avg_balance": round(cr.amount.sum() / max(tx.balance_after.mean(), 1000), 1),
            "share_of_credits_moved_out_within_24h": round(moved / max(cr.amount.sum(), 1), 2),
            "by_channel": [{"channel": r.channel, "dir": r.direction, "count": int(r["count"]), "sum": inr(r["sum"])}
                           for _, r in by_ch.iterrows()],
            "monthly": {m: {k: inr(v) for k, v in row.items()} for m, row in monthly.iterrows()},
            "peer_median_3m_credits_same_segment": inr(peer_med),
        },
        "transactions": [
            {"txn_id": r.txn_id, "ts": r.ts.strftime("%Y-%m-%d %H:%M"), "dir": r.direction, "channel": r.channel,
             "amount": inr(r.amount), "counterparty": r.counterparty or "-", "cp_type": r.counterparty_type,
             "narration": r.narration, "branch": r.branch}
            for _, r in show.iterrows()],
        "all_txn_ids": tx.txn_id.tolist(),
    }


# ------------------------------------------------------------------ Privacy Guard
class Masker:
    """Replaces personal identifiers with tokens before anything is sent to the LLM; rehydrates locally."""

    def __init__(self, case: dict):
        self.map = {}
        c = case["customer"]
        self._add(c["name"], "[SUBJECT]")
        self._add(c["account_no"], f"[ACCT-XX{c['account_no'][-4:]}]")
        self._add(c["pan"], "[PAN-MASKED]")
        n = 0
        for t in case["transactions"]:
            cp = t["counterparty"]
            if t["cp_type"] == "individual" and cp not in ("-", ""):
                person = re.sub(r"\s*\(.*\)$", "", cp)
                if person and person not in self.map:
                    n += 1
                    self._add(person, f"[PERSON-{n:02d}]")

    def _add(self, real, tok):
        if real and real not in self.map:
            self.map[real] = tok

    def mask_case(self, case: dict) -> dict:
        c = json.loads(json.dumps(case))
        c.pop("all_txn_ids", None)
        c["customer"].pop("pan", None)
        c["customer"].pop("cust_id", None)
        return json.loads(self.mask(json.dumps(c, ensure_ascii=False)))

    def mask(self, s: str) -> str:
        for real in sorted(self.map, key=len, reverse=True):
            s = s.replace(real, self.map[real])
        return s

    def unmask(self, s: str) -> str:
        for real, tok in self.map.items():
            s = s.replace(tok, real)
        return s

    def leak_check(self, s: str) -> list[str]:
        return [tok for real, tok in self.map.items() if real and real in s]


# ------------------------------------------------------------------ Prompts
TRIAGE_SYS = """You are the Triage Analyst Agent in the AML (anti-money-laundering) unit of an Indian small finance bank.
You review alerts raised by the bank's rule-based transaction monitoring system. Most alerts are false positives;
your job is to separate genuine suspicion from explainable activity, with evidence.

Rules you must follow:
- Use ONLY the case file and the regulatory excerpts provided. Never invent facts, documents, amounts or regulations.
- Cite regulatory excerpts only by their exact "id" values from the excerpts list.
- Cite transactions only by txn_id values present in the case file.
- A statutory reporting obligation (CTR for cash above thresholds, NTR for NPO receipts) is NOT by itself suspicion.
  Flag it separately under reporting_obligations.
- Documented, verifiable explanations on file (sale deed, GST returns, declared business pattern, verified
  counterparties) are mitigating factors. Explanations that merely might exist are information gaps, not mitigation.
- You cannot file reports, restrict accounts or contact the customer. Never recommend contacting the customer in a way
  that could tip them off.
- Score bands: 0-24 = clearly explained, 25-59 = unusual / needs monitoring or more information, 60-100 = reasonable
  ground for suspicion. Disposition must be consistent with the score.

Return JSON only, with exactly these keys:
{
 "risk_score": integer 0-100,
 "disposition": "CLOSE_FALSE_POSITIVE" | "ENHANCED_MONITORING" | "ESCALATE_STR_REVIEW",
 "confidence": number 0-1 (how sure you are of the disposition given the evidence available),
 "typologies": [short strings, e.g. "Structuring", "Money mule", "PEP - unexplained wealth"],
 "summary": "2-3 sentence plain-English assessment",
 "red_flags": [{"finding": str, "evidence": str with specific figures, "txn_ids": [str], "clause_ids": [str]}],
 "mitigating_factors": [{"finding": str, "evidence": str}],
 "reporting_obligations": [{"report": "CTR" | "NTR" | "CCR", "basis": str, "clause_ids": [str]}],
 "information_gaps": [str],
 "recommended_next_steps": [str]  (internal actions only)
}"""

MEMO_SYS = """You are the Memo Drafting Agent in the AML unit of an Indian small finance bank. You turn the Triage
Analyst's structured assessment into a concise internal alert disposition memo for the human reviewer
(L2 analyst or the Principal Officer).

Rules:
- Use only facts from the case file and the triage assessment. No new facts, no new figures.
- Cite regulations by their exact clause id in square brackets, e.g. [KYC-MD-36]. Cite transactions by txn_id.
- Write in neutral, factual, audit-ready language. Keep personal tokens like [SUBJECT] and [PERSON-03] exactly as given.
- Never state that an STR has been filed or an account restricted; those are human decisions. Never suggest
  contacting the customer about the alert (tipping off is prohibited).
- If the disposition is ESCALATE_STR_REVIEW, include a section "Draft grounds of suspicion" that the Principal Officer
  can adapt for the STR narrative.
- 350-550 words.

Markdown structure:
### Alert disposition memo - <alert id>
**Recommended disposition:** ... | **Risk score:** .../100 | **Confidence:** ...
#### 1. Why the alert fired
#### 2. Customer profile
#### 3. Analysis of activity
#### 4. Regulatory assessment
#### 5. Reporting obligations
#### 6. Recommendation and next steps
#### 7. Draft grounds of suspicion   (only if escalating)

Return JSON only: {"memo_markdown": "<the memo>"}"""

QA_SYS = """You are the QA / Critic Agent in the AML unit of an Indian small finance bank. You independently check a
draft alert memo against the case file before it reaches a human. Be strict but fair.

Check:
1. Every figure, date and fact in the memo is supported by the case file. List any that are not.
2. The disposition follows from the evidence (no closure while serious unexplained red flags remain; no escalation
   on a pure reporting obligation).
3. Regulations cited are relevant to the point they support.
4. No tipping-off risk, no claim that an STR was filed or an account restricted.
5. Reporting obligations (CTR/NTR) are not confused with suspicion.

Return JSON only:
{"verdict": "PASS" | "FAIL",
 "issues": [{"severity": "high" | "medium" | "low", "issue": str, "fix": str}],
 "unsupported_claims": [str]}
FAIL only if there is at least one high-severity issue."""


def _as_list(x):
    if x is None:
        return []
    if isinstance(x, (str, dict)):
        return [x]
    return list(x)


def normalise_triage(out: dict) -> dict:
    """Coerce model output into the expected schema so one odd field never breaks the pipeline."""
    if isinstance(out, list):
        out = out[0] if out else {}
    try:
        out["risk_score"] = int(max(0, min(100, round(float(out.get("risk_score", 50))))))
    except (TypeError, ValueError):
        out["risk_score"] = 50
    conf = out.get("confidence", 0.5)
    try:
        conf = float(conf)
        conf = conf / 100 if conf > 1 else conf
    except (TypeError, ValueError):
        conf = {"high": 0.85, "medium": 0.6, "low": 0.35}.get(str(conf).lower(), 0.5)
    out["confidence"] = max(0.0, min(1.0, conf))
    d = str(out.get("disposition", "")).upper().replace(" ", "_")
    out["disposition"] = next((k for k in ("CLOSE_FALSE_POSITIVE", "ENHANCED_MONITORING", "ESCALATE_STR_REVIEW")
                               if k == d or k.split("_")[0] == d.split("_")[0]), "ENHANCED_MONITORING")
    for key in ("red_flags", "mitigating_factors"):
        items = []
        for it in _as_list(out.get(key)):
            if isinstance(it, str):
                it = {"finding": it, "evidence": ""}
            it["txn_ids"] = [str(t) for t in _as_list(it.get("txn_ids"))]
            it["clause_ids"] = [str(t) for t in _as_list(it.get("clause_ids"))]
            items.append(it)
        out[key] = items
    ros = []
    for it in _as_list(out.get("reporting_obligations")):
        if isinstance(it, str):
            it = {"report": it.split()[0].upper() if it.strip() else "", "basis": it}
        it["clause_ids"] = [str(t) for t in _as_list(it.get("clause_ids"))]
        it["report"] = str(it.get("report", "")).upper()
        if it["report"] and it["report"] not in ("NONE", "N/A", "NA"):
            ros.append(it)
    out["reporting_obligations"] = ros
    for key in ("typologies", "information_gaps", "recommended_next_steps"):
        out[key] = [str(x) for x in _as_list(out.get(key))]
    out["summary"] = str(out.get("summary", ""))
    return out


def _reg_block(regs):
    return [{"id": r["id"], "source": r["source"], "text": r["text"]} for r in regs]


# ------------------------------------------------------------------ Deterministic guardrails
TIP_OFF = re.compile(r"\b(contact|inform|call|notify|ask|alert|tell)\b[^.\n]{0,40}\b(customer|subject|account holder|\[SUBJECT\])",
                     re.I)
AUTONOMOUS = re.compile(r"(STR\s+(has been|was|is)\s+(filed|submitted))|(account\s+(has been|was|is)\s+(frozen|blocked|restricted|debit[- ]frozen))",
                        re.I)


def guardrail_checks(triage: dict, memo: str, retrieved_ids: set, case: dict, masker: Masker, prompt_text: str,
                     all_ids: set = frozenset()):
    checks = []
    cited = set()
    for rf in triage.get("red_flags", []):
        cited |= set(rf.get("clause_ids", []))
    for ro in triage.get("reporting_obligations", []):
        cited |= set(ro.get("clause_ids", []))
    cited |= {t for t in re.findall(r"\[([A-Za-z0-9][A-Za-z0-9\-\(\)\.]{2,60})\]", memo)
              if not re.match(r"^(SUBJECT|PERSON-\d+|ACCT-.*|PAN-MASKED)$", t)
              and (t in all_ids or re.match(r"^(PMLR|KYC|AWB|RBI|UP)-", t))}
    bad = sorted(c for c in cited if c not in retrieved_ids)
    checks.append({"id": "G1", "name": "Citations exist in retrieved corpus", "passed": not bad,
                   "detail": "All cited clauses were retrieved." if not bad else f"Unknown/ungrounded clause ids: {bad}"})

    valid_tx = set(case["all_txn_ids"])
    tx_cited = set(re.findall(r"\bT\d{6}\b", memo))
    for rf in triage.get("red_flags", []):
        tx_cited |= set(rf.get("txn_ids", []))
    badtx = sorted(t for t in tx_cited if t not in valid_tx)
    checks.append({"id": "G2", "name": "Transaction references exist", "passed": not badtx,
                   "detail": f"{len(tx_cited)} txn ids cited, all valid." if not badtx else f"Invalid txn ids: {badtx}"})

    tip = [m.group(0) for m in TIP_OFF.finditer(memo)
           if not re.search(r"\b(not|never|no|avoid|without)\b", memo[max(0, m.start() - 40):m.start()], re.I)]
    checks.append({"id": "G3", "name": "No tipping-off instruction", "passed": not tip,
                   "detail": "No customer-contact instruction found." if not tip else f"Flagged phrases: {tip[:3]}"})

    auto = [m.group(0) for m in AUTONOMOUS.finditer(memo)]
    checks.append({"id": "G4", "name": "No claim of autonomous STR filing / account restriction", "passed": not auto,
                   "detail": "OK" if not auto else f"Flagged: {auto[:3]}"})

    leaks = masker.leak_check(prompt_text)
    checks.append({"id": "G5", "name": "No PII sent to the LLM", "passed": not leaks,
                   "detail": f"{len(masker.map)} identifiers masked before sending." if not leaks else f"Leaked: {leaks}"})

    s, d = triage.get("risk_score", 50), triage.get("disposition")
    inconsistent = (d == "CLOSE_FALSE_POSITIVE" and s >= 60) or (d == "ESCALATE_STR_REVIEW" and s < 25)
    checks.append({"id": "G6", "name": "Disposition consistent with score band", "passed": not inconsistent,
                   "detail": f"score {s}, disposition {d}"})

    need = {"CTR"} if any(h["rule_id"] == "R02" for h in case["alert"]["rules"]) else set()
    if any(h["rule_id"] == "R09" for h in case["alert"]["rules"]):
        need.add("NTR")
    got = {ro.get("report") for ro in triage.get("reporting_obligations", [])}
    missing = need - got
    checks.append({"id": "G7", "name": "Statutory reporting obligations flagged", "passed": not missing,
                   "detail": ("Flagged: " + ", ".join(sorted(got)) if got else "None required") if not missing
                   else f"Agent missed {sorted(missing)} - added by policy engine."})
    return checks


# ------------------------------------------------------------------ Policy Engine (autonomy matrix)
def working_days_after(d: date, n: int) -> date:
    while n:
        d += timedelta(days=1)
        if d.weekday() < 5:
            n -= 1
    return d


def policy_route(triage: dict | None, qa: dict | None, checks: list, hard_stop: bool, alert_id: str):
    reasons = []
    if triage is None:
        return {"route": "L2_HUMAN_REVIEW", "label": "Human L2 review (no AI assessment)",
                "reasons": ["LLM agents not run - legacy path: every alert goes to a human analyst."], "qa_sample": False}
    d, s, conf = triage["disposition"], triage["risk_score"], triage.get("confidence", 0)
    g_ok = all(c["passed"] for c in checks)
    qa_ok = qa is not None and qa.get("verdict") == "PASS"
    if d == "ESCALATE_STR_REVIEW":
        deadline = working_days_after(date.today(), 7)
        return {"route": "PRINCIPAL_OFFICER", "label": "Escalate to Principal Officer (STR decision)",
                "reasons": ["Agent found reasonable ground for suspicion; only a human may conclude and file an STR.",
                            f"If the Principal Officer concludes suspicion today, STR is due to FIU-IND by "
                            f"{deadline:%d %b %Y} (7 working days) [PMLR-8-STR]."], "qa_sample": False,
                "str_due_if_concluded_today": deadline.isoformat()}
    if d == "CLOSE_FALSE_POSITIVE":
        if s < 25 and conf >= 0.8 and not hard_stop and g_ok and qa_ok:
            sample = int(hashlib.sha256(alert_id.encode()).hexdigest(), 16) % 10 == 0
            return {"route": "AUTO_CLOSE", "label": "Auto-closed by agent (within autonomy limits)",
                    "reasons": ["Score < 25, confidence >= 0.80, no hard-stop rule, QA passed, all guardrails passed "
                                "[AWB-SOP-02]."] + (["Selected in 10% random human QA sample."] if sample else []),
                    "qa_sample": sample}
        if s >= 25: reasons.append(f"score {s} not below 25")
        if conf < 0.8: reasons.append(f"confidence {conf:.2f} below 0.80")
        if hard_stop: reasons.append("hard-stop rule present (PEP / sanctions / mule / dormant)")
        if not g_ok: reasons.append("a guardrail check failed")
        if not qa_ok: reasons.append("QA agent did not pass the memo")
        return {"route": "L2_HUMAN_REVIEW", "label": "Human L2 to confirm closure",
                "reasons": ["Agent recommends closure but autonomy limits not met: " + "; ".join(reasons)],
                "qa_sample": False}
    return {"route": "L2_HUMAN_REVIEW", "label": "Human L2 review - enhanced monitoring",
            "reasons": ["Activity unusual but not yet suspicious; human sets 90-day watch and KYC refresh [AWB-SOP-01]."],
            "qa_sample": False}


# ------------------------------------------------------------------ Orchestrator
class Orchestrator:
    def __init__(self, reg_index, llm: GeminiClient | None, audit=None):
        self.ix, self.llm, self.audit = reg_index, llm, audit

    def run(self, alert: Alert, cust: pd.Series, tx: pd.DataFrame, peers: pd.Series, on_step=None):
        steps, t_all = [], time.time()
        result = {"alert_id": alert.alert_id, "cust_id": alert.cust_id, "started": datetime.now().isoformat(timespec="seconds"),
                  "mode": "agentic" if self.llm else "rules-only", "steps": steps}

        def step(agent, kind, fn):
            t0 = time.time()
            if on_step: on_step(agent, "running", None)
            try:
                out, summary = fn()
                rec = {"agent": agent, "kind": kind, "status": "done", "secs": round(time.time() - t0, 1), "summary": summary}
            except Exception as e:  # surface failures honestly
                rec = {"agent": agent, "kind": kind, "status": "error", "secs": round(time.time() - t0, 1), "summary": str(e)}
                steps.append(rec)
                if on_step: on_step(agent, "error", rec)
                if self.audit: self.audit.log(agent, "error", alert.alert_id, {"error": str(e)})
                raise
            steps.append(rec)
            if on_step: on_step(agent, "done", rec)
            if self.audit: self.audit.log(agent, "completed", alert.alert_id, {"summary": summary})
            return out

        step("Detection Agent", "rules", lambda: (None, f"{len(alert.hits)} rule(s) fired: " +
                                                  ", ".join(f"{h.rule_id} {h.name}" for h in alert.hits)))
        case = step("Context Agent", "data", lambda: (lambda c: (c, f"Case file built: {c['activity_92d']['n_txns']} txns, "
                    f"credits {c['activity_92d']['total_credits']}, {len(c['transactions'])} key txns selected."))(
                    build_case_file(alert, cust, tx, peers)))
        masker = Masker(case)
        masked = step("Privacy Guard", "guardrail", lambda: (masker.mask_case(case),
                      f"{len(masker.map)} identifiers tokenised (name, account, PAN, counterparties). PAN & DOB dropped."))
        rule_ids = [h.rule_id for h in alert.hits]
        regs = step("Regulatory RAG Agent", "retrieval", lambda: (lambda r: (r, f"{len(r)} clauses retrieved: " +
                    ", ".join(x["id"] for x in r)))(self.ix.for_rules(rule_ids, case["customer"]["segment"])))
        result.update(case=case, masked_case=masked, regs=regs, masker_map={v: k for k, v in masker.map.items()})
        hard_stop = any(h.hard_stop for h in alert.hits)

        if not self.llm:
            result["route"] = policy_route(None, None, [], hard_stop, alert.alert_id)
            result["secs"] = round(time.time() - t_all, 1)
            return result

        u0 = dict(self.llm.usage)
        reg_json = json.dumps(_reg_block(regs), ensure_ascii=False)
        case_json = json.dumps(masked, ensure_ascii=False)
        triage_prompt = f"CASE FILE (personal identifiers masked):\n{case_json}\n\nREGULATORY EXCERPTS:\n{reg_json}"
        result["llm_prompt_preview"] = triage_prompt

        def do_triage():
            out, meta = self.llm.generate_json(TRIAGE_SYS, triage_prompt)
            out = normalise_triage(out)
            if out.get("disposition") not in ("CLOSE_FALSE_POSITIVE", "ENHANCED_MONITORING", "ESCALATE_STR_REVIEW"):
                out["disposition"] = "ENHANCED_MONITORING"
            out["_meta"] = meta
            return out, f"Score {out['risk_score']}/100 -> {out['disposition']} (confidence {out['confidence']:.2f}); " \
                        f"{len(out['red_flags'])} red flags, {len(out['mitigating_factors'])} mitigants. [{meta['model']}]"
        triage = step("Triage Analyst Agent", "llm", do_triage)

        def memo_prompt(feedback=None):
            p = (f"CASE FILE:\n{case_json}\n\nTRIAGE ASSESSMENT:\n"
                 f"{json.dumps({k: v for k, v in triage.items() if k != '_meta'}, ensure_ascii=False)}\n\n"
                 f"REGULATORY EXCERPTS:\n{reg_json}\n\nAlert id: {alert.alert_id}")
            if feedback:
                p += "\n\nQA REVIEW OF YOUR PREVIOUS DRAFT - fix every issue:\n" + json.dumps(feedback, ensure_ascii=False)
            return p

        def do_memo(feedback=None):
            out, meta = self.llm.generate_json(MEMO_SYS, memo_prompt(feedback))
            memo = out.get("memo_markdown") or out.get("memo") or ""
            if not memo:
                raise LLMError("Memo agent returned no memo text")
            return (memo, meta), f"Memo drafted ({len(memo.split())} words). [{meta['model']}]"
        memo, _ = step("Memo Drafting Agent", "llm", do_memo)

        def do_qa(memo_text):
            out, meta = self.llm.generate_json(QA_SYS, f"CASE FILE:\n{case_json}\n\nDRAFT MEMO:\n{memo_text}")
            out["verdict"] = "PASS" if str(out.get("verdict", "")).upper() == "PASS" else "FAIL"
            out["issues"] = [i if isinstance(i, dict) else {"severity": "medium", "issue": str(i), "fix": ""}
                             for i in _as_list(out.get("issues"))]
            out["unsupported_claims"] = [str(x) for x in _as_list(out.get("unsupported_claims"))]
            return out, f"QA verdict {out['verdict']}: {len(out['issues'])} issue(s). [{meta['model']}]"
        qa = step("QA / Critic Agent", "llm", lambda: do_qa(memo))
        revisions = 0
        if qa["verdict"] == "FAIL":
            revisions = 1
            memo, _ = step("Memo Drafting Agent (revision)", "llm", lambda: do_memo(qa))
            qa = step("QA / Critic Agent (re-check)", "llm", lambda: do_qa(memo))

        checks = guardrail_checks(triage, memo, {r["id"] for r in regs}, case, masker, triage_prompt,
                                  set(self.ix.by_id))
        if not next(c for c in checks if c["id"] == "G7")["passed"]:
            need = {"R02": ("CTR", "PMLR-3(1)(B)"), "R09": ("NTR", "PMLR-3(1)(BA)")}
            for h in case["alert"]["rules"]:
                if h["rule_id"] in need and need[h["rule_id"]][0] not in {r.get("report") for r in triage["reporting_obligations"]}:
                    triage["reporting_obligations"].append({"report": need[h["rule_id"]][0], "basis": h["detail"] +
                                                            " (added by policy engine)", "clause_ids": [need[h["rule_id"]][1]]})
        route = step("Policy Engine", "governance", lambda: (lambda r: (r, r["label"]))(
            policy_route(triage, qa, checks, hard_stop, alert.alert_id)))

        result.update(triage=triage, memo_masked=memo, memo=masker.unmask(memo), qa=qa, revisions=revisions,
                      checks=checks, route=route, hard_stop=hard_stop,
                      llm_usage={k: self.llm.usage[k] - u0.get(k, 0) for k in self.llm.usage},
                      secs=round(time.time() - t_all, 1))
        return result
