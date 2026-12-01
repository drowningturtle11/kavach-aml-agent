"""KAVACH - Agentic AML Alert Triage (MAAO term project, Track A prototype).

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from kavach.agents import Orchestrator, inr, AS_OF
from kavach.audit import AuditLog, CaseStore
from kavach.data_gen import generate, DEMO_WATCHLIST
from kavach.detection import run_detection, RULES
from kavach.llm import GeminiClient, LLMError, MODELS
from kavach.retrieval import RegIndex

ROOT = Path(__file__).parent
DATA = ROOT / "data"
st.set_page_config(page_title="Kavach - Agentic AML Triage", page_icon=None, layout="wide")

NAVY, SLATE, MUTE = "#1F3A5F", "#4A5568", "#8A94A6"
RED, AMBER, GREEN, TEAL = "#9B2C2C", "#B7791F", "#2F6B4F", "#2C5F6E"
ROUTE_STYLE = {"AUTO_CLOSE": ("Auto-closed", GREEN), "L2_HUMAN_REVIEW": ("Human L2 review", AMBER),
               "PRINCIPAL_OFFICER": ("Principal Officer", RED)}
DISP_LABEL = {"CLOSE_FALSE_POSITIVE": "Close - false positive", "ENHANCED_MONITORING": "Enhanced monitoring",
              "ESCALATE_STR_REVIEW": "Escalate - STR review"}

st.markdown(f"""
<style>
 .block-container {{padding-top: 1.6rem; max-width: 1350px;}}
 h1, h2, h3, h4 {{color: {NAVY}; font-weight: 600;}}
 .kpi {{border: 1px solid #E2E5EA; border-radius: 6px; padding: 14px 16px; background: #FFFFFF;}}
 .kpi .v {{font-size: 1.7rem; font-weight: 600; color: {NAVY}; line-height: 1.2}}
 .kpi .l {{font-size: 0.8rem; color: {SLATE}; text-transform: uppercase; letter-spacing: .04em}}
 .kpi .s {{font-size: 0.78rem; color: {MUTE}}}
 .pill {{display:inline-block; padding:2px 9px; border-radius: 10px; font-size: .78rem; color: white; margin-right:4px}}
 .note {{font-size: .82rem; color: {SLATE}}}
 .card {{border-left: 3px solid {NAVY}; background:#F6F7F9; padding: 10px 14px; margin: 6px 0; border-radius: 3px}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data & state
@st.cache_data(show_spinner=False)
def load_data():
    c, t = generate()
    alerts = run_detection(c, t, DEMO_WATCHLIST)
    return c, t, alerts


@st.cache_resource(show_spinner=False)
def load_index():
    return RegIndex(DATA / "regulations.json")


customers, txns, alerts = load_data()
ix = load_index()
audit = AuditLog(DATA / "runtime" / "audit_log.jsonl")
store = CaseStore(DATA / "runtime" / "cases")
alert_by_id = {a.alert_id: a for a in alerts}
ss = st.session_state
ss.setdefault("assump", dict(alerts_per_month=4000, manual_min=45, assisted_min=15, analyst_cost_month=75000,
                             work_hours_month=160, llm_cost_per_alert=2.0, build_cost=5000000, run_cost_year=2500000))


def pill(text, color):
    return f'<span class="pill" style="background:{color}">{text}</span>'


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def peers_for(cust):
    seg_ids = customers[(customers.segment == cust.segment) & (customers.scenario == "background")].cust_id
    return txns[txns.cust_id.isin(seg_ids) & (txns.direction == "CR")].groupby("cust_id").amount.sum()


def get_llm():
    key = ss.get("api_key") or ""
    if not key:
        return None
    if ss.get("_llm_key") != (key, ss.get("model")):
        ss["_llm"] = GeminiClient(key, ss.get("model", MODELS[0]), min_interval=float(ss.get("throttle", 4)))
        ss["_llm_key"] = (key, ss.get("model"))
    return ss["_llm"]


def run_case(alert, on_step=None):
    cust = customers[customers.cust_id == alert.cust_id].iloc[0]
    tx = txns[txns.cust_id == alert.cust_id]
    llm = get_llm()
    audit.log("Orchestrator", "case_started", alert.alert_id, {"mode": "agentic" if llm else "rules-only",
                                                                 "model": llm.model if llm else None})
    res = Orchestrator(ix, llm, audit).run(alert, cust, tx, peers_for(cust), on_step=on_step)
    res["model"] = llm.model if llm else None
    old = store.load(alert.alert_id)
    if old and old.get("human") and old.get("mode") == res["mode"]:
        res["human_history"] = old.get("human_history", []) + [old["human"]]
    store.save(res)
    return res


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(f"<h2 style='margin-bottom:0'>KAVACH</h2><div class='note'>Agentic AML alert triage<br>"
                f"Awadh Small Finance Bank (simulated)</div>", unsafe_allow_html=True)
    page = st.radio("Navigate", ["Alert queue", "Investigate a case", "Governance & audit", "Regulatory library",
                                 "Architecture", "ROI model", "About the data"], label_visibility="collapsed")
    st.divider()
    st.markdown("**AI model connection**")
    default_key = ""
    try:
        default_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        pass
    ss["api_key"] = st.text_input("Gemini API key", value=ss.get("api_key", default_key), type="password",
                                  help="Free key from aistudio.google.com -> Get API key. Stays in this browser session.")
    ss["model"] = st.selectbox("Model", MODELS, index=MODELS.index(ss.get("model", MODELS[0])),
                               help="If a model is unavailable or out of quota, the app falls back down the list automatically.")
    with st.expander("Advanced"):
        ss["throttle"] = st.slider("Seconds between AI calls", 0.0, 10.0, float(ss.get("throttle", 4.0)), 0.5,
                                   help="Free tier allows only a few requests per minute. Raise this if you see 429 errors.")
    if st.button("Test connection", width="stretch", disabled=not ss["api_key"]):
        try:
            with st.spinner("Calling Gemini..."):
                m = GeminiClient(ss["api_key"], ss["model"], min_interval=0).ping()
            st.success(f"Connected: {m}")
            ss["model"] = m
        except LLMError as e:
            st.error(str(e)[:300])
    if ss["api_key"]:
        st.caption("Mode: **Agentic** (rules + AI agents)")
    else:
        st.caption("Mode: **Rules-only** (legacy TMS). Add a key to switch on the AI agents.")


# ------------------------------------------------------------------ helpers for display
def um(res, text):
    """Re-identify tokens locally for the human reviewer."""
    text = str(text or "")
    for tok, real in (res or {}).get("masker_map", {}).items():
        text = text.replace(tok, real)
    return text.replace("$", "\\$")


def route_badge(res):
    if not res:
        return pill("Not run", MUTE)
    r = res.get("route", {}).get("route", "L2_HUMAN_REVIEW")
    lab, col = ROUTE_STYLE.get(r, ("?", MUTE))
    if res.get("mode") == "rules-only":
        return pill("Rules-only: to human", MUTE)
    return pill(lab, col)


def queue_frame():
    results = store.all()
    rows = []
    for a in alerts:
        r = results.get(a.alert_id)
        tri = (r or {}).get("triage") or {}
        rows.append({
            "Alert": a.alert_id, "Customer": a.customer_name,
            "Segment": customers.set_index("cust_id").loc[a.cust_id, "segment"],
            "Rules fired": ", ".join(h.rule_id for h in a.hits), "TMS priority": a.priority,
            "AI risk score": tri.get("risk_score"),
            "AI disposition": DISP_LABEL.get(tri.get("disposition"), "-"),
            "Route": ROUTE_STYLE.get(((r or {}).get("route") or {}).get("route"), ("-",))[0] if r and r.get("mode") == "agentic"
            else ("To human (rules-only)" if r else "Not run"),
            "Human decision": ((r or {}).get("human") or {}).get("decision", "-"),
        })
    return pd.DataFrame(rows), results


# ------------------------------------------------------------------ PAGE: queue
if page == "Alert queue":
    st.markdown("## Alert queue")
    st.markdown(f"<div class='note'>The bank's rule-based transaction monitoring system (TMS) ran over "
                f"{len(customers)} accounts and {len(txns):,} transactions ({txns.ts.min():%d %b} - {txns.ts.max():%d %b %Y}) "
                f"and raised <b>{len(alerts)} alerts</b>. Without agents, every one lands on a human analyst's desk. "
                f"KAVACH's agent team investigates each alert, cites the regulation, drafts the memo, and routes it under "
                f"a fixed autonomy matrix.</div>", unsafe_allow_html=True)
    df, results = queue_frame()
    agentic = [r for r in results.values() if r.get("mode") == "agentic"]
    routes = pd.Series([r["route"]["route"] for r in agentic]) if agentic else pd.Series(dtype=str)
    humans = [r for r in agentic if r.get("human")]
    agree = sum(1 for r in humans if r["human"]["decision"].startswith("Agree"))
    A = ss["assump"]
    n_auto = int((routes == "AUTO_CLOSE").sum())
    saved_min = n_auto * A["manual_min"] + (len(agentic) - n_auto) * (A["manual_min"] - A["assisted_min"])
    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "Alerts raised", len(alerts), "by rule-based TMS")
    kpi(c2, "AI-investigated", len(agentic), f"of {len(alerts)} alerts")
    kpi(c3, "Auto-closed", n_auto, "within autonomy limits")
    kpi(c4, "To humans", int((routes != "AUTO_CLOSE").sum()) if agentic else "-",
        f"{int((routes == 'PRINCIPAL_OFFICER').sum())} to Principal Officer" if agentic else "")
    kpi(c5, "Analyst time saved", f"{saved_min / 60:.1f} h" if agentic else "-",
        f"vs {A['manual_min']} min/alert manual" if agentic else "")
    st.write("")

    b1, b2, b3 = st.columns([1.3, 1.3, 3])
    pending = [a for a in alerts if not (results.get(a.alert_id) or {}).get("mode") == ("agentic" if ss["api_key"] else "rules-only")]
    if b1.button(f"Run agents on {len(pending)} pending alert(s)", type="primary", disabled=not pending,
                 width="stretch"):
        prog = st.progress(0.0, text="Starting...")
        errors = []
        for i, a in enumerate(pending):
            prog.progress(i / len(pending), text=f"{a.alert_id} - {a.customer_name}")
            try:
                run_case(a, on_step=lambda ag, stt, rec: prog.progress(i / len(pending), text=f"{a.alert_id}: {ag} ({stt})"))
            except Exception as e:
                errors.append(f"{a.alert_id}: {e}")
        prog.progress(1.0, text="Done")
        if errors:
            st.error("Some alerts failed (usually free-tier rate limits - raise the delay in Advanced and re-run):\n\n" +
                     "\n".join(errors[:5]))
        st.rerun()
    if b2.button("Clear all results", width="stretch"):
        store.clear()
        audit.log("Operator", "results_cleared", "-", {})
        st.rerun()
    if not ss["api_key"]:
        b3.info("No API key: runs in rules-only mode (data pull + regulation retrieval, everything routed to humans). "
                "Add a Gemini key in the sidebar for the full agent team.")

    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"AI risk score": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%d"),
                                "TMS priority": st.column_config.NumberColumn(format="%d")})

    if agentic:
        g1, g2 = st.columns(2)
        dd = pd.DataFrame([{"Alert": r["alert_id"], "Score": r["triage"]["risk_score"],
                            "Route": ROUTE_STYLE[r["route"]["route"]][0]} for r in agentic])
        fig = px.bar(dd.sort_values("Score"), x="Score", y="Alert", color="Route", orientation="h",
                     color_discrete_map={v[0]: v[1] for v in ROUTE_STYLE.values()}, height=330,
                     title="AI risk score by alert")
        fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", legend_title=None,
                          font=dict(color=SLATE))
        fig.add_vline(x=25, line_dash="dot", line_color=MUTE)
        fig.add_vline(x=60, line_dash="dot", line_color=MUTE)
        g1.plotly_chart(fig, width="stretch")
        rc = pd.Series([h.rule_id for a in alerts for h in a.hits]).value_counts().reset_index()
        rc.columns = ["Rule", "Alerts"]
        rc["Rule name"] = rc.Rule.map(RULES)
        fig2 = px.bar(rc, x="Alerts", y="Rule", orientation="h", hover_data=["Rule name"], height=330,
                      title="Which TMS rules fired", color_discrete_sequence=[NAVY])
        fig2.update_layout(margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", font=dict(color=SLATE))
        g2.plotly_chart(fig2, width="stretch")
        if humans:
            st.caption(f"Human-agent agreement so far: {agree}/{len(humans)} decisions agreed with the agent.")


# ------------------------------------------------------------------ PAGE: investigate
elif page == "Investigate a case":
    st.markdown("## Investigate a case")
    labels = [f"{a.alert_id} | {a.customer_name} | {', '.join(h.rule_id for h in a.hits)}" for a in alerts]
    idx = st.selectbox("Alert", range(len(alerts)), format_func=lambda i: labels[i],
                       index=ss.get("sel_idx", 0))
    ss["sel_idx"] = idx
    alert = alerts[idx]
    cust = customers[customers.cust_id == alert.cust_id].iloc[0]
    tx = txns[txns.cust_id == alert.cust_id].sort_values("ts")
    res = store.load(alert.alert_id)

    top1, top2 = st.columns([3, 1.2])
    with top1:
        st.markdown(f"### {cust['name']}  <span class='note'>{cust['occupation']} · {cust['segment']} · "
                    f"risk {cust['risk_category']}{' · PEP' if cust['pep'] else ''}</span>", unsafe_allow_html=True)
        for h in alert.hits:
            tag = pill("hard stop", RED) if h.hard_stop else (pill("reporting", TEAL) if h.reporting_only else "")
            st.markdown(f"<div class='card'><b>{h.rule_id} · {h.name}</b> {tag}<br><span class='note'>{h.detail}</span></div>",
                        unsafe_allow_html=True)
    with top2:
        st.markdown(f"**Status** {route_badge(res)}", unsafe_allow_html=True)
        mode = "agent team" if ss["api_key"] else "rules-only pipeline"
        go_btn = st.button(f"Run {mode}", type="primary", width="stretch")
        if res:
            st.caption(f"Last run {res.get('started', '')[:16].replace('T', ' ')} · {res.get('secs', '?')} s"
                       + (f" · {res.get('model')}" if res.get("model") else ""))

    if go_btn:
        with st.status("Agents working...", expanded=True) as status:
            def on_step(agent, state, rec):
                if state == "running":
                    st.write(f"▸ **{agent}** ...")
                elif state == "done":
                    st.write(f"  ✓ {rec['summary']}  _( {rec['secs']} s )_")
                else:
                    st.write(f"  ✗ {rec['summary']}")
            try:
                res = run_case(alert, on_step)
                status.update(label=f"Done in {res['secs']} s - {res['route']['label']}", state="complete", expanded=False)
            except Exception as e:
                status.update(label="Agent run failed", state="error")
                st.error(f"{e}\n\nIf this is a 429/quota error, wait a minute or raise the delay in the sidebar.")
                res = store.load(alert.alert_id)

    tabs = st.tabs(["Decision", "Memo", "Evidence", "Regulations used", "Agent trace & guardrails",
                    "What the AI saw", "Transactions"])

    # ---- Decision
    with tabs[0]:
        if not res:
            st.info("Run the pipeline to see the assessment.")
        elif res.get("mode") == "rules-only":
            st.warning("Rules-only run: the case file and regulations are prepared, but no AI judgement was made. "
                       "In the legacy process this alert goes to a human analyst who does everything else manually. "
                       "Add a Gemini key and re-run to see the agent team.")
        else:
            tri, route = res["triage"], res["route"]
            col = {"CLOSE_FALSE_POSITIVE": GREEN, "ENHANCED_MONITORING": AMBER, "ESCALATE_STR_REVIEW": RED}[tri["disposition"]]
            d1, d2, d3 = st.columns([1, 1.3, 2.2])
            g = go.Figure(go.Indicator(mode="gauge+number", value=tri["risk_score"], number={"font": {"color": NAVY}},
                                       gauge={"axis": {"range": [0, 100]}, "bar": {"color": col},
                                              "steps": [{"range": [0, 25], "color": "#EEF3EF"},
                                                        {"range": [25, 60], "color": "#F7F1E6"},
                                                        {"range": [60, 100], "color": "#F5E9E9"}]}))
            g.update_layout(height=190, margin=dict(l=10, r=10, t=10, b=0))
            d1.plotly_chart(g, width="stretch")
            d2.markdown(f"**Agent recommendation**<br>{pill(DISP_LABEL[tri['disposition']], col)}<br><br>"
                        f"**Confidence** {tri['confidence']:.0%}<br>**Typologies** {', '.join(tri.get('typologies') or ['-'])}",
                        unsafe_allow_html=True)
            rlab, rcol = ROUTE_STYLE[route["route"]]
            d3.markdown(f"**Routed to** {pill(rlab, rcol)}", unsafe_allow_html=True)
            for r in route["reasons"]:
                d3.markdown(f"<span class='note'>• {r}</span>", unsafe_allow_html=True)
            st.markdown(f"> {um(res, tri.get('summary', ''))}")
            if tri.get("reporting_obligations"):
                st.markdown("**Statutory reporting obligations (separate from suspicion)**")
                for ro in tri["reporting_obligations"]:
                    st.markdown(f"- **{ro.get('report')}** - {um(res, ro.get('basis', ''))} `{', '.join(ro.get('clause_ids', []))}`")

            st.divider()
            st.markdown("#### Human decision")
            h = res.get("human")
            if h:
                st.success(f"{h['decision']} - by {h['reviewer']} ({h['role']}) on {h['ts'][:16].replace('T', ' ')}"
                           + (f"  \nReason: {h['reason']}" if h.get("reason") else ""))
            with st.form(f"human_{alert.alert_id}"):
                f1, f2 = st.columns(2)
                reviewer = f1.text_input("Reviewer name", value=ss.get("reviewer", ""))
                role = f2.selectbox("Role", ["L2 AML Analyst", "Principal Officer", "QA Sampler"])
                options = ["Agree with agent recommendation", "Override: close as false positive",
                           "Override: enhanced monitoring", "Override: escalate to Principal Officer"]
                if role == "Principal Officer":
                    options += ["Principal Officer: suspicion concluded - file STR", "Principal Officer: no STR - close"]
                decision = st.radio("Decision", options)
                reason = st.text_area("Reason (mandatory for overrides and STR decisions)")
                if st.form_submit_button("Record decision", type="primary"):
                    if not reviewer:
                        st.error("Enter reviewer name.")
                    elif not decision.startswith("Agree") and len(reason.strip()) < 10:
                        st.error("Give a reason (10+ characters) for this decision - it goes into the audit trail.")
                    else:
                        ss["reviewer"] = reviewer
                        rec = {"decision": decision, "reviewer": reviewer, "role": role, "reason": reason,
                               "ts": datetime.now().isoformat(timespec="seconds"),
                               "agent_disposition": tri["disposition"], "agent_score": tri["risk_score"]}
                        if "file STR" in decision:
                            from kavach.agents import working_days_after
                            rec["str_due"] = working_days_after(datetime.now().date(), 7).isoformat()
                        res["human"] = rec
                        store.save(res)
                        audit.log(f"Human: {reviewer} ({role})", "decision", alert.alert_id, rec)
                        st.rerun()
            st.caption("Agents never file STRs, restrict accounts or contact customers. Every human decision is written to the "
                       "hash-chained audit log.")

    # ---- Memo
    with tabs[1]:
        if res and res.get("memo"):
            st.markdown(res["memo"])
            st.download_button("Download memo (.md)", res["memo"], file_name=f"{alert.alert_id}_memo.md")
            if res.get("revisions"):
                st.caption("This memo was revised once after the QA agent rejected the first draft.")
        else:
            st.info("The Memo Drafting Agent runs in agentic mode.")

    # ---- Evidence
    with tabs[2]:
        if res and res.get("triage"):
            tri = res["triage"]
            e1, e2 = st.columns(2)
            e1.markdown("**Red flags**")
            for rf in tri.get("red_flags", []):
                ids = " ".join(rf.get("txn_ids", [])[:8])
                cl = " ".join(rf.get("clause_ids", []))
                e1.markdown(f"<div class='card' style='border-color:{RED}'><b>{um(res, rf.get('finding'))}</b><br>"
                            f"<span class='note'>{um(res, rf.get('evidence', ''))}</span><br>"
                            f"<span class='note'>{ids}{' · ' + cl if cl else ''}</span></div>", unsafe_allow_html=True)
            e2.markdown("**Mitigating factors**")
            for m in tri.get("mitigating_factors", []) or [{"finding": "None identified", "evidence": ""}]:
                e2.markdown(f"<div class='card' style='border-color:{GREEN}'><b>{um(res, m.get('finding'))}</b><br>"
                            f"<span class='note'>{um(res, m.get('evidence', ''))}</span></div>", unsafe_allow_html=True)
            e2.markdown("**Information gaps**")
            for gp in tri.get("information_gaps", []) or ["None"]:
                e2.markdown(f"- {um(res, gp)}")
            e2.markdown("**Recommended next steps (internal)**")
            for sp in tri.get("recommended_next_steps", []) or ["-"]:
                e2.markdown(f"- {um(res, sp)}")
        if res and res.get("case"):
            st.markdown("**Computed by the Context Agent (deterministic, from core-banking data)**")
            a = res["case"]["activity_92d"]
            k1, k2, k3, k4 = st.columns(4)
            kpi(k1, "Credits (92 days)", a["total_credits"], f"peer median {a['peer_median_3m_credits_same_segment']}")
            kpi(k2, "Cash credits", a["cash_credits"], f"cash debits {a['cash_debits']}")
            kpi(k3, "Moved out < 24h", f"{a['share_of_credits_moved_out_within_24h']:.0%}", "of credits")
            kpi(k4, "Turnover / avg balance", f"{a['credit_turnover_to_avg_balance']}x", f"avg bal {a['avg_balance']}")
            c = res["case"]["customer"]
            st.json({k: c[k] for k in ["declared_annual_income", "expected_monthly_turnover", "risk_category", "pep",
                                       "account_open_date", "last_kyc_update", "kyc_periodic_update_overdue",
                                       "documents_on_file", "kyc_notes"]}, expanded=False)

    # ---- Regulations
    with tabs[3]:
        if res and res.get("regs"):
            cited = set()
            if res.get("triage"):
                for rf in res["triage"].get("red_flags", []):
                    cited |= set(rf.get("clause_ids", []))
                for ro in res["triage"].get("reporting_obligations", []):
                    cited |= set(ro.get("clause_ids", []))
            for r in res["regs"]:
                mark = pill("cited", NAVY) if r["id"] in cited else ""
                with st.expander(f"{r['id']} · {r['title']}  (retrieved for {r.get('retrieved_for')}, BM25 {r.get('score')})"):
                    st.markdown(f"{mark} <span class='note'>{r['source']}</span>", unsafe_allow_html=True)
                    st.write(r["text"])
                    if r.get("matched_terms"):
                        st.caption("Matched terms: " + ", ".join(r["matched_terms"]))
        else:
            st.info("Run the pipeline first.")

    # ---- Trace
    with tabs[4]:
        if res:
            tr = pd.DataFrame(res["steps"])
            st.dataframe(tr, hide_index=True, width="stretch")
            if res.get("checks"):
                st.markdown("**Deterministic guardrails (code, not AI)**")
                st.dataframe(pd.DataFrame(res["checks"]).assign(passed=lambda d: d.passed.map({True: "PASS", False: "FAIL"})),
                             hide_index=True, width="stretch")
            if res.get("qa"):
                st.markdown(f"**QA / Critic agent verdict: {res['qa']['verdict']}**")
                for i in res["qa"].get("issues", []):
                    st.markdown(f"- [{i.get('severity')}] {i.get('issue')} → _{i.get('fix')}_")
            if res.get("llm_usage"):
                u = res["llm_usage"]
                st.caption(f"AI calls: {u['calls']} · input tokens {u['input_tokens']:,} · output tokens "
                           f"{u['output_tokens']:,} · retries {u['retries']}")

    # ---- What the AI saw
    with tabs[5]:
        if res and res.get("masked_case"):
            st.markdown("Personal identifiers are tokenised **before** anything leaves the bank. The memo is "
                        "re-identified locally for the reviewer.")
            m1, m2 = st.columns(2)
            m1.markdown("**Token map (stays inside the bank)**")
            m1.dataframe(pd.DataFrame([{"Token": k, "Real value": v} for k, v in res["masker_map"].items()]),
                         hide_index=True, width="stretch")
            m2.markdown("**Customer block as sent to the AI**")
            m2.json(res["masked_case"]["customer"])
            with st.expander("Full masked case file sent to the AI"):
                st.json(res["masked_case"])

    # ---- Transactions
    with tabs[6]:
        flagged = set(i for h in alert.hits for i in h.txn_ids)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tx.ts, y=tx.balance_after, mode="lines", line=dict(color=MUTE, width=1.4),
                                 name="Balance"))
        f = tx[tx.txn_id.isin(flagged)]
        fig.add_trace(go.Scatter(x=f.ts, y=f.balance_after, mode="markers", marker=dict(color=RED, size=7),
                                 name="Flagged txn", text=f.apply(lambda r: f"{r.txn_id} {r.direction} {r.channel} {inr(r.amount)}", axis=1),
                                 hoverinfo="text"))
        fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", font=dict(color=SLATE),
                          yaxis_title="Balance (Rs)")
        st.plotly_chart(fig, width="stretch")
        show = tx.assign(flag=tx.txn_id.isin(flagged).map({True: "●", False: ""}))[
            ["flag", "txn_id", "ts", "direction", "channel", "amount", "counterparty", "narration", "branch", "balance_after"]]
        only = st.toggle("Show flagged transactions only", value=True)
        st.dataframe(show[show.flag == "●"] if only and flagged else show, hide_index=True, width="stretch",
                     column_config={"amount": st.column_config.NumberColumn(format="%.0f"),
                                    "balance_after": st.column_config.NumberColumn(format="%.0f")})


# ------------------------------------------------------------------ PAGE: governance
elif page == "Governance & audit":
    st.markdown("## Governance & audit")
    st.markdown("#### Autonomy matrix - what the agents may and may not do")
    st.dataframe(pd.DataFrame([
        ["Pull data, compute evidence, retrieve regulations", "Autonomous", "Context, RAG agents", "Read-only access"],
        ["Score risk, recommend disposition, draft memo", "Autonomous (recommend only)", "Triage, Memo agents", "Every claim must cite txn ids and clause ids"],
        ["Close alert as false positive", "Autonomous only if score < 25, confidence >= 0.80, no hard-stop rule, QA pass, all guardrails pass", "Policy engine", "10% random human QA sample"],
        ["Enhanced monitoring / KYC refresh", "Human (L2) approves", "L2 analyst", "Agent proposes"],
        ["Conclude suspicion and file STR to FIU-IND", "Human only", "Principal Officer", "7 working-day clock starts at conclusion"],
        ["Restrict / freeze account", "Never by agent", "-", "RBI: no restriction merely on basis of STR"],
        ["Contact customer about alert", "Never by agent", "-", "Tipping-off prohibited"],
    ], columns=["Action", "Autonomy level", "Who", "Control"]), hide_index=True, width="stretch")

    results = store.all()
    agentic = [r for r in results.values() if r.get("mode") == "agentic"]
    st.markdown("#### Guardrail performance")
    if agentic:
        rows = []
        for r in agentic:
            for c in r.get("checks", []):
                rows.append({"Guardrail": f"{c['id']} {c['name']}", "passed": c["passed"]})
        g = pd.DataFrame(rows).groupby("Guardrail").passed.agg(["count", "sum"]).reset_index()
        g.columns = ["Guardrail", "Checks run", "Passed"]
        g["Caught"] = g["Checks run"] - g["Passed"]
        c1, c2 = st.columns([2, 1])
        c1.dataframe(g, hide_index=True, width="stretch")
        tot = pd.DataFrame([r["llm_usage"] for r in agentic]).sum()
        qa_fail = sum(1 for r in agentic if r.get("revisions"))
        kpi(c2, "QA rejections -> revised", qa_fail, f"of {len(agentic)} memos")
        c2.write("")
        kpi(c2, "AI tokens used", f"{int(tot.input_tokens + tot.output_tokens):,}", f"{int(tot.calls)} calls, {int(tot.retries)} retries")
        humans = [r for r in agentic if r.get("human")]
        if humans:
            st.markdown("#### Human oversight")
            hd = pd.DataFrame([{**r["human"], "alert": r["alert_id"]} for r in humans])
            st.dataframe(hd[["alert", "reviewer", "role", "agent_disposition", "agent_score", "decision", "reason", "ts"]],
                         hide_index=True, width="stretch")
    else:
        st.info("Run the agents on some alerts to populate guardrail statistics.")

    st.markdown("#### Tamper-evident audit log")
    ok, msg = audit.verify()
    (st.success if ok else st.error)(f"Hash-chain verification: {msg}")
    ent = audit.entries()
    if ent:
        ad = pd.DataFrame(ent)
        ad["payload"] = ad.payload.map(lambda p: json.dumps(p, ensure_ascii=False)[:160])
        ad["hash"] = ad.hash.str[:12] + "..."
        ad["prev_hash"] = ad.prev_hash.str[:12]
        st.dataframe(ad.iloc[::-1][["ts", "actor", "action", "alert_id", "payload", "prev_hash", "hash"]],
                     hide_index=True, width="stretch", height=380)
        st.download_button("Export audit log (JSONL)", audit.path.read_text(encoding="utf-8"), file_name="kavach_audit_log.jsonl")
    st.caption("Each entry stores the SHA-256 hash of the previous one. Editing any past entry breaks the chain, which the "
               "verification above detects. Records are retained per RBI KYC MD para 46 (five years).")


# ------------------------------------------------------------------ PAGE: regulatory library
elif page == "Regulatory library":
    st.markdown("## Regulatory library (RAG corpus)")
    st.markdown("<div class='note'>Paraphrased clauses from the PML (Maintenance of Records) Rules, 2005, RBI circulars on PMLA "
                "obligations and the RBI Master Direction - KYC, 2016 (as amended), plus the simulated bank's internal SOP. "
                "Verify against the official text before any real-world use.</div>", unsafe_allow_html=True)
    q = st.text_input("Test the retriever - type what an analyst would search", "student account receiving many UPI transfers moved out same day")
    if q:
        for r in ix.search(q, k=5):
            st.markdown(f"<div class='card'><b>{r['id']}</b> · {r['title']} <span class='note'>(BM25 {r['score']}; "
                        f"matched: {', '.join(r['matched_terms'])})</span><br><span class='note'>{r['text']}</span></div>",
                        unsafe_allow_html=True)
    st.divider()
    lib = pd.DataFrame(ix.docs)[["id", "type", "title", "source", "text"]]
    st.dataframe(lib, hide_index=True, width="stretch", height=420)


# ------------------------------------------------------------------ PAGE: architecture
elif page == "Architecture":
    st.markdown("## Solution architecture")
    st.image(str(ROOT / "assets" / "architecture.png"), width="stretch")
    st.markdown("""
| # | Agent | Type | What it does | Why it is not the LLM's job |
|---|---|---|---|---|
| 1 | Detection | Rules | Fires TMS scenarios R01-R09 over 92 days of transactions | Deterministic, explainable to the regulator |
| 2 | Context | Code | Builds the case file: profile, peer comparison, turnover, 24h pass-through share, KYC staleness | Numbers must be computed, never generated |
| 3 | Privacy Guard | Code | Tokenises name, account, PAN, individual counterparties; drops DOB | Data-protection control before any external call |
| 4 | Regulatory RAG | Retrieval | Pulls the relevant PMLA / RBI / SOP clauses per rule fired | Grounds the AI in citable text |
| 5 | Triage Analyst | LLM | Weighs red flags against mitigants; score, disposition, reporting obligations | Judgement across messy evidence |
| 6 | Memo Drafting | LLM | Writes the audit-ready disposition memo, STR grounds when escalating | Drafting at analyst quality |
| 7 | QA / Critic | LLM + code | Checks every claim against the case file; 7 hard guardrails; one revision loop | Separation of maker and checker |
| 8 | Policy Engine | Code | Applies the autonomy matrix and routes the case | Decision rights stay with the bank, not the model |
""")
    st.markdown("**Stack:** Python · Streamlit UI · Gemini API (REST, JSON mode, model fallback) · BM25 retrieval · "
                "SHA-256 hash-chained audit log. Production path: swap BM25 for a vector store, Gemini for a "
                "bank-hosted model, and the CSV loader for core-banking / FinnOne / Finacle connectors (MCP / API).")


# ------------------------------------------------------------------ PAGE: ROI
elif page == "ROI model":
    st.markdown("## ROI and agency-cost model")
    st.markdown("<div class='note'>Every number below is an editable assumption, not a claim. Set them to the bank you are "
                "modelling. Auto-close share is taken from this prototype's own results once agents have run.</div>",
                unsafe_allow_html=True)
    A = ss["assump"]
    results = store.all()
    agentic = [r for r in results.values() if r.get("mode") == "agentic"]
    obs_auto = (sum(1 for r in agentic if r["route"]["route"] == "AUTO_CLOSE") / len(agentic)) if agentic else 0.3
    c1, c2, c3 = st.columns(3)
    A["alerts_per_month"] = c1.number_input("Alerts per month", 100, 200000, A["alerts_per_month"], 100)
    A["manual_min"] = c1.number_input("Manual minutes per alert (today)", 5, 240, A["manual_min"])
    A["assisted_min"] = c1.number_input("Human minutes per alert with agent memo", 1, 120, A["assisted_min"])
    A["analyst_cost_month"] = c2.number_input("Analyst cost to company per month (Rs)", 20000, 500000, A["analyst_cost_month"], 5000)
    A["work_hours_month"] = c2.number_input("Productive hours per analyst per month", 80, 220, A["work_hours_month"])
    auto_share = c2.slider("Share auto-closed by agents", 0.0, 0.8, float(round(obs_auto, 2)), 0.01,
                           help=f"Prototype observed: {obs_auto:.0%}" if agentic else "Run agents to observe a real value")
    A["llm_cost_per_alert"] = c3.number_input("AI cost per alert (Rs)", 0.0, 100.0, float(A["llm_cost_per_alert"]), 0.5)
    A["build_cost"] = c3.number_input("One-time build & integration (Rs)", 0, 50000000, A["build_cost"], 100000)
    A["run_cost_year"] = c3.number_input("Annual run cost: infra, MLOps, model risk (Rs)", 0, 50000000, A["run_cost_year"], 100000)
    qa_sample = 0.10
    N = A["alerts_per_month"]
    rate = A["analyst_cost_month"] / A["work_hours_month"] / 60
    manual = N * A["manual_min"]
    agent = N * auto_share * qa_sample * A["assisted_min"] + N * (1 - auto_share) * A["assisted_min"]
    save_month = (manual - agent) * rate - N * A["llm_cost_per_alert"]
    save_year = save_month * 12 - A["run_cost_year"]
    fte = (manual - agent) / 60 / A["work_hours_month"]
    payback = A["build_cost"] / (save_year / 12) if save_year > 0 else float("inf")
    k1, k2, k3, k4 = st.columns(4)
    kpi(k1, "Analyst hours freed / month", f"{(manual - agent) / 60:,.0f}", f"{fte:.1f} FTE equivalent")
    kpi(k2, "Net saving / year", inr(save_year), "after AI + run cost")
    kpi(k3, "Payback", f"{payback:.1f} months" if payback != float('inf') else "n/a", "on build cost")
    kpi(k4, "Cost per alert", f"{inr(manual * rate / N)} → {inr((agent * rate + N * A['llm_cost_per_alert']) / N)}", "manual → agentic")
    st.write("")
    fig = go.Figure(go.Waterfall(x=["Manual cost / yr", "Analyst time saved", "AI usage", "Run cost", "Agentic cost / yr"],
                                 measure=["absolute", "relative", "relative", "relative", "total"],
                                 y=[manual * rate * 12, -(manual - agent) * rate * 12, N * A["llm_cost_per_alert"] * 12,
                                    A["run_cost_year"], 0],
                                 decreasing={"marker": {"color": GREEN}}, increasing={"marker": {"color": RED}},
                                 totals={"marker": {"color": NAVY}}, connector={"line": {"color": MUTE}}))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white", font=dict(color=SLATE),
                      yaxis_title="Rs per year")
    st.plotly_chart(fig, width="stretch")
    st.markdown("#### Agency costs introduced by delegating to AI agents")
    st.markdown("""
| Agency cost | How it shows up | Control in KAVACH | Residual cost |
|---|---|---|---|
| **Monitoring** | Humans must check agent output | Deterministic guardrails G1-G7, QA agent, 10% sampling of auto-closures | Sampler time (in model above) |
| **Bonding** | Agent must commit to verifiable behaviour | Mandatory citations to clause ids and txn ids; JSON-only outputs; hash-chained log | Engineering + model-risk validation |
| **Residual loss** | A missed STR (false negative) | Hard-stop rules can never be auto-closed; only low-score, high-confidence cases close | Regulatory penalty risk - set conservatively |
| **Goal misalignment** | Model optimises for closing alerts | Model is never rewarded on closure rate; Policy engine, not model, holds decision rights | Periodic back-testing on labelled cases |
""")


# ------------------------------------------------------------------ PAGE: about
elif page == "About the data":
    st.markdown("## About the data")
    st.markdown("""All customers, accounts, counterparties and the watchlist are **synthetic** (seeded generator,
`kavach/data_gen.py`) for a simulated bank, *Awadh Small Finance Bank*. Real customer data cannot be used in a student
project, and the brief allows a simulated business unit. The planted scenarios are realistic Indian AML typologies;
the agents are **not told which is which**.""")
    sc = customers[customers.scenario != "background"][["cust_id", "name", "occupation", "segment", "scenario"]]
    with st.expander("Answer key: planted scenarios (hide during the demo)"):
        st.dataframe(sc, hide_index=True, width="stretch")
        st.caption("S = genuinely suspicious pattern; F = looks suspicious to rules but is explainable from documents on file.")
    c1, c2 = st.columns(2)
    c1.markdown("**Customers**")
    c1.dataframe(customers.drop(columns=["scenario"]), hide_index=True, width="stretch", height=300)
    c2.markdown("**Transactions**")
    c2.dataframe(txns.head(500), hide_index=True, width="stretch", height=300)
    st.markdown("**Demo watchlist (fictional entries, not the real UNSC list)**")
    st.dataframe(pd.DataFrame(DEMO_WATCHLIST), hide_index=True, width="stretch")
    st.caption(f"Simulated 'today' for KYC staleness checks: {AS_OF:%d %b %Y}.")
