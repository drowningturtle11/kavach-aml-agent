"""KAVACH - Agentic AML Alert Triage (MAAO term project, Track A prototype).

Run:  streamlit run app.py
"""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents import Orchestrator, inr, AS_OF
from audit import AuditLog, CaseStore
from data_gen import generate, DEMO_WATCHLIST
from detection import run_detection, RULES
from llm import GeminiClient, LLMError, MODELS
from retrieval import RegIndex, EmbeddingCache
from ingest import UserLibrary, file_to_docs
import retrieval
import mapper
import custom_rules as crules
import policy as pol

ROOT = Path(__file__).parent
DATA = ROOT / "data"
st.set_page_config(page_title="Kavach - Agentic AML Triage", page_icon=None, layout="wide")

NAVY, SLATE, MUTE = "#1F3A5F", "#4A5568", "#8A94A6"
RED, AMBER, GREEN, TEAL = "#9B2C2C", "#B7791F", "#2F6B4F", "#2C5F6E"
ROUTE_STYLE = {"AUTO_CLOSE": ("Auto-closed", GREEN), "L2_HUMAN_REVIEW": ("Human L2 review", AMBER),
               "PRINCIPAL_OFFICER": ("Principal Officer", RED), "AUTO_ACTION": ("Handled by agent", TEAL)}
AUTO_ROUTES = ("AUTO_CLOSE", "AUTO_ACTION")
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
RT = DATA / "runtime"
RT.mkdir(parents=True, exist_ok=True)
UP_TX, UP_CU = RT / "uploaded_tx.pkl", RT / "uploaded_customers.pkl"
UP_META = RT / "uploaded_meta.json"
SETTINGS = RT / "rule_settings.json"
rule_store = crules.RuleStore(RT / "custom_rules.json")
policy_store = pol.PolicyStore(RT / "autonomy_policy.json")
POLICY = policy_store.load()
ss = st.session_state


@st.cache_data(show_spinner=False)
def load_demo():
    return generate()


TX_COLS = ["txn_id", "cust_id", "ts", "direction", "channel", "amount", "counterparty", "counterparty_type",
           "narration", "branch", "balance_after"]


def load_dataset(name):
    if name == "uploaded" and UP_TX.exists():
        return pd.read_pickle(UP_CU), pd.read_pickle(UP_TX)
    if name == "demo":
        return load_demo()
    c, _ = load_demo()
    t = pd.DataFrame({c_: pd.Series(dtype="float64" if c_ in ("amount", "balance_after") else "object") for c_ in TX_COLS})
    t["ts"] = pd.to_datetime(t["ts"])
    return c.iloc[0:0].copy(), t


@st.cache_data(show_spinner=False)
def detect_cached(ds, data_sig, rules_json, disabled_json):
    c, t = load_dataset(ds)
    return run_detection(c, t, DEMO_WATCHLIST, json.loads(rules_json), set(json.loads(disabled_json)))


def read_settings():
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8"))
    except Exception:
        return {"disabled": []}


@st.cache_resource(show_spinner=False)
def build_index(sig: str, docs_json: str):
    return RegIndex(json.loads(docs_json))


# the app starts with NO data: the user uploads a file (or explicitly loads the demo)
DS = ss.get("dataset", "uploaded" if UP_TX.exists() else "none")
if DS == "uploaded" and not UP_TX.exists():
    DS = "none"
customers, txns = load_dataset(DS)
custom = rule_store.load()
settings = read_settings()
retrieval.RULE_QUERIES.update({r["id"]: (r.get("regulation_hint") or r["name"]) for r in custom})
data_sig = str(UP_TX.stat().st_mtime) if DS == "uploaded" else "demo"
alerts = detect_cached(DS, data_sig, json.dumps(custom, sort_keys=True), json.dumps(sorted(settings["disabled"])))
_valid = {a.alert_id: a.cust_id for a in alerts}


class _Store(CaseStore):
    """Only returns stored results that still belong to the same alert (rules or data may have changed)."""
    def load(self, alert_id):
        r = super().load(alert_id)
        return r if r and r.get("cust_id") == _valid.get(alert_id) else None

    def all(self):
        return {k: v for k, v in super().all().items() if v.get("cust_id") == _valid.get(k)}


user_lib = UserLibrary(RT / "user_library.json")
BASE_DOCS = json.loads((ROOT / "regulations.json").read_text(encoding="utf-8"))
audit = AuditLog(RT / "audit_log.jsonl")
store = _Store(RT / f"cases_{DS}")
alert_by_id = {a.alert_id: a for a in alerts}
ss.setdefault("assump", dict(alerts_per_month=4000, manual_min=45, assisted_min=15, analyst_cost_month=75000,
                             work_hours_month=160, llm_cost_per_alert=2.0, build_cost=5000000, run_cost_year=2500000))


def pill(text, color):
    return f'<span class="pill" style="background:{color}">{text}</span>'


def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>',
                 unsafe_allow_html=True)


def peers_for(cust):
    seg_ids = customers[(customers.segment == cust.segment) & (customers.cust_id != cust.cust_id)
                        & (customers.scenario.isin(["background", "uploaded"]))].cust_id
    return txns[txns.cust_id.isin(seg_ids) & (txns.direction == "CR")].groupby("cust_id").amount.sum()


def get_llm():
    key = ss.get("api_key") or ""
    if not key:
        return None
    if ss.get("_llm_key") != (key, ss.get("model")):
        ss["_llm"] = GeminiClient(key, ss.get("model", MODELS[0]), min_interval=float(ss.get("throttle", 1.0)))
        ss["_llm_key"] = (key, ss.get("model"))
    return ss["_llm"]


def run_case(alert, on_step=None):
    cust = customers[customers.cust_id == alert.cust_id].iloc[0]
    tx = txns[txns.cust_id == alert.cust_id]
    llm = get_llm()
    audit.log("Orchestrator", "case_started", alert.alert_id, {"mode": "agentic" if llm else "rules-only",
                                                                 "model": llm.model if llm else None})
    res = Orchestrator(ix, llm, audit, POLICY).run(alert, cust, tx, peers_for(cust), on_step=on_step)
    res["model"] = llm.model if llm else None
    old = store.load(alert.alert_id)
    if old and old.get("human") and old.get("mode") == res["mode"]:
        res["human_history"] = old.get("human_history", []) + [old["human"]]
    store.save(res)
    return res


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown(f"<h2 style='margin-bottom:0'>KAVACH</h2><div class='note'>Agentic AML alert triage<br>"
                f"{ {'demo': 'Demo data (simulated bank)', 'uploaded': 'Your uploaded data'}.get(DS, 'No data loaded')}</div>", unsafe_allow_html=True)
    page = st.radio("Navigate", ["Alert queue", "Investigate a case", "Data & rules", "Autonomy policy",
                                 "Governance & audit",
                                 "Regulatory library",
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
        ss["throttle"] = st.slider("Seconds between AI calls", 0.0, 10.0, float(ss.get("throttle", 1.0)), 0.5,
                                   help="Pause between AI calls. 1 second is usually fine; the app waits automatically if Google rate-limits. Raise it only if many alerts fail.")
    if st.button("Test connection", width="stretch", disabled=not ss["api_key"]):
        try:
            with st.spinner("Checking the key... if Google is busy this can take up to a minute."):
                m = GeminiClient(ss["api_key"], ss["model"], min_interval=0).ping()
            st.success(f"Connected: {m}")
            ss["model"] = m
        except LLMError as e:
            st.error(str(e)[:300])
    if ss["api_key"]:
        st.caption("Mode: **Agentic** (rules + AI agents)")
    else:
        st.caption("Mode: **Rules-only** (legacy TMS). Add a key to switch on the AI agents.")
    ss["use_emb"] = st.toggle("Embedding search (hybrid RAG)", value=ss.get("use_emb", True),
                              help="Meaning-based search with Gemini embeddings, fused with keyword search. Needs the API key.")


def current_index():
    docs = BASE_DOCS + user_lib.load()
    dj = json.dumps(docs, ensure_ascii=False, sort_keys=True)
    sig = hashlib.sha1(dj.encode()).hexdigest()
    idx = build_index(sig, dj)
    want = bool(ss.get("api_key")) and ss.get("use_emb", True)
    idx.active = want
    if want and idx.vectors is None and ss.get("_emb_fail") != (sig, ss["api_key"]):
        try:
            with st.spinner("Embedding the regulation library (one-time, a few seconds)..."):
                idx.enable_embeddings(GeminiClient(ss["api_key"], min_interval=0),
                                      EmbeddingCache(DATA / "runtime" / "emb_cache.json"))
            ss.pop("_emb_err", None)
        except Exception as e:
            ss["_emb_fail"] = (sig, ss["api_key"])
            ss["_emb_err"] = str(e)[:300]
    return idx


ix = current_index()
KEEP_KEYS = {"api_key", "model", "throttle", "use_emb", "reviewer", "_llm", "_llm_key"}


def start_fresh(reset_policy: bool):
    """Wipes data, alerts, AI results, custom rules and uploaded documents. The audit log is kept (tamper-evident)."""
    import shutil
    for pth in (UP_TX, UP_CU, UP_META, SETTINGS, rule_store.path, user_lib.path):
        pth.unlink(missing_ok=True)
    for d in RT.glob("cases_*"):
        shutil.rmtree(d, ignore_errors=True)
    if reset_policy:
        policy_store.reset()
    gen = ss.get("upl_gen", 0) + 1
    for k in list(ss.keys()):
        if k not in KEEP_KEYS:
            del ss[k]
    ss["upl_gen"] = gen          # new widget keys -> upload boxes come back empty
    ss["dataset"] = "none"
    st.cache_data.clear()
    audit.log("Operator", "start_fresh", "-", {"policy_reset": reset_policy})


with st.sidebar:
    st.caption("RAG search: **Hybrid** (keyword + embeddings)" if ix.mode == "hybrid"
               else "RAG search: **Keyword only** (BM25)")
    st.divider()
    if not ss.get("confirm_reset"):
        if st.button("Start fresh", width="stretch",
                     help="Clears data, alerts, AI results, your rules and uploaded documents."):
            ss["confirm_reset"] = True
            st.rerun()
    else:
        st.warning("This clears your uploaded data, all alerts and AI results, your custom rules and uploaded "
                   "documents. The audit log is kept.")
        rp = st.checkbox("Also reset the autonomy policy to default")
        y, n = st.columns(2)
        if y.button("Yes, clear", type="primary", width="stretch"):
            start_fresh(rp)
            st.rerun()
        if n.button("Cancel", width="stretch"):
            ss["confirm_reset"] = False
            st.rerun()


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
if DS == "none" and page in ("Alert queue", "Investigate a case", "About the data"):
    st.markdown("## No data loaded yet")
    st.markdown("<div class='note'>KAVACH starts empty. Upload a bank transaction file (CSV or Excel, any column layout) "
                "and the monitoring rules will raise alerts for the agents to investigate.</div>", unsafe_allow_html=True)
    st.write("")
    e1, e2 = st.columns(2)
    e1.info("**Upload your data:** open **Data & rules** in the sidebar.")
    if e2.button("Or load the demo data (simulated bank, 56 accounts)"):
        ss["dataset"] = "demo"
        audit.log("Operator", "dataset_switched", "-", {"dataset": "demo"})
        st.rerun()
    st.stop()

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
    n_auto = int(routes.isin(AUTO_ROUTES).sum())
    saved_min = n_auto * A["manual_min"] + (len(agentic) - n_auto) * (A["manual_min"] - A["assisted_min"])
    c1, c2, c3, c4, c5 = st.columns(5)
    kpi(c1, "Alerts raised", len(alerts), "by rule-based TMS")
    kpi(c2, "AI-investigated", len(agentic), f"of {len(alerts)} alerts")
    kpi(c3, "Handled by agent", n_auto, f"under policy v{POLICY['version']}")
    kpi(c4, "To humans", int((~routes.isin(AUTO_ROUTES)).sum()) if agentic else "-",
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
    if b2.button("Clear AI results only", width="stretch",
                 help="Removes the agents' answers but keeps the data and alerts. To wipe everything, use Start fresh in the sidebar."):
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
    if not alerts:
        st.info("No alerts on the current data and rules. Upload data or add rules on the Data & rules page.")
        st.stop()
    labels = [f"{a.alert_id} | {a.customer_name} | {', '.join(h.rule_id for h in a.hits)}" for a in alerts]
    idx = st.selectbox("Alert", range(len(alerts)), format_func=lambda i: labels[i],
                       index=min(ss.get("sel_idx", 0), max(len(alerts) - 1, 0)))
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
            st.caption(f"Routed under autonomy policy v{route.get('policy_version', '?')}.")
            if route.get("data_gaps"):
                st.markdown("**Data gaps on this case**")
                st.dataframe(pd.DataFrame(route["data_gaps"])[["label", "group", "missing_pct", "tolerance", "level"]]
                             .rename(columns={"label": "Field", "group": "Type", "missing_pct": "% missing",
                                              "tolerance": "% allowed", "level": "Policy"}), hide_index=True, width="stretch")
            if route.get("actions"):
                st.markdown("**Actions proposed by the agent, and who may carry them out**")
                appr = res.setdefault("approvals", {})
                for i, a in enumerate(route["actions"]):
                    done = appr.get(a["action"])
                    stt = done["decision"] if done else a["status"]
                    colr = {"Done by agent": GREEN, "Awaiting human approval": AMBER, "Blocked by policy": MUTE,
                            "Approved": GREEN, "Rejected": RED}.get(stt, MUTE)
                    x1, x2, x3, x4 = st.columns([3.2, 1.6, 0.8, 0.8])
                    x1.markdown(f"<b>{a['label']}</b> {pill(stt, colr)}<br><span class='note'>{um(res, a['reason'])}"
                                f" · policy: {a['permission']}</span>", unsafe_allow_html=True)
                    if a["status"] == "Awaiting human approval" and not done:
                        who = x2.text_input("Approver", value=ss.get("reviewer", ""), key=f"ap_{alert.alert_id}_{i}",
                                            label_visibility="collapsed", placeholder="Your name")
                        for btn, lab in ((x3, "Approve"), (x4, "Reject")):
                            if btn.button(lab, key=f"{lab}_{alert.alert_id}_{i}"):
                                if not who:
                                    st.error("Enter your name first.")
                                else:
                                    ss["reviewer"] = who
                                    appr[a["action"]] = {"decision": "Approved" if lab == "Approve" else "Rejected",
                                                         "by": who, "ts": datetime.now().isoformat(timespec="seconds")}
                                    store.save(res)
                                    audit.log(f"Human: {who}", f"action_{lab.lower()}d", alert.alert_id,
                                              {"action": a["action"], "agent_reason": a["reason"]})
                                    st.rerun()
                    elif done:
                        x2.caption(f"by {done['by']} · {done['ts'][:16].replace('T', ' ')}")
                st.caption("Actions marked 'Done by agent' are recorded in case management (simulated in this prototype). "
                           "Nothing that affects the customer is ever done without a human.")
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
                            from agents import working_days_after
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
                sem = f", semantic {r['semantic']}" if r.get("semantic") is not None else ""
                with st.expander(f"{r['id']} · {r['title']}  (retrieved for {r.get('retrieved_for')}, BM25 {r.get('score')}{sem})"):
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


# ------------------------------------------------------------------ PAGE: data & rules
elif page == "Data & rules":
    st.markdown("## Data & rules")
    tab_data, tab_rules = st.tabs(["Transaction data", "Monitoring rules"])

    # ======================= DATA
    with tab_data:
        meta = json.loads(UP_META.read_text(encoding="utf-8")) if UP_META.exists() else None
        opts = {"none": "No data", "demo": "Demo data (simulated bank)"}
        if meta:
            opts["uploaded"] = "My uploaded data"
        keys = list(opts)
        choice = st.radio("Data the agents work on", keys, index=keys.index(DS) if DS in keys else 0,
                          format_func=opts.get, horizontal=True)
        new_ds = choice
        if new_ds != DS:
            ss["dataset"] = new_ds
            audit.log("Operator", "dataset_switched", "-", {"dataset": new_ds})
            st.rerun()
        k1, k2, k3, k4 = st.columns(4)
        if DS == "none":
            st.info("No data loaded. Upload a file below.")
        else:
            kpi(k1, "Accounts", f"{customers.cust_id.nunique():,}")
            kpi(k2, "Transactions", f"{len(txns):,}")
            kpi(k3, "Period", f"{txns.ts.min():%d %b %y} - {txns.ts.max():%d %b %y}")
            kpi(k4, "Alerts raised", len(alerts), "with current rules")
        if DS == "uploaded" and meta:
            with st.expander("How your file was interpreted"):
                for n in meta.get("notes", []):
                    st.markdown(f"- {n}")
                st.json(meta.get("mapping", {}))

        st.divider()
        st.markdown("#### Upload your own data")
        st.markdown("<div class='note'>Any bank export works: CSV or Excel, any column names, title rows on top, "
                    "separate debit/credit columns or one amount with Dr/Cr, Indian date formats, Rs/₹ and commas. "
                    "The app guesses which column is which; the AI can double-check (it sees only column names and "
                    "data types, never customer values); you confirm before loading. The customer/KYC file is optional.</div>",
                    unsafe_allow_html=True)
        u1, u2 = st.columns(2)
        f_tx = u1.file_uploader("Transactions file (required)", type=["csv", "xlsx", "txt"],
                                key=f"up_tx_{ss.get('upl_gen', 0)}")
        f_cu = u2.file_uploader("Customer / KYC file (optional)", type=["csv", "xlsx", "txt"],
                                key=f"up_cu_{ss.get('upl_gen', 0)}")

        def _prep(f, kind):
            key = f"raw_{kind}"
            sig = (f.name, f.size) if f else None
            if f is None:
                ss.pop(key, None); ss.pop(f"map_{kind}", None); ss.pop(f"sig_{kind}", None)
                return None
            if ss.get(f"sig_{kind}") != sig:
                try:
                    raw = mapper.read_table(f.name, f.getvalue())
                except Exception as e:
                    st.error(f"Could not read {f.name}: {e}")
                    return None
                ss[key], ss[f"sig_{kind}"] = raw, sig
                ss[f"map_{kind}"] = mapper.guess_mapping(raw, kind)
                ss.pop(f"ainote_{kind}", None)
            return ss[key]

        raw_tx = _prep(f_tx, "tx")
        raw_cu = _prep(f_cu, "cust")
        for kind, raw, fields in (("tx", raw_tx, mapper.TX_FIELDS), ("cust", raw_cu, mapper.CUST_FIELDS)):
            if raw is None:
                continue
            title = "Transactions" if kind == "tx" else "Customer / KYC"
            st.markdown(f"##### {title}: {len(raw):,} rows, {len(raw.columns)} columns")
            st.dataframe(raw.head(8), hide_index=True, width="stretch")
            a1, a2 = st.columns([1.3, 3])
            if a1.button("Ask AI to check the mapping", key=f"ai_{kind}", disabled=not ss.get("api_key")):
                try:
                    with st.spinner("AI is reading the column structure..."):
                        aim, note = mapper.ai_mapping(raw, GeminiClient(ss["api_key"], ss.get("model", MODELS[0]),
                                                                         min_interval=0), kind)
                    cur = ss[f"map_{kind}"]
                    changed = [f for f in fields if aim.get(f) and aim.get(f) != cur.get(f)]
                    for f in fields:
                        if aim.get(f) or not cur.get(f):
                            cur[f] = aim.get(f) or cur.get(f)
                    ss[f"ainote_{kind}"] = (note or "Mapping checked.") + (
                        f" Changed: {', '.join(changed)}." if changed else " No changes to the automatic guess.")
                    audit.log("Mapping Agent", "ai_mapping", "-", {"file": kind, "changed": changed})
                except Exception as e:
                    ss[f"ainote_{kind}"] = f"AI check failed: {str(e)[:200]}"
                st.rerun()
            if not ss.get("api_key"):
                a2.caption("Add the Gemini key in the sidebar to let the AI check the mapping.")
            if ss.get(f"ainote_{kind}"):
                a2.info(ss[f"ainote_{kind}"])
            st.markdown("<div class='note'>Confirm which column holds what (choose — if the file doesn't have it):</div>",
                        unsafe_allow_html=True)
            cols = ["—"] + list(raw.columns)
            grid = st.columns(3)
            for i, (f, label) in enumerate(fields.items()):
                cur = ss[f"map_{kind}"].get(f)
                sel = grid[i % 3].selectbox(label, cols, index=cols.index(cur) if cur in cols else 0, key=f"sel_{kind}_{f}")
                ss[f"map_{kind}"][f] = None if sel == "—" else sel

        if raw_tx is not None:
            if ss.get("need_force"):
                ss["force_load"] = st.checkbox("A human has reviewed the unreadable rows: load anyway", key="force_cb")
            if st.button("Interpret and load this data", type="primary"):
                try:
                    tx_n, notes = mapper.normalise_transactions(raw_tx, ss["map_tx"])
                    bad_pct = 100 * (len(raw_tx) - len(tx_n)) / max(len(raw_tx), 1)
                    limit = POLICY["file"]["max_unreadable_rows_pct"]
                    if bad_pct > limit and not ss.get("force_load"):
                        ss["need_force"] = True
                        raise ValueError(f"{bad_pct:.0f}% of rows could not be read (policy allows {limit}%). "
                                         f"Check the column mapping, or tick the box below to load anyway (logged).")
                    cu_n, notes2 = mapper.build_customers(tx_n, raw_cu, ss.get("map_cust"))
                    tx_n.drop(columns=["src_ref"]).to_pickle(UP_TX)
                    cu_n.to_pickle(UP_CU)
                    UP_META.write_text(json.dumps({"file": f_tx.name, "kyc_file": f_cu.name if f_cu else None,
                                                   "mapping": {"transactions": ss["map_tx"], "customers": ss.get("map_cust")},
                                                   "notes": notes + notes2, "loaded": datetime.now().isoformat(timespec="seconds")},
                                                  ensure_ascii=False, indent=1), encoding="utf-8")
                    ss["dataset"] = "uploaded"
                    ss.pop("need_force", None); ss.pop("force_load", None)
                    audit.log("Operator", "data_uploaded", "-", {"file": f_tx.name, "rows": len(tx_n),
                                                                  "unreadable_pct": round(bad_pct, 1),
                                                                  "accounts": int(tx_n.cust_id.nunique())})
                    st.success(f"Loaded {len(tx_n):,} transactions for {tx_n.cust_id.nunique():,} accounts.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Could not interpret the file: {e}")
        if meta:
            if st.button("Delete uploaded data"):
                for pth in (UP_TX, UP_CU, UP_META):
                    pth.unlink(missing_ok=True)
                for k in [k for k in ss.keys() if k.startswith(("raw_", "map_", "sig_", "ainote_", "sel_"))]:
                    del ss[k]
                ss["upl_gen"] = ss.get("upl_gen", 0) + 1
                ss["dataset"] = "none"
                audit.log("Operator", "data_deleted", "-", {})
                st.rerun()
            st.caption("Streamlit Cloud may clear uploaded data when the app restarts; just upload the file again.")

    # ======================= RULES
    with tab_rules:
        st.markdown("#### Built-in rules")
        disabled = set(settings["disabled"])
        on = st.multiselect("Switched on", list(RULES), default=[r for r in RULES if r not in disabled],
                            format_func=lambda r: f"{r} · {RULES[r]}")
        new_disabled = sorted((set(RULES) - set(on)) | {r for r in disabled if r.startswith("C")})
        if new_disabled != sorted(disabled):
            SETTINGS.write_text(json.dumps({"disabled": new_disabled}), encoding="utf-8")
            audit.log("Operator", "rules_changed", "-", {"disabled": new_disabled})
            st.rerun()

        st.markdown("#### Your rules")
        if not custom:
            st.caption("None yet. Add one below.")
        for r in custom:
            c1, c2, c3 = st.columns([5, 1, 1])
            hits = sum(1 for a in alerts for h in a.hits if h.rule_id == r["id"])
            c1.markdown(f"<div class='card'><b>{r['id']} · {r['name']}</b> "
                        f"{pill('hard stop', RED) if r['hard_stop'] else ''} "
                        f"<span class='note'>severity {r['severity']} · flags {hits} account(s) now</span><br>"
                        f"<span class='note'>{crules.describe(r)}</span></div>", unsafe_allow_html=True)
            active = c2.toggle("On", value=r["id"] not in disabled, key=f"on_{r['id']}")
            if active == (r["id"] in disabled):
                d = set(disabled) ^ {r["id"]}
                SETTINGS.write_text(json.dumps({"disabled": sorted(d)}), encoding="utf-8")
                st.rerun()
            if c3.button("Delete", key=f"del_{r['id']}"):
                rule_store.remove(r["id"])
                audit.log("Operator", "rule_deleted", "-", {"rule": r["id"]})
                st.rerun()

        st.markdown("#### Add a rule in plain English")
        eg = "Alert if an account receives UPI money from 15 or more different people within 7 days"
        txt = st.text_area("Describe the pattern", placeholder=eg, height=80)
        b1, b2 = st.columns([1.2, 3])
        if b1.button("Convert with AI", disabled=not (txt and ss.get("api_key"))):
            try:
                with st.spinner("Turning your sentence into a rule..."):
                    ss["draft_rule"] = crules.from_english(txt, GeminiClient(ss["api_key"], ss.get("model", MODELS[0]),
                                                                              min_interval=0))
                    ss["draft_rule"]["source_text"] = txt
            except Exception as e:
                st.error(f"Conversion failed: {str(e)[:200]}")
        if not ss.get("api_key"):
            b2.caption("Needs the Gemini key in the sidebar. Without it, use the form below.")

        with st.expander("Or build a rule with a form"):
            f1, f2, f3 = st.columns(3)
            nm = f1.text_input("Rule name", "High-value cash withdrawals")
            dr = f2.selectbox("Money", ["ANY", "CR", "DR"], format_func={"ANY": "In or out", "CR": "Coming in (credits)",
                                                                       "DR": "Going out (debits)"}.get)
            chs = f3.multiselect("Channels (empty = all)", crules.CHANNELS, default=["CASH"])
            g1, g2, g3 = st.columns(3)
            mn = g1.number_input("Min amount per transaction (Rs, 0 = none)", 0, 10**10, 200000, 10000)
            mx = g2.number_input("Max amount per transaction (Rs, 0 = none)", 0, 10**10, 0, 10000)
            cpt = g3.selectbox("Counterparty type", ["ANY", "individual", "company", "foreign_entity"])
            h1, h2, h3, h4 = st.columns(4)
            meas = h1.selectbox("Measure", list(crules.MEASURES), format_func=crules.MEASURES.get, index=1)
            win = h2.number_input("Window (days)", 1, 365, 30)
            thr = h3.number_input("Alert when measure ≥", 0.0, 1e12, 1000000.0)
            sev = h4.slider("Severity", 1, 5, 3)
            kw = st.text_input("Narration contains (optional)", "")
            hs = st.checkbox("Hard stop (never auto-close)")
            if st.button("Preview this rule"):
                ss["draft_rule"] = crules.validate({"name": nm, "filter": {"direction": dr, "channels": chs,
                    "min_amount": mn or None, "max_amount": mx or None, "counterparty_type": cpt, "narration_contains": kw},
                    "measure": meas, "window_days": win, "threshold": thr, "severity": sev, "hard_stop": hs,
                    "regulation_hint": nm})

        dr_ = ss.get("draft_rule")
        if dr_:
            st.markdown("#### Preview")
            if dr_.get("cannot_express"):
                st.warning(f"Part of your request can't be expressed as a rule: {dr_['cannot_express']}")
            st.markdown(f"<div class='card'><b>{dr_['name']}</b><br>{crules.describe(dr_)}<br>"
                        f"<span class='note'>severity {dr_['severity']}{' · hard stop' if dr_['hard_stop'] else ''}</span></div>",
                        unsafe_allow_html=True)
            test = dict(dr_, id="PREVIEW")
            flagged = []
            for cid, t in txns.groupby("cust_id"):
                h = crules.evaluate(test, t)
                if h:
                    flagged.append({"Account": cid, "Customer": customers.set_index("cust_id").loc[cid, "name"]
                                    if cid in set(customers.cust_id) else cid, "Detail": h.detail.split(". Custom")[0]})
            st.markdown(f"On the current data this rule would flag **{len(flagged)}** of "
                        f"{txns.cust_id.nunique():,} accounts.")
            if flagged:
                st.dataframe(pd.DataFrame(flagged), hide_index=True, width="stretch")
            with st.expander("Rule as stored (JSON)"):
                st.json(dr_)
            s1, s2 = st.columns([1, 4])
            if s1.button("Save rule", type="primary"):
                saved = rule_store.add(dr_)
                audit.log("Operator", "rule_added", "-", {"rule": saved["id"], "name": saved["name"],
                                                          "logic": crules.describe(saved)})
                ss.pop("draft_rule", None)
                st.rerun()
            if s2.button("Discard"):
                ss.pop("draft_rule", None)
                st.rerun()
        st.caption("Saved rules run on every refresh of the alert queue, alongside the built-in rules. Rules are a safe "
                   "filter-measure-threshold format: the AI writes the rule, but never runs code on your data.")


# ------------------------------------------------------------------ PAGE: autonomy policy
elif page == "Autonomy policy":
    st.markdown("## Autonomy policy")
    st.markdown(f"<div class='note'>You decide what the agents may do on their own and when a human must step in. "
                f"The agents never see or change this policy; the Policy Engine applies it after they finish. Current "
                f"version <b>v{POLICY['version']}</b>{', last changed ' + POLICY['updated'][:16].replace('T', ' ') if POLICY.get('updated') else ' (default)'}. "
                f"Every change is versioned and written to the audit log.</div>", unsafe_allow_html=True)
    P = copy.deepcopy(POLICY)
    with st.form("policy_form"):
        st.markdown("#### 1. Actions: who may carry them out")
        for k, spec in pol.ACTIONS.items():
            c1, c2 = st.columns([2.2, 1.3])
            c1.markdown(f"**{spec['label']}**<br><span class='note'>{spec.get('locked') or spec.get('note', '')}</span>",
                        unsafe_allow_html=True)
            P["actions"][k] = c2.selectbox(spec["label"], spec["allowed"], index=spec["allowed"].index(P["actions"][k]),
                                           disabled=len(spec["allowed"]) == 1, key=f"pa_{k}", label_visibility="collapsed")

        st.markdown("#### 2. Auto-decision limits: the agent acts alone only inside these")
        A = P["auto"]
        a1, a2, a3 = st.columns(3)
        A["max_score"] = a1.slider("Highest risk score the agent may act on alone", 0, 100, int(A["max_score"]))
        A["min_confidence"] = a2.slider("Lowest agent confidence allowed", 0.50, 1.00, float(A["min_confidence"]), 0.05)
        A["qa_sample_pct"] = a3.slider("% of agent decisions re-checked by a human", 0, 100, int(A["qa_sample_pct"]))
        b1, b2 = st.columns(2)
        A["max_single_txn"] = b1.number_input("Largest single transaction in the case (Rs)", 0, 10**11,
                                              int(A["max_single_txn"]), 100000)
        A["max_alert_total"] = b2.number_input("Largest total value in the case (Rs)", 0, 10**12, int(A["max_alert_total"]), 100000)
        A["require_qa_pass"] = st.checkbox("QA agent must pass the memo", A["require_qa_pass"])
        A["require_all_guardrails"] = st.checkbox("All 7 code guardrails must pass", A["require_all_guardrails"])

        st.markdown("#### 3. Always send to a human when...")
        H = P["human_triggers"]
        rule_opts = list(RULES) + [r["id"] for r in custom]
        names = {**RULES, **{r["id"]: r["name"] for r in custom}}
        H["hard_stop_rules"] = st.multiselect("...any of these rules fired (hard stops)", rule_opts,
                                              default=[r for r in H["hard_stop_rules"] if r in rule_opts],
                                              format_func=lambda r: f"{r} · {names.get(r, r)}")
        h1, h2, h3 = st.columns(3)
        H["pep"] = h1.checkbox("...the customer is a PEP", H["pep"])
        H["high_risk"] = h2.checkbox("...the customer is High risk", H["high_risk"])
        H["kyc_overdue"] = h3.checkbox("...periodic KYC update is overdue", H["kyc_overdue"])
        g1, g2 = st.columns(2)
        H["new_account_days"] = g1.number_input("...the account is younger than (days, 0 = off)", 0, 3650,
                                                int(H["new_account_days"]))
        H["min_customer_age"] = g2.number_input("...the customer is younger than (years, 0 = off)", 0, 100,
                                                int(H["min_customer_age"]))

        st.markdown("#### 4. Missing data: which fields are critical")
        st.markdown("<div class='note'>For each field, choose what happens when it is missing. For transaction fields, "
                    "set how much can be missing (% of the account's transactions) before the rule applies. Customer "
                    "fields are either present or missing.</div>", unsafe_allow_html=True)
        levels = [pol.HUMAN_IF_MISSING, pol.NOTE_GAP, pol.NOT_NEEDED]
        hdr = st.columns([2, 1.6, 1.4])
        hdr[0].caption("Field"); hdr[1].caption("If missing"); hdr[2].caption("% missing allowed")
        for f, (grp, label) in pol.DATA_FIELDS.items():
            r = P["data"][f]
            d1, d2, d3 = st.columns([2, 1.6, 1.4])
            d1.markdown(f"{label} <span class='note'>({grp.lower()})</span>", unsafe_allow_html=True)
            r["level"] = d2.selectbox(label, levels, index=levels.index(r["level"]), key=f"dl_{f}",
                                      label_visibility="collapsed")
            if grp == "Transactions":
                r["tolerance"] = d3.slider(label, 0, 100, int(r["tolerance"]), 5, key=f"dt_{f}",
                                           label_visibility="collapsed")
            else:
                d3.caption("present / missing")
                r["tolerance"] = 0

        st.markdown("#### 5. Uploaded files")
        P["file"]["max_unreadable_rows_pct"] = st.slider(
            "Stop and ask a human before loading if more than this % of rows can't be read", 0, 50,
            int(P["file"]["max_unreadable_rows_pct"]))
        saved = st.form_submit_button("Save policy", type="primary")
    if saved:
        changes = pol.diff(POLICY, P)
        if not changes:
            st.info("No changes.")
        else:
            new = policy_store.save(P)
            audit.log("Policy owner", "policy_changed", "-", {"from_version": POLICY["version"], "to_version": new["version"],
                                                              "changes": changes})
            st.success(f"Saved as v{new['version']}: " + "; ".join(changes[:6]) + (" ..." if len(changes) > 6 else ""))
            st.rerun()

    st.divider()
    r1, r2 = st.columns(2)
    if r1.button("Re-apply this policy to existing results", help="Re-routes already investigated alerts under the current "
                 "policy without calling the AI again."):
        n = 0
        for aid, res in store.all().items():
            if res.get("mode") == "agentic" and res.get("triage"):
                res["route"] = pol.apply_policy(res["triage"], res.get("qa"), res.get("checks", []), res["case"], aid, POLICY)
                res["approvals"] = {}
                store.save(res)
                n += 1
        audit.log("Policy owner", "policy_reapplied", "-", {"version": POLICY["version"], "cases": n})
        st.success(f"{n} case(s) re-routed under policy v{POLICY['version']}.")
    if r2.button("Reset to default policy"):
        policy_store.reset()
        audit.log("Policy owner", "policy_reset", "-", {})
        st.rerun()

    st.markdown("#### Pending human approvals")
    rows = []
    for aid, res in store.all().items():
        for a in (res.get("route") or {}).get("actions", []):
            if a["status"] == "Awaiting human approval" and a["action"] not in res.get("approvals", {}):
                rows.append({"Alert": aid, "Customer": alert_by_id[aid].customer_name if aid in alert_by_id else "",
                             "Action": a["label"], "Agent's reason": um(res, a["reason"])[:120]})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Approve or reject each one on Investigate a case → Decision tab.")
    else:
        st.caption("Nothing waiting.")
    hist = [e for e in audit.entries() if e["action"] in ("policy_changed", "policy_reset")]
    if hist:
        st.markdown("#### Policy change history")
        st.dataframe(pd.DataFrame([{"When": e["ts"], "Version": e["payload"].get("to_version", "reset"),
                                    "Changes": "; ".join(e["payload"].get("changes", []))} for e in hist[::-1]]),
                     hide_index=True, width="stretch")


# ------------------------------------------------------------------ PAGE: governance
elif page == "Governance & audit":
    st.markdown("## Governance & audit")
    st.markdown(f"#### Autonomy matrix (live, policy v{POLICY['version']})")
    st.dataframe(pd.DataFrame([{"Action": spec["label"], "Who may do it": POLICY["actions"][k],
                                "Locked": spec.get("locked", "")} for k, spec in pol.ACTIONS.items()]),
                 hide_index=True, width="stretch")
    st.caption("Edit this on the Autonomy policy page.")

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
    st.markdown("## Regulatory library (RAG)")
    if ix.mode == "hybrid":
        st.success(f"Search mode: **Hybrid**. Keyword search (BM25) and meaning-based search ({ix.embed_model} embeddings) "
                   "run together and are merged with Reciprocal Rank Fusion, as in production bank RAG systems.")
    else:
        st.info("Search mode: **Keyword only (BM25)**. Add the Gemini API key in the sidebar and keep "
                "'Embedding search' on to switch to hybrid search.")
    if ss.get("_emb_err"):
        st.warning(f"Embedding search could not start, so keyword search is being used. Detail: {ss['_emb_err']}")

    st.markdown("#### Add documents")
    st.markdown("<div class='note'>Upload circulars, master directions, FIU-IND red-flag indicators or your own AML policy. "
                "Files are split into ~180-word passages, indexed, and immediately available to the agents, who can "
                "cite them by id (e.g. UP-RBI-CIRCULAR-03). PDF (text, not scanned), Word, TXT, Markdown, or a JSON file "
                "in the library format.</div>", unsafe_allow_html=True)
    up = st.file_uploader("Choose files", type=["pdf", "docx", "txt", "md", "json"], accept_multiple_files=True,
                          label_visibility="collapsed")
    if up and st.button("Add to library", type="primary"):
        existing = set(ix.by_id)
        for f in up:
            try:
                new_docs = file_to_docs(f.name, f.getvalue(), existing)
                if not new_docs:
                    st.warning(f"{f.name}: nothing new to add.")
                    continue
                user_lib.add(new_docs)
                existing |= {d["id"] for d in new_docs}
                audit.log("Operator", "library_upload", "-", {"file": f.name, "passages": len(new_docs)})
                st.success(f"{f.name}: added {len(new_docs)} passages.")
            except Exception as e:
                st.error(f"{f.name}: {e}")
        st.rerun()

    mine = user_lib.load()
    if mine:
        st.markdown("#### Uploaded documents")
        files = pd.DataFrame(mine).groupby("uploaded_file").agg(passages=("id", "count"),
                                                                first_id=("id", "first")).reset_index()
        for _, row in files.iterrows():
            c1, c2, c3 = st.columns([4, 1.2, 1])
            c1.markdown(f"**{row.uploaded_file}**  <span class='note'>{row.passages} passages, from {row.first_id}</span>",
                        unsafe_allow_html=True)
            if c3.button("Remove", key=f"rm_{row.uploaded_file}"):
                user_lib.remove_file(row.uploaded_file)
                audit.log("Operator", "library_remove", "-", {"file": row.uploaded_file})
                st.rerun()
        st.download_button("Download uploaded library (JSON backup)", json.dumps(mine, ensure_ascii=False, indent=1),
                           file_name="kavach_uploaded_library.json")
        st.caption("Streamlit Cloud can reset stored files when the app restarts. Keep this JSON backup and re-upload it "
                   "(as a .json file) if your uploads disappear.")

    st.markdown("#### Test the search")
    q = st.text_input("Type what an analyst would search",
                      "student account receiving many UPI transfers moved out same day")
    if q:
        res = ix.search(q, k=5)
        for r in res:
            sem = f"semantic {r['semantic']}; " if r.get("semantic") is not None else ""
            st.markdown(f"<div class='card'><b>{r['id']}</b> · {r['title']} <span class='note'>({sem}BM25 {r['score']}; "
                        f"matched words: {', '.join(r['matched_terms']) or 'none - found by meaning'})</span><br>"
                        f"<span class='note'>{r['text'][:600]}</span></div>", unsafe_allow_html=True)
    st.divider()
    st.markdown(f"#### Full library: {len(ix.docs)} passages "
                f"({len(BASE_DOCS)} built-in, {len(mine)} uploaded)")
    lib = pd.DataFrame(ix.docs)[["id", "type", "title", "source", "text"]]
    st.dataframe(lib, hide_index=True, width="stretch", height=420)


# ------------------------------------------------------------------ PAGE: architecture
elif page == "Architecture":
    st.markdown("## Solution architecture")
    st.image(str(ROOT / "architecture.png"), width="stretch")
    st.markdown("""
| # | Agent | Type | What it does | Why it is not the LLM's job |
|---|---|---|---|---|
| 1 | Detection | Rules | Fires TMS scenarios R01-R09 over 92 days of transactions | Deterministic, explainable to the regulator |
| 2 | Context | Code | Builds the case file: profile, peer comparison, turnover, 24h pass-through share, KYC staleness | Numbers must be computed, never generated |
| 3 | Privacy Guard | Code | Tokenises name, account, PAN, individual counterparties; drops DOB | Data-protection control before any external call |
| 4 | Regulatory RAG | Hybrid retrieval | Keyword (BM25) + Gemini embedding search, fused with RRF, over built-in clauses and any uploaded documents | Grounds the AI in citable text |
| 5 | Triage Analyst | LLM | Weighs red flags against mitigants; score, disposition, reporting obligations | Judgement across messy evidence |
| 6 | Memo Drafting | LLM | Writes the audit-ready disposition memo, STR grounds when escalating | Drafting at analyst quality |
| 7 | QA / Critic | LLM + code | Checks every claim against the case file; 7 hard guardrails; one revision loop | Separation of maker and checker |
| 8 | Policy Engine | Code | Applies the autonomy matrix and routes the case | Decision rights stay with the bank, not the model |
""")
    st.markdown("**Stack:** Python · Streamlit UI · Gemini API (REST, JSON mode, model fallback) · hybrid RAG (BM25 + Gemini "
                "embeddings, RRF) with document upload · SHA-256 hash-chained audit log. Production path: a managed vector store, Gemini for a "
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
    obs_auto = (sum(1 for r in agentic if r["route"]["route"] in AUTO_ROUTES) / len(agentic)) if agentic else 0.3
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
    if DS == "uploaded":
        st.info("You are working on **your uploaded data**. Switch back to the simulated bank on the Data & rules page "
                "to see the demo dataset and its answer key.")
        st.dataframe(customers, hide_index=True, width="stretch", height=300)
        st.dataframe(txns.head(1000), hide_index=True, width="stretch", height=300)
        st.stop()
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
