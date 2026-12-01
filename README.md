# KAVACH: Agentic AML Alert Triage

MAAO term project, Track A (working prototype).

KAVACH is a multi-agent system that investigates the alerts raised by a bank's rule-based anti-money-laundering (AML) transaction monitoring system. It does three things:

- It decides which alerts are false positives and which need a human, and cites the relevant PMLA Rules and RBI KYC Master Direction clauses.
- It drafts the audit memo and runs its own QA checks.
- It routes every case under a fixed autonomy matrix. AI never files an STR, never freezes an account and never contacts a customer.

---

## Option 1: Run it on a laptop (about 10 minutes the first time)

1. **Install Python** (one time). Go to https://www.python.org/downloads/ and install Python 3.11 or newer.
   On Windows, tick **"Add Python to PATH"** on the first installer screen.
2. **Unzip** this folder anywhere, for example to the Desktop.
3. **Double-click the starter:**
   - Windows: `START_WINDOWS.bat`
   - Mac: `START_MAC.command`. If macOS blocks it, right-click, choose **Open**, then **Open**.

   The first run installs the libraries (2-3 minutes). Your browser then opens at **http://localhost:8501**.
4. **Get a free Gemini API key.** Go to https://aistudio.google.com, sign in with a Google account, choose **Get API key**, then **Create API key**, and copy it.
5. **Turn on the agents.** Paste the key in the left sidebar under **Gemini API key** and click **Test connection**. You should see "Connected".
6. Go to **Alert queue** and click **Run agents on 10 pending alert(s)**. The free tier is rate-limited, so the full batch takes about 3-6 minutes.

If you see **429 / quota** errors, open **Advanced** in the sidebar, raise "Seconds between AI calls" to 6-8, and click Run again. It only re-runs the alerts that failed.

## Option 2: Put it online with a public link (free, no install, about 15 minutes)

1. Create a free account at https://github.com, create a **New repository** (Public), and choose **uploading an existing file**. Drag in all the files and folders from this zip, keeping the folder structure, then click **Commit**.
2. Go to https://share.streamlit.io, sign in with GitHub, click **Create app**, pick the repository, set the main file to `app.py`, and click **Deploy**.
3. Optional: so you don't have to paste the key each time, go to **App settings**, then **Secrets**, and add:
   ```
   GEMINI_API_KEY = "your-key-here"
   ```
   Don't share the app link widely if you do this, because anyone using it spends your quota.

## Before the presentation

- Run the agents on all 10 alerts **the evening before**. Results are saved in `data/runtime/`, so if the Wi-Fi fails during the demo, the real outputs from your earlier run still show (with timestamp and model).
- Live in class, re-run **one** alert on the *Investigate a case* page so the audience sees the agents working.
- **Clear all results** on the Alert queue page resets everything.

## Folder map

| Path | What it is |
|---|---|
| `app.py` | The web app (7 pages) |
| `kavach/data_gen.py` | Synthetic bank: 56 customers, ~3,200 transactions, 10 planted scenarios |
| `kavach/detection.py` | Detection Agent: 9 transaction-monitoring rules |
| `kavach/retrieval.py` | Regulatory RAG Agent: BM25 search over the regulation corpus |
| `kavach/agents.py` | Context Agent, Privacy Guard, Triage / Memo / QA agents, guardrails, Policy Engine, orchestrator |
| `kavach/llm.py` | Gemini client (JSON mode, retries, model fallback, token counting) |
| `kavach/audit.py` | Hash-chained audit log |
| `data/regulations.json` | 26 paraphrased clauses: PML Rules 2005, RBI KYC MD 2016, simulated bank SOP |
| `tests/` | Offline tests with a stub model (used only for testing; the app never uses it) |

## Honest limitations (say these before the panel does)

- **Data is synthetic.** Real customer data can't be used; the brief allows a simulated business unit.
- **Regulatory text is paraphrased.** Verify against the official RBI / FIU-IND text before any real use.
- **External AI model.** A real bank would host the model inside its perimeter or use an approved provider. PII masking is the stop-gap shown here.
- **Small sample.** 10 alerts is a demonstration, not a validation. Production needs back-testing on thousands of labelled historical alerts.
