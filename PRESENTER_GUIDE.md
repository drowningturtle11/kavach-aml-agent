# KAVACH: Presenter guide

This covers a 12-minute presentation and live demo, followed by 5 minutes of Q&A.

## 1. Timing (12 minutes)

| Min | Slide(s) | Speaker | What to land |
|---|---|---|---|
| 0:00-1:30 | 1-2 Cover, Problem | Speaker A | 90-95% of alerts are noise; the STR clock is legally fixed |
| 1:30-3:00 | 3-4 Redesign, Agent team | Speaker B | Decision rights, not speed. 5 of 8 agents are plain code |
| 3:00-4:00 | 5 Architecture | Speaker B | Model at arm's length; PII masked; audit log under everything |
| 4:00-8:30 | 6 Demo (switch to app) | Speaker C drives, A narrates | See the demo script below |
| 8:30-9:30 | 7-8 Guardrails, Autonomy matrix | Speaker D | The model can't talk its way past code |
| 9:30-10:45 | 9-10 ROI, Governance | Speaker D | The memo carries the business case; FREE-AI alignment |
| 10:45-12:00 | 11-12 Limits, Close | Speaker A | Name the limits before the panel does |

## 2. The night before (don't skip this)

1. Open the app, paste the Gemini key, and click **Test connection**.
2. On the **Alert queue** page, click **Run agents on 10 pending alerts**. It takes 3-6 minutes on the free tier.
3. Open each alert on **Investigate a case** and **read the memo**. Check whether the agent got it right. Note any it got wrong; that is a strength in Q&A ("our QA sample caught it").
4. Record 2-3 human decisions, including **one override with a reason**.
5. Write down the real numbers from your run (how many auto-closed, how many escalated). Use these when presenting. **Don't present numbers you didn't see.**
6. Make a backup screen recording of the demo (Win+G on Windows, or Cmd+Shift+5 on Mac) in case the Wi-Fi fails.

## 3. Demo script (4.5 minutes)

**Step 1: The legacy world (30 s).** Remove the API key from the sidebar, click **Clear all results**, then **Run agents**.
Say: *"Without agents, this is the bank today: 10 alerts, all 10 on a human desk."* Then paste the key back.

> Faster alternative: skip step 1 and just say it while showing the queue.

**Step 2: One escalation, live (90 s).** Go to **Investigate a case** and pick **ALT-26-0002** (student account). Click **Run agent team**.
Narrate the trace as it appears: *"Detection fired the pass-through rule. Context computed that nearly every rupee left within 24 hours. Privacy Guard masked the name. RAG pulled the money-mule paragraph. Now the model reasons..."*
Then open the **Decision** tab: score, routing to the Principal Officer, and the STR due date.

**Step 3: What the AI saw (30 s).** Open the **What the AI saw** tab: the token map on the left, the masked customer on the right.
Say: *"The model never saw this customer's name, account number or PAN."*

**Step 4: A false positive (45 s).** Pick **ALT-26-0008** (flat sale). It was run last night, so the result is already there. Show the mitigating factor (sale deed on file) and that it went to closure or L2 confirmation.
Say: *"Same rules engine, opposite answer, because the evidence is on file."*

**Step 5: Human override (30 s).** On any case, choose **Principal Officer**, then an override, type a reason, and click **Record decision**.

**Step 6: Tamper test (45 s).** Go to **Governance & audit** and show the green *"All N entries intact"*.
Optional live tamper: open `data/runtime/audit_log.jsonl` in Notepad, change one letter, save, and refresh the page. It turns red.
Say: *"You can't quietly edit history."*

## 4. Likely questions and answers

**"Isn't sending bank data to Gemini a privacy breach?"**
In the prototype, names, account numbers, PAN and individual counterparties are tokenised before the call, and guardrail G5 checks the outgoing prompt. In production you'd use a bank-hosted model or an approved provider. The architecture doesn't change, only the endpoint.

**"What if the model hallucinates a regulation?"**
G1 rejects any clause ID that wasn't retrieved from the corpus, and G2 rejects any transaction ID not in the account. A failure removes auto-close eligibility. The model also only sees 9-14 curated clauses, not the open internet.

**"Why should a bank trust auto-closure at all?"**
It may not, on day one, and our roadmap says so: shadow mode first, then back-testing. Even with **zero** auto-closure, cutting review time from 45 to 15 minutes carries the business case. Autonomy is upside.

**"What about false negatives, i.e. missed STRs?"**
This is the biggest open risk. Mitigations: hard-stop rules (PEP, sanctions, mule, dormant) can never be auto-closed; only low-score, high-confidence cases can close; 10% of closures are sampled; and the quarterly back-test against filed STRs sets the thresholds.

**"Isn't this just a template workflow?"**
No. Domain adaptation is the point: Indian thresholds (Rs 10 lakh CTR, Rs 50,000 structuring, NPO receipts), the RBI KYC MD paragraphs, the STR clock in working days, tipping-off and no-restriction rules coded as guardrails, and CTR/NTR treated as separate from suspicion.

**"How is this different from the bank's existing TMS?"**
The TMS is agent 1. We keep it, because regulators understand rules. What we add is the investigation work after the alert, which today is entirely manual.

**"Why BM25 and not embeddings / a vector DB?"**
It's deterministic, explainable (we show which words matched), runs offline, and 26 clauses don't need semantic search. A vector store is on the production path.

**"Who is accountable if the agent is wrong?"**
The bank, through named humans. The agent only recommends. The Principal Officer alone concludes suspicion and files the STR, and every decision is recorded with a name and reason in the hash-chained log.

**"Where did your ROI numbers come from?"**
They are assumptions, shown and editable on the ROI page. We don't claim them as observed. Change any input live if asked.

**"What's 'ontological reversal' here, concretely?"**
The organisation's unit of design moves from the analyst's task list to the system's decision rights: what the agent may decide, what a human must decide, and the evidence trail between them. The org chart now includes the autonomy matrix.

**"Did you fabricate the demo outputs?"**
No. Data is synthetic and labelled as such; every AI output in the app is a real model response, stored with its timestamp and model name. The answer key is visible on the *About the data* page.

## 5. Things to fill in

- Group number and names on slides 1 and 12
- App link (if deployed on Streamlit Cloud) and repository link on slide 12
- Your own real run numbers, said aloud during the demo
