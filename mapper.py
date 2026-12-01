"""Interprets uploaded transaction / customer files whatever their column layout.

Three layers:
  1. Heuristics  - header synonyms + content sniffing (dates, amounts, Dr/Cr markers, channel words)
  2. AI mapping  - optional: Gemini sees ONLY column names, data types and category values (no personal
                   data) and proposes a mapping
  3. Human       - the user confirms or corrects every mapping in the UI before data is loaded
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

TX_FIELDS = {
    "date": "Transaction date (or date+time)",
    "time": "Time (optional, if separate)",
    "account": "Account / customer id",
    "amount": "Amount (single column)",
    "debit": "Debit / withdrawal amount (if separate column)",
    "credit": "Credit / deposit amount (if separate column)",
    "direction": "Dr/Cr indicator",
    "channel": "Channel / mode (UPI, NEFT, cash...)",
    "narration": "Description / narration / remarks",
    "counterparty": "Counterparty / beneficiary / payee",
    "txn_id": "Transaction / reference id",
    "branch": "Branch",
    "balance": "Balance after transaction",
}
CUST_FIELDS = {
    "account": "Account / customer id (must match the transaction file)",
    "name": "Customer name",
    "dob": "Date of birth / incorporation",
    "occupation": "Occupation / business",
    "segment": "Customer type (individual, company, trust...)",
    "income": "Declared annual income",
    "turnover": "Expected monthly turnover",
    "risk": "Risk category",
    "pep": "PEP flag",
    "open_date": "Account opening date",
    "kyc_date": "Last KYC update",
    "pan": "PAN",
    "branch": "Home branch",
    "notes": "KYC notes / documents on file",
}

SYN = {
    "date": ["txn date", "transaction date", "tran date", "trans date", "date", "value date", "value dt", "posting date",
             "txn dt", "tran dt", "timestamp", "datetime", "created at", "booking date"],
    "time": ["time", "txn time", "transaction time"],
    "account": ["account no", "account number", "a/c no", "ac no", "acct no", "account id", "customer id", "cust id",
                "cif", "client id", "account", "acct", "a/c"],
    "amount": ["amount", "txn amount", "transaction amount", "amt", "value", "inr", "amount inr", "amount (inr)"],
    "debit": ["debit", "withdrawal", "withdrawal amt", "debit amount", "dr amount", "dr", "paid out", "withdrawals"],
    "credit": ["credit", "deposit", "deposit amt", "credit amount", "cr amount", "cr", "paid in", "deposits"],
    "direction": ["dr/cr", "cr/dr", "type", "txn type", "transaction type", "debit/credit", "drcr", "dc", "d/c",
                  "indicator", "flow"],
    "channel": ["channel", "mode", "payment mode", "txn mode", "instrument", "medium", "payment type", "method"],
    "narration": ["narration", "description", "particulars", "remarks", "details", "transaction details", "memo",
                  "narrative"],
    "counterparty": ["counterparty", "beneficiary", "payee", "payer", "party", "beneficiary name", "remitter",
                     "to/from", "counter party", "merchant"],
    "txn_id": ["txn id", "transaction id", "ref no", "reference", "chq./ref.no.", "chq/ref no", "utr", "ref", "id",
               "reference no", "cheque no"],
    "branch": ["branch", "branch name", "sol", "location"],
    "balance": ["balance", "closing balance", "running balance", "available balance", "bal"],
    "name": ["name", "customer name", "account holder", "holder name", "client name"],
    "dob": ["dob", "date of birth", "birth date", "incorporation date"],
    "occupation": ["occupation", "profession", "business", "nature of business", "employment"],
    "segment": ["segment", "customer type", "constitution", "entity type", "category"],
    "income": ["annual income", "income", "declared income", "gross income"],
    "turnover": ["expected turnover", "monthly turnover", "expected monthly turnover", "turnover"],
    "risk": ["risk", "risk category", "risk rating", "risk grade"],
    "pep": ["pep", "politically exposed", "pep flag"],
    "open_date": ["account open date", "opening date", "open date", "acc open date", "date of opening"],
    "kyc_date": ["kyc date", "last kyc", "last re-kyc", "re-kyc", "re kyc", "kyc updated", "last kyc update", "rekyc date"],
    "pan": ["pan", "pan no", "pan number"],
    "notes": ["notes", "kyc notes", "documents", "remarks"],
}

CHANNEL_WORDS = [("UPI", ["upi", "gpay", "phonepe", "paytm", "bhim"]), ("IMPS", ["imps"]), ("NEFT", ["neft"]),
                 ("RTGS", ["rtgs"]), ("ATM", ["atm", "cash wdl atm", "nfs"]), ("CHEQUE", ["chq", "cheque", "clg", "clearing"]),
                 ("SWIFT_IN", ["swift", "inward remit", "foreign", "fcy"]), ("CASH", ["cash", "by cash", "self"]),
                 ("CARD", ["pos", "card", "ecom"]), ("INTERNAL", ["fd ", "fixed deposit", "own a/c", "transfer to self"])]
CREDIT_WORDS = {"cr", "c", "credit", "deposit", "in", "inward", "received", "+", "receipt"}
DEBIT_WORDS = {"dr", "d", "debit", "withdrawal", "out", "outward", "paid", "-", "payment"}
COMPANY_RE = re.compile(r"\b(?:pvt|ltd|limited|llp|inc|corp|co\.|company|traders|enterprises|industries|bank|fze|"
                        r"foundation|trust|society|agency|services|solutions|impex|exports)\b", re.I)


# ---------------------------------------------------------------- reading
def read_table(name: str, data: bytes) -> pd.DataFrame:
    ext = Path(name).suffix.lower()
    if ext in (".xlsx", ".xls"):
        raw = pd.read_excel(io.BytesIO(data), header=None, dtype=str)
    else:
        text = data.decode("utf-8-sig", errors="ignore")
        sep = max([",", ";", "\t", "|"], key=lambda s: text[:5000].count(s))
        raw = pd.read_csv(io.StringIO(text), header=None, dtype=str, sep=sep, engine="python", on_bad_lines="skip")
    # bank statements often have title rows above the real header: pick the first row that looks like a header
    best, best_score = 0, -1
    for i in range(min(25, len(raw))):
        row = [str(x).strip().lower() for x in raw.iloc[i].tolist() if pd.notna(x)]
        score = sum(any(_norm(c) == _norm(s) or _norm(s) in _norm(c) for vals in SYN.values() for s in vals) for c in row)
        score += 0.01 * len(row)
        if score > best_score:
            best, best_score = i, score
    hdr = [str(x).strip() if pd.notna(x) and str(x).strip() else f"col_{j + 1}" for j, x in enumerate(raw.iloc[best])]
    seen = {}
    for j, h in enumerate(hdr):  # de-duplicate header names
        if h in seen:
            seen[h] += 1; hdr[j] = f"{h}_{seen[h]}"
        else:
            seen[h] = 0
    df = raw.iloc[best + 1:].copy()
    df.columns = hdr
    df = df.dropna(how="all")
    df = df[[c for c in df.columns if df[c].notna().any()]]
    return df.reset_index(drop=True)


def _norm(s):
    return re.sub(r"[^a-z0-9/]+", " ", str(s).lower()).strip()


# ---------------------------------------------------------------- value parsing
def parse_amount(s: pd.Series) -> pd.Series:
    def one(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return np.nan
        t = str(v).strip()
        if not t or t.lower() in ("nan", "-", "--", "none"):
            return np.nan
        neg = t.startswith("(") and t.endswith(")") or t.startswith("-") or t.lower().endswith("dr")
        t = re.sub(r"(?i)(rs\.?|inr|₹|cr\.?$|dr\.?$|[,\s()+])", "", t).lstrip("-")
        try:
            x = float(t)
        except ValueError:
            return np.nan
        return -x if neg else x
    return s.map(one)


def parse_dates(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    a = pd.to_datetime(s, errors="coerce", dayfirst=True, format="mixed")
    b = pd.to_datetime(s, errors="coerce", dayfirst=False, format="mixed")
    # choose the interpretation that parses more values and has fewer future dates
    fa, fb = a.notna().sum(), b.notna().sum()
    if fb > fa or (fb == fa and (b > pd.Timestamp.now()).sum() < (a > pd.Timestamp.now()).sum()):
        a = b
    # Excel serial numbers
    if a.notna().mean() < 0.5:
        num = pd.to_numeric(s, errors="coerce")
        if num.between(20000, 80000).mean() > 0.5:
            a = pd.to_datetime(num, unit="D", origin="1899-12-30", errors="coerce")
    return a


# ---------------------------------------------------------------- profiling
def profile(df: pd.DataFrame) -> list[dict]:
    """Privacy-safe description of each column (no raw personal values)."""
    out = []
    for c in df.columns:
        s = df[c].dropna().astype(str).str.strip()
        s = s[s != ""]
        n = len(s)
        d = {"column": c, "non_empty": int(n)}
        if n == 0:
            out.append(d); continue
        nums = parse_amount(s.head(300))
        dates = parse_dates(s.head(300))
        d["numeric_share"] = round(float(nums.notna().mean()), 2)
        d["date_share"] = round(float(dates.notna().mean()), 2) if d["numeric_share"] < 0.9 else 0.0
        if d["numeric_share"] > 0.8:
            d["negative_share"] = round(float((nums < 0).mean()), 2)
            d["median"] = float(np.nanmedian(nums)) if nums.notna().any() else None
        uniq = s.str.upper().unique()
        d["distinct"] = int(len(uniq))
        if len(uniq) <= 12 and d["numeric_share"] < 0.5:
            d["categories"] = sorted(uniq.tolist())[:12]   # low-cardinality codes only (e.g. CR/DR, UPI/NEFT)
        out.append(d)
    return out


# ---------------------------------------------------------------- heuristic mapping
def guess_mapping(df: pd.DataFrame, kind: str = "tx") -> dict:
    fields = TX_FIELDS if kind == "tx" else CUST_FIELDS
    prof = {p["column"]: p for p in profile(df)}
    used, mapping = set(), {}

    def header_score(field, col):
        c = _norm(col)
        best = 0
        for syn in SYN.get(field, []):
            sn = _norm(syn)
            if c == sn:
                best = max(best, 3)
            elif re.search(rf"(^|\s){re.escape(sn)}($|\s)", c):
                best = max(best, 2)
            elif sn in c and len(sn) > 3:
                best = max(best, 1)
        return best

    order = ["debit", "credit", "balance", "date", "time", "account", "direction", "channel", "narration",
             "counterparty", "txn_id", "branch", "amount"] if kind == "tx" else list(fields)
    for f in order:
        cands = []
        for col in df.columns:
            if col in used:
                continue
            p, hs = prof[col], header_score(f, col)
            if hs == 0:
                continue
            ok = True
            if f in ("amount", "debit", "credit", "balance", "income", "turnover"):
                ok = p.get("numeric_share", 0) > 0.3 or p.get("non_empty", 0) < len(df) * 0.9
            if f in ("date", "dob", "open_date", "kyc_date"):
                ok = p.get("date_share", 0) > 0.5
            if f == "direction":
                cats = {str(x).strip().lower() for x in p.get("categories", [])}
                ok = bool(cats) and cats <= (CREDIT_WORDS | DEBIT_WORDS | {"nan", ""})
            if ok:
                cands.append((hs, col))
        if cands:
            cands.sort(key=lambda x: -x[0])
            mapping[f] = cands[0][1]
            used.add(cands[0][1])
    if kind == "tx":
        # content sniffing for anything still missing
        if "date" not in mapping:
            d = [c for c in df.columns if c not in used and prof[c].get("date_share", 0) > 0.8]
            if d:
                mapping["date"] = d[0]; used.add(d[0])
        if "direction" not in mapping:
            for c in df.columns:
                cats = {str(x).strip().lower() for x in prof[c].get("categories", [])}
                if c not in used and cats and cats <= (CREDIT_WORDS | DEBIT_WORDS) and len(cats) >= 2:
                    mapping["direction"] = c; used.add(c); break
        if "amount" not in mapping and not ("debit" in mapping or "credit" in mapping):
            nums = [c for c in df.columns if c not in used and prof[c].get("numeric_share", 0) > 0.9
                    and prof[c].get("distinct", 0) > 5]
            if nums:
                mapping["amount"] = nums[0]; used.add(nums[0])
        if "narration" not in mapping:
            txt = [c for c in df.columns if c not in used and prof[c].get("numeric_share", 1) < 0.2
                   and prof[c].get("distinct", 0) > 10]
            if txt:
                mapping["narration"] = max(txt, key=lambda c: df[c].astype(str).str.len().mean()); used.add(mapping["narration"])
    return {f: mapping.get(f) for f in fields}


AI_MAP_SYS = """You map columns of an uploaded bank file to a standard schema. You see only column names and a
privacy-safe profile of each column (types, share of numbers/dates, and category codes for low-cardinality columns).
Return JSON only: {"mapping": {"<field>": "<exact column name or null>", ...}, "notes": "<one or two sentences>"}.
Use each column at most once. Use null when no column fits. If the file has separate debit and credit columns, map
them to "debit" and "credit" and leave "amount" null."""


def ai_mapping(df: pd.DataFrame, llm, kind: str = "tx") -> tuple[dict, str]:
    fields = TX_FIELDS if kind == "tx" else CUST_FIELDS
    prompt = json.dumps({"fields": fields, "columns": profile(df)}, ensure_ascii=False, default=str)
    out, _ = llm.generate_json(AI_MAP_SYS, prompt)
    m = out.get("mapping", {}) if isinstance(out, dict) else {}
    cols = set(df.columns)
    clean = {f: (m.get(f) if m.get(f) in cols else None) for f in fields}
    return clean, str(out.get("notes", ""))


# ---------------------------------------------------------------- normalisation
def _channel_from_text(t: str) -> str:
    t = f" {str(t).lower()} "
    for ch, words in CHANNEL_WORDS:
        if any(w in t for w in words):
            return ch
    return "OTHER"


_SKIP = {w for _, ws in CHANNEL_WORDS for w in ws} | {"p2p", "p2a", "dep", "wdl", "trf", "transfer", "by", "to",
                                                  "from", "inb", "mob", "ib", "net", "payment", "self", "salary", "credit", "debit",
                                                  "interest", "charges", "chgs", "gst", "deposit", "withdrawal"}


def _party_from_narration(t: str) -> str:
    """'UPI/P2P/Ramesh Kumar/412233' -> 'Ramesh Kumar'. Returns '' when nothing name-like is found."""
    t = re.sub(r"(?i)\ba/c\b", "Ac", str(t))
    parts = [p.strip() for p in re.split(r"[/|:]", t) if p.strip()]
    for p in reversed(parts):
        words = p.lower().split()
        if re.search(r"[a-z]{3}", p.lower()) and not re.fullmatch(r"[\d\W]+", p) and \
                not all(w in _SKIP for w in words) and len(p) <= 60:
            return p
    return ""


def normalise_transactions(df: pd.DataFrame, m: dict) -> tuple[pd.DataFrame, list[str]]:
    notes = []
    if not m.get("date"):
        raise ValueError("A date column is required.")
    if not (m.get("amount") or m.get("debit") or m.get("credit")):
        raise ValueError("Map either an Amount column, or Debit and/or Credit columns.")
    out = pd.DataFrame(index=df.index)
    date_src = df[m["date"]].astype(str)
    if m.get("time"):
        date_src = date_src + " " + df[m["time"]].astype(str)
    out["ts"] = parse_dates(date_src)

    if m.get("debit") or m.get("credit"):
        dr = parse_amount(df[m["debit"]]).abs() if m.get("debit") else pd.Series(np.nan, index=df.index)
        cr = parse_amount(df[m["credit"]]).abs() if m.get("credit") else pd.Series(np.nan, index=df.index)
        out["direction"] = np.where(cr.fillna(0) > 0, "CR", np.where(dr.fillna(0) > 0, "DR", None))
        out["amount"] = np.where(cr.fillna(0) > 0, cr, dr)
        notes.append("Direction taken from separate debit / credit columns.")
    else:
        amt = parse_amount(df[m["amount"]])
        if m.get("direction"):
            d = df[m["direction"]].astype(str).str.strip().str.lower()
            out["direction"] = np.where(d.isin(CREDIT_WORDS) | d.str.startswith("c"), "CR",
                                        np.where(d.isin(DEBIT_WORDS) | d.str.startswith("d"), "DR", None))
            notes.append("Direction taken from the Dr/Cr column.")
        elif (amt < 0).mean() > 0.02:
            out["direction"] = np.where(amt < 0, "DR", "CR")
            notes.append("Direction inferred from the sign of the amount (negative = debit).")
        else:
            nar = df[m["narration"]].astype(str).str.lower() if m.get("narration") else pd.Series("", index=df.index)
            out["direction"] = np.where(nar.str.contains(r"\b(cr|credit|deposit|received|by )", regex=True), "CR", "DR")
            notes.append("No Dr/Cr information found: direction guessed from narration words. Check the result.")
        out["amount"] = amt.abs()

    out["cust_id"] = df[m["account"]].astype(str).str.strip() if m.get("account") else "ACC-001"
    if not m.get("account"):
        notes.append("No account column: treated as a single account's statement (ACC-001).")
    nar = df[m["narration"]].astype(str).fillna("") if m.get("narration") else pd.Series("", index=df.index)
    out["narration"] = nar.str.slice(0, 120)
    if m.get("channel"):
        out["channel"] = df[m["channel"]].astype(str).map(_channel_from_text)
        unknown = out["channel"] == "OTHER"
        out.loc[unknown, "channel"] = nar[unknown].map(_channel_from_text)
    else:
        out["channel"] = nar.map(_channel_from_text)
        notes.append("Channel inferred from narration keywords (UPI, NEFT, ATM, cash, cheque...).")
    if m.get("counterparty"):
        cp = df[m["counterparty"]].astype(str).replace({"nan": ""}).fillna("")
    else:
        cp = nar.map(_party_from_narration)
        if (cp != "").mean() > 0.2:
            notes.append("Counterparty names extracted from narration (e.g. 'UPI/P2P/Name').")
    out["counterparty"] = cp.str.slice(0, 60).where(~out.channel.isin(["CASH", "ATM"]) | bool(m.get("counterparty")), "")
    out["counterparty_type"] = np.where(out.counterparty == "", np.where(out.channel.isin(["CASH", "ATM"]), "self", ""),
                                        np.where(out.counterparty.str.contains(COMPANY_RE), "company", "individual"))
    out["branch"] = df[m["branch"]].astype(str).replace({"nan": ""}) if m.get("branch") else ""
    out["src_ref"] = df[m["txn_id"]].astype(str) if m.get("txn_id") else ""
    bal = parse_amount(df[m["balance"]]) if m.get("balance") else None

    before = len(out)
    keep = out.ts.notna() & pd.to_numeric(out.amount, errors="coerce").notna() & out.direction.notna() & (out.amount > 0)
    out = out[keep].copy()
    if bal is not None:
        out["balance_after"] = bal[keep].values
    dropped = before - len(out)
    if dropped:
        notes.append(f"{dropped} row(s) skipped: unreadable date or amount, or zero amount (often subtotal/blank rows).")
    out["amount"] = out.amount.astype(float).round(2)
    if (out.ts.dt.hour + out.ts.dt.minute + out.ts.dt.second == 0).all():
        # date-only file: keep the file's row order within each day (needed for balance and same-day pass-through)
        out["ts"] = out.ts + pd.to_timedelta(out.groupby([out.cust_id, out.ts.dt.date]).cumcount() + 1, unit="m")
        notes.append("File has dates but no times: same-day order taken from the file's row order.")
    out = out.sort_values(["cust_id", "ts"], kind="stable").reset_index(drop=True)
    if "balance_after" not in out or out.balance_after.isna().mean() > 0.2:
        signed = np.where(out.direction == "CR", out.amount, -out.amount)
        run = pd.Series(signed).groupby(out.cust_id).cumsum()
        mins = run.groupby(out.cust_id).transform("min").clip(upper=0)
        out["balance_after"] = (run - mins).round(2)
        notes.append("No usable balance column: running balance reconstructed (opening balance assumed minimal).")
        out["bal_reconstructed"] = True
    else:
        out["balance_after"] = out.balance_after.ffill().fillna(0)
        out["bal_reconstructed"] = False
    out = out.sort_values("ts", kind="stable").reset_index(drop=True)
    out["txn_id"] = [f"U{100001 + i}" for i in range(len(out))]
    if len(out) == 0:
        raise ValueError("No usable rows after cleaning. Check the date and amount mappings.")
    return out[["txn_id", "cust_id", "ts", "direction", "channel", "amount", "counterparty", "counterparty_type",
                "narration", "branch", "balance_after", "bal_reconstructed", "src_ref"]], notes


def build_customers(tx: pd.DataFrame, cdf: pd.DataFrame | None, m: dict | None) -> tuple[pd.DataFrame, list[str]]:
    notes = []
    ids = tx.cust_id.unique().tolist()
    base = pd.DataFrame({"cust_id": ids})
    first = tx.groupby("cust_id").ts.min().dt.date.astype(str)
    if cdf is not None and m and m.get("account"):
        c = pd.DataFrame({"cust_id": cdf[m["account"]].astype(str).str.strip()})
        for f, col in m.items():
            if col and f != "account":
                c[f] = cdf[col].values
        base = base.merge(c.drop_duplicates("cust_id"), on="cust_id", how="left")
        miss = base["name"].isna().sum() if "name" in base else len(base)
        if miss:
            notes.append(f"{miss} account(s) in transactions have no row in the customer file; defaults used.")
    else:
        notes.append("No customer/KYC file: profile fields (income, risk, PEP...) unknown, so profile-based rules "
                     "R05, R06 and R08 are skipped for these accounts.")

    def col(name, default):
        return base[name] if name in base else pd.Series(default, index=base.index)

    def dstr(s):
        d = parse_dates(s.astype(str))
        return d.dt.date.astype(str).where(d.notna(), "")

    def has(name):
        return (name in base) and base[name].notna() & (base[name].astype(str).str.strip().isin(["", "nan", "None"]) == False)

    miss_parts = []
    for fld, src in [("declared_income", ["income", "turnover"]), ("occupation", ["occupation"]), ("dob", ["dob"]),
                     ("risk_category", ["risk"]), ("pep_flag", ["pep"]), ("kyc_date", ["kyc_date"]),
                     ("account_open_date", ["open_date"]), ("documents", ["notes"]), ("pan", ["pan"])]:
        present = pd.Series(False, index=base.index)
        for sname in src:
            h = has(sname)
            if not isinstance(h, bool):
                present |= h
        miss_parts.append(np.where(present, "", fld))
    missing_fields = [",".join(filter(None, xs)) for xs in zip(*miss_parts)] if miss_parts else [""] * len(base)
    inc = parse_amount(col("income", np.nan).astype(str))
    tov = parse_amount(col("turnover", np.nan).astype(str))
    risk = col("risk", "Medium").astype(str).str.strip().str.title()
    risk = risk.where(risk.isin(["Low", "Medium", "High"]), "Medium")
    pep = col("pep", "").astype(str).str.strip().str.lower().isin(["y", "yes", "true", "1", "pep"])
    seg = col("segment", "Individual").fillna("Individual").astype(str)
    seg = np.where(seg.str.contains("trust|ngo|npo|society|section 8", case=False), "NPO (" + seg + ")", seg)
    open_d = dstr(col("open_date", ""))
    open_d = open_d.where(open_d != "", base.cust_id.map(first))
    kyc_d = dstr(col("kyc_date", ""))
    kyc_d = kyc_d.where(kyc_d != "", open_d)
    cust = pd.DataFrame({
        "cust_id": base.cust_id,
        "name": col("name", None).fillna(base.cust_id).astype(str),
        "dob": dstr(col("dob", "")),
        "pan": col("pan", "").fillna("").astype(str),
        "account_no": base.cust_id,
        "occupation": col("occupation", "Unknown").fillna("Unknown").astype(str),
        "segment": seg,
        "declared_annual_income": inc.fillna(0),
        "expected_monthly_turnover": tov.fillna(0),
        "risk_category": risk,
        "pep": pep,
        "account_open_date": open_d,
        "last_kyc_update": kyc_d,
        "home_branch": col("branch", "").fillna("").astype(str),
        "city": "",
        "documents_on_file": col("notes", "").fillna("").astype(str) if "notes" in base else "Not provided",
        "kyc_notes": "",
        "opening_balance": 0.0,
        "scenario": "uploaded",
        "last_txn_before_window": None,
        "missing_fields": missing_fields,
    })
    return cust, notes
