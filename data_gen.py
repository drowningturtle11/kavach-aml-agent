"""Synthetic core-banking data for a simulated bank ("Awadh Small Finance Bank").

All people, companies and accounts are fictional. The generator is seeded, so
every run produces identical data. Nine customers carry planted scenarios
(six genuinely suspicious, three that look suspicious but are explainable);
the rest are ordinary background customers.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, date

import pandas as pd

SEED = 2026
START = datetime(2026, 8, 1)
END = datetime(2026, 10, 31, 23, 59)
BRANCHES = ["Hazratganj", "Gomti Nagar", "Aminabad", "Alambagh", "Indira Nagar", "Kanpur Mall Rd", "Unnao"]

FIRST = ["Aarav", "Vivek", "Neha", "Pooja", "Rohit", "Sunita", "Amit", "Kavita", "Manish", "Ritu",
         "Sanjay", "Anjali", "Deepak", "Priya", "Rahul", "Meena", "Alok", "Shalini", "Nitin", "Geeta",
         "Harsh", "Swati", "Vikas", "Rekha", "Gaurav", "Nidhi", "Ajay", "Seema", "Tarun", "Usha"]
LAST = ["Srivastava", "Mishra", "Verma", "Tiwari", "Saxena", "Pandey", "Gupta", "Yadav", "Shukla",
        "Agarwal", "Singh", "Dixit", "Bajpai", "Awasthi", "Kapoor", "Rastogi", "Chaurasia", "Nigam"]
CP_PEOPLE = [f"{f} {l}" for f in ["Ramesh", "Suresh", "Mahesh", "Dinesh", "Lalit", "Pankaj", "Anil",
                                     "Sunil", "Rakhi", "Komal", "Jyoti", "Arti", "Bablu", "Pintu",
                                     "Sonu", "Monu", "Raju", "Guddu", "Chhotu", "Kallu"]
             for l in ["Kumar", "Prasad", "Lal", "Devi", "Rawat", "Pal", "Sahu", "Maurya"]]

OCCUPATIONS = [
    # occupation, segment, annual income range (Rs), salary_like
    ("Salaried - private sector", "Individual", (400000, 1800000), True),
    ("Salaried - government", "Individual", (500000, 1500000), True),
    ("Teacher", "Individual", (300000, 800000), True),
    ("Retail shop owner", "Proprietorship", (500000, 2500000), False),
    ("Doctor", "Individual", (1200000, 3500000), False),
    ("Homemaker", "Individual", (0, 200000), False),
]


def _pan(rng):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return "".join(rng.choice(letters) for _ in range(3)) + "P" + rng.choice(letters) + \
        f"{rng.randint(1000, 9999)}" + rng.choice(letters)


def _acct(rng):
    return f"5{rng.randint(10**10, 10**11 - 1)}"


def _ts(rng, day: date, h0=9, h1=20):
    return datetime(day.year, day.month, day.day, rng.randint(h0, h1), rng.randint(0, 59), rng.randint(0, 59))


def _days(start=START, end=END):
    d = start.date()
    while d <= end.date():
        yield d
        d += timedelta(days=1)


class _Builder:
    def __init__(self):
        self.rng = random.Random(SEED)
        self.customers = []
        self.txns = []
        self.n_txn = 0
        self.n_cust = 0

    # ---------- helpers ----------
    def new_customer(self, **kw):
        self.n_cust += 1
        rng = self.rng
        base = dict(
            cust_id=f"C{1000 + self.n_cust}",
            name=f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            dob=date(rng.randint(1960, 2000), rng.randint(1, 12), rng.randint(1, 28)).isoformat(),
            pan=_pan(rng),
            account_no=_acct(rng),
            occupation="Salaried - private sector",
            segment="Individual",
            declared_annual_income=600000,
            expected_monthly_turnover=60000,
            risk_category="Low",
            pep=False,
            account_open_date=date(rng.randint(2012, 2023), rng.randint(1, 12), rng.randint(1, 28)).isoformat(),
            last_kyc_update=date(rng.randint(2022, 2025), rng.randint(1, 12), rng.randint(1, 28)).isoformat(),
            home_branch=rng.choice(BRANCHES[:5]),
            city="Lucknow",
            documents_on_file="PAN, Aadhaar (masked), address proof",
            kyc_notes="",
            opening_balance=round(rng.uniform(20000, 400000), 2),
            scenario="background",
        )
        base.update(kw)
        self.customers.append(base)
        return base

    def add(self, cust, ts, direction, channel, amount, cp_name="", cp_type="individual", narration="",
            branch=None):
        self.n_txn += 1
        self.txns.append(dict(
            txn_id=f"T{100000 + self.n_txn}",
            cust_id=cust["cust_id"],
            ts=ts,
            direction=direction,
            channel=channel,
            amount=round(float(amount), 2),
            counterparty=cp_name,
            counterparty_type=cp_type,
            narration=narration,
            branch=branch or cust["home_branch"],
        ))

    # ---------- background behaviour ----------
    def background(self, cust, salary=None, income=None):
        rng = self.rng
        monthly = (income or cust["declared_annual_income"]) / 12
        for d in _days():
            if salary and d.day == 1:
                self.add(cust, _ts(rng, d, 9, 11), "CR", "NEFT", salary, "Employer Payroll A/c", "company",
                         "SALARY CREDIT")
            if d.day == 5 and monthly > 15000:
                self.add(cust, _ts(rng, d), "DR", "NEFT", round(monthly * rng.uniform(0.15, 0.3), -2),
                         "Housing / Rent", "individual", "RENT")
            if rng.random() < 0.35:
                self.add(cust, _ts(rng, d, 8, 22), "DR", "UPI", round(rng.uniform(80, max(400, monthly * 0.03)), 0),
                         rng.choice(["Grocery Mart", "Fuel Station", "Pharmacy", "Online Retail", "Restaurant"]),
                         "merchant", "UPI PURCHASE")
            if rng.random() < 0.05:
                self.add(cust, _ts(rng, d), "DR", "ATM", rng.choice([2000, 3000, 5000, 10000]), "", "self",
                         "ATM WDL")
            if d.day == 10:
                self.add(cust, _ts(rng, d), "DR", "NEFT", round(monthly * 0.05, -2) + 500, "Electricity / Mobile bills",
                         "company", "BILL PAY")

    def shop_background(self, cust, daily_cash=(8000, 30000)):
        rng = self.rng
        for d in _days():
            if d.weekday() < 6 and rng.random() < 0.55:
                self.add(cust, _ts(rng, d, 17, 20), "CR", "CASH", round(rng.uniform(*daily_cash), -2), "", "self",
                         "CASH DEPOSIT")
            if rng.random() < 0.4:
                self.add(cust, _ts(rng, d), "CR", "UPI", round(rng.uniform(200, 4000), 0), "Retail customers",
                         "individual", "UPI COLLECT")
            if d.day in (7, 21):
                self.add(cust, _ts(rng, d), "DR", "NEFT", round(rng.uniform(60000, 180000), -2),
                         rng.choice(["Wholesale Supplier Pvt Ltd", "FMCG Distributor"]), "company", "SUPPLIER PAYMENT")
            if rng.random() < 0.2:
                self.add(cust, _ts(rng, d), "DR", "UPI", round(rng.uniform(100, 3000), 0), "Misc merchants",
                         "merchant", "UPI PURCHASE")


def generate():
    b = _Builder()
    rng = b.rng

    # ---------------- background customers ----------------
    for _ in range(46):
        occ, seg, (lo, hi), salaried = rng.choice(OCCUPATIONS)
        income = round(rng.uniform(lo, hi), -3)
        c = b.new_customer(occupation=occ, segment=seg, declared_annual_income=income,
                           expected_monthly_turnover=round(max(income, 120000) / 12 * 1.3, -3),
                           risk_category=rng.choices(["Low", "Medium"], [0.8, 0.2])[0])
        if seg == "Proprietorship":
            c["expected_monthly_turnover"] = round(income / 12 * 8, -3)
            b.shop_background(c, daily_cash=(3000, 15000))
        elif salaried:
            b.background(c, salary=round(income / 12 * 0.9, -2))
        else:
            b.background(c, income=max(income, 150000))
            if occ == "Doctor":
                for d in _days():
                    if rng.random() < 0.3:
                        b.add(c, _ts(rng, d), "CR", "UPI", round(rng.uniform(500, 3000), -2), "Patients",
                              "individual", "CONSULTATION FEE")

    # ---------------- S1: cash structuring just below Rs 50,000 ----------------
    s1 = b.new_customer(name="Rakesh Chandra Jaiswal", occupation="Small trader (hardware)",
                        segment="Proprietorship", declared_annual_income=650000, expected_monthly_turnover=150000,
                        risk_category="Medium", account_open_date="2019-06-14", last_kyc_update="2023-02-10",
                        home_branch="Aminabad", documents_on_file="PAN, Aadhaar (masked), Udyam registration",
                        scenario="S1_structuring")
    b.shop_background(s1, daily_cash=(2000, 9000))
    for d in _days(datetime(2026, 9, 1), datetime(2026, 10, 25)):
        if d.weekday() < 6 and rng.random() < 0.72:
            for _ in range(rng.choice([1, 1, 2])):
                b.add(s1, _ts(rng, d, 10, 16), "CR", "CASH", rng.choice(range(48200, 49901, 100)), "", "self",
                      "CASH DEPOSIT", branch=rng.choice(["Aminabad", "Alambagh", "Hazratganj", "Unnao", "Kanpur Mall Rd"]))
    for d in [date(2026, 9, 18), date(2026, 10, 3), date(2026, 10, 19), date(2026, 10, 28)]:
        b.add(s1, _ts(rng, d), "DR", "RTGS", rng.choice([480000, 520000, 610000, 545000]),
              "Shreeji Impex (unverified)", "company", "RTGS TRF")

    # ---------------- S2: money mule (student, UPI fan-in, rapid fan-out) ----------------
    s2 = b.new_customer(name="Aditya Kumar Rawat", dob="2005-03-22", occupation="Student",
                        declared_annual_income=0, expected_monthly_turnover=10000, risk_category="Low",
                        account_open_date="2026-06-20", last_kyc_update="2026-06-20", home_branch="Indira Nagar",
                        opening_balance=1500.0, scenario="S2_money_mule")
    for d in _days():
        if rng.random() < 0.25:
            b.add(s2, _ts(rng, d, 9, 22), "DR", "UPI", round(rng.uniform(50, 400)), "Canteen / Food app",
                  "merchant", "UPI PURCHASE")
        if d.day == 3:
            b.add(s2, _ts(rng, d), "CR", "UPI", 4000, "Parent", "individual", "POCKET MONEY")
    senders = rng.sample(CP_PEOPLE, 48)
    for d in _days(datetime(2026, 9, 12), datetime(2026, 10, 30)):
        if rng.random() < 0.6:
            day_total = 0
            for _ in range(rng.randint(2, 6)):
                amt = round(rng.uniform(4000, 46000), -2)
                day_total += amt
                b.add(s2, _ts(rng, d, 10, 17), "CR", "UPI", amt, rng.choice(senders), "individual", "UPI P2P")
            out_ts = datetime(d.year, d.month, d.day, 19, rng.randint(0, 59))
            b.add(s2, out_ts, "DR", "IMPS", round(day_total * rng.uniform(0.93, 0.98), -2),
                  rng.choice(["M. Rathore (other bank)", "K. Thakur (other bank)"]), "individual", "IMPS P2A")

    # ---------------- S3: dormant reactivation + foreign inward + rapid withdrawal ----------------
    s3 = b.new_customer(name="Om Prakash Dwivedi", dob="1957-11-02", occupation="Retired",
                        declared_annual_income=240000, expected_monthly_turnover=25000, risk_category="Low",
                        account_open_date="2009-04-01", last_kyc_update="2021-08-30", home_branch="Hazratganj",
                        opening_balance=18250.0, kyc_notes="Account inoperative since Mar-2024 (no customer-induced txn).",
                        scenario="S3_dormant_reactivation")
    b.add(s3, datetime(2026, 9, 9, 11, 5), "CR", "SWIFT_IN", 3850000, "Global Trade Consultancy FZE", "foreign_entity",
          "INWARD REMIT - CONSULTANCY")
    for d, amt, ch, cp in [(date(2026, 9, 10), 900000, "CASH", ""), (date(2026, 9, 11), 950000, "RTGS", "Vardhan Traders"),
                           (date(2026, 9, 12), 880000, "RTGS", "Kesari Logistics"), (date(2026, 9, 14), 600000, "CASH", ""),
                           (date(2026, 9, 15), 450000, "RTGS", "Vardhan Traders")]:
        b.add(s3, _ts(rng, d), "DR", ch, amt, cp, "company" if cp else "self",
              "CASH WDL" if ch == "CASH" else "RTGS TRF", branch="Hazratganj")
    for d in _days(datetime(2026, 9, 16)):
        if rng.random() < 0.05:
            b.add(s3, _ts(rng, d), "DR", "ATM", 5000, "", "self", "ATM WDL")

    # ---------------- S4: PEP receiving large 'consultancy' credits ----------------
    s4 = b.new_customer(name="Sushila Devi Katiyar", occupation="Elected municipal corporator",
                        declared_annual_income=1400000, expected_monthly_turnover=150000, risk_category="High", pep=True,
                        account_open_date="2015-01-12", last_kyc_update="2024-01-20", home_branch="Gomti Nagar",
                        documents_on_file="PAN, Aadhaar (masked), PEP declaration, ITR AY2024-25",
                        kyc_notes="Domestic PEP. Senior management approval on file (2022).", scenario="S4_pep")
    b.background(s4, salary=None, income=1400000)
    for d, amt, cp in [(date(2026, 8, 19), 2500000, "Shubh Infra Developers Pvt Ltd"),
                       (date(2026, 9, 23), 2200000, "Shubh Infra Developers Pvt Ltd"),
                       (date(2026, 10, 14), 1800000, "Nirmaan Buildcon LLP")]:
        b.add(s4, _ts(rng, d), "CR", "RTGS", amt, cp, "company", "CONSULTANCY CHARGES")
        b.add(s4, _ts(rng, d + timedelta(days=2)), "DR", "RTGS", round(amt * 0.9, -3), "Vikram Katiyar", "individual",
              "TRF TO RELATIVE")

    # ---------------- S5: third-party cheques followed by large cash withdrawals ----------------
    s5 = b.new_customer(name="Pradeep Sonkar", occupation="Freelance event manager", declared_annual_income=500000,
                        expected_monthly_turnover=60000, risk_category="Medium", account_open_date="2026-03-02",
                        last_kyc_update="2026-03-02", home_branch="Aminabad", scenario="S5_third_party_cheques")
    b.background(s5, income=500000)
    for wk in range(9):
        base = date(2026, 8, 10) + timedelta(days=wk * 9)
        tot = 0
        for k in range(rng.randint(3, 5)):
            amt = round(rng.uniform(60000, 140000), -3)
            tot += amt
            b.add(s5, _ts(rng, base + timedelta(days=k % 2)), "CR", "CHEQUE", amt, rng.choice(CP_PEOPLE), "individual",
                  "CLG CHQ DEPOSIT")
        b.add(s5, _ts(rng, base + timedelta(days=3)), "DR", "CASH", round(tot * 0.95, -3), "", "self",
              "CASH WDL - SELF CHQ")

    # ---------------- S6: NPO with large receipts (reporting obligation; some red flags) ----------------
    s6 = b.new_customer(name="Jan Kalyan Seva Trust", segment="NPO (Trust)", occupation="Charitable trust",
                        declared_annual_income=2400000, expected_monthly_turnover=250000, risk_category="Medium",
                        account_open_date="2017-07-07", last_kyc_update="2024-05-11", home_branch="Alambagh",
                        documents_on_file="Trust deed, 12A/80G certificates, NGO DARPAN ID, audited accounts FY25",
                        scenario="S6_npo_receipts", dob="2017-07-07")
    for d in _days():
        if rng.random() < 0.5:
            b.add(s6, _ts(rng, d), "CR", "UPI", round(rng.uniform(500, 15000), -2), rng.choice(CP_PEOPLE), "individual",
                  "DONATION")
        if d.day == 2:
            b.add(s6, _ts(rng, d), "DR", "NEFT", 85000, "Staff salaries", "individual", "SALARY")
    for d, amt in [(date(2026, 10, 6), 1500000), (date(2026, 10, 8), 650000)]:
        b.add(s6, _ts(rng, d), "CR", "NEFT", amt, "Mehta Family Foundation", "company", "CSR / GRANT - SCHOOL KITS")
    b.add(s6, _ts(rng, date(2026, 10, 12)), "DR", "NEFT", 1900000, "Shiksha Stationers Pvt Ltd", "company",
          "PURCHASE - SCHOOL KITS (INV 8812)")

    # ---------------- F1: property sale (looks big, is explained) ----------------
    f1 = b.new_customer(name="Nikhil Bhargava", occupation="Salaried - IT manager", declared_annual_income=2600000,
                        expected_monthly_turnover=250000, risk_category="Low", account_open_date="2014-09-19",
                        last_kyc_update="2025-11-02", home_branch="Gomti Nagar",
                        documents_on_file="PAN, Aadhaar (masked), salary slips, registered sale deed (flat, Pune) dated 2026-09-02",
                        kyc_notes="Customer declared sale of inherited flat in Pune; sale deed copy submitted at branch 2026-09-03.",
                        scenario="F1_property_sale")
    b.background(f1, salary=180000)
    b.add(f1, datetime(2026, 9, 4, 12, 40), "CR", "RTGS", 8200000, "Ketan & Rupal Deshmukh", "individual",
          "SALE CONSIDERATION FLAT B-704 PUNE")
    b.add(f1, datetime(2026, 9, 8, 15, 10), "DR", "NEFT", 5000000, "SBI Mutual Fund", "company", "MF PURCHASE")
    b.add(f1, datetime(2026, 9, 20, 11, 0), "DR", "RTGS", 2500000, "HDFC Bank Home Loan A/c", "company", "HOME LOAN PREPAY")

    # ---------------- F2: festive-season wholesaler (CTR obligation, not suspicious) ----------------
    f2 = b.new_customer(name="Mahesh Kumar Agrahari", occupation="Wholesale grocery (kirana) dealer", segment="Proprietorship",
                        declared_annual_income=3600000, expected_monthly_turnover=4500000, risk_category="Medium",
                        account_open_date="2011-02-15", last_kyc_update="2024-10-01", home_branch="Aminabad",
                        documents_on_file="PAN, GSTIN, GST returns FY25 (turnover Rs 5.1 cr), shop establishment certificate",
                        kyc_notes="Cash-intensive wholesale business; festive-season (Oct-Nov) peaks every year.",
                        scenario="F2_festive_wholesaler")
    for d in _days():
        peak = d.month == 10
        if d.weekday() < 6:
            b.add(f2, _ts(rng, d, 18, 20), "CR", "CASH",
                  round(rng.uniform(70000, 160000) * (1.8 if peak else 1.0), -3), "", "self", "CASH DEPOSIT - DAILY SALES")
        if d.day in (4, 11, 18, 25):
            b.add(f2, _ts(rng, d), "DR", "RTGS", round(rng.uniform(600000, 1400000) * (1.6 if peak else 1), -3),
                  rng.choice(["Hindustan FMCG Distributors", "Awadh Agro Foods Pvt Ltd", "Shakti Edible Oils"]),
                  "company", "SUPPLIER PAYMENT - GST INV")

    # ---------------- F3: sanctions near-match (different person) ----------------
    f3 = b.new_customer(name="Suresh Kumar Nair", dob="1988-05-17", occupation="Salaried - bank clerk",
                        declared_annual_income=720000, expected_monthly_turnover=70000, risk_category="Low",
                        account_open_date="2016-08-08", last_kyc_update="2024-06-30", home_branch="Indira Nagar",
                        scenario="F3_watchlist_near_match")
    b.background(f3, salary=54000)

    # ---------------- F4: retired couple, FD maturity + son's remittance from abroad ----------------
    f4 = b.new_customer(name="Kamla Shankar Tripathi", dob="1955-01-30", occupation="Retired - state govt pensioner",
                        declared_annual_income=480000, expected_monthly_turnover=45000, risk_category="Low",
                        account_open_date="1998-03-11", last_kyc_update="2025-12-15", home_branch="Indira Nagar",
                        documents_on_file="PAN, Aadhaar (masked), PPO (pension order), son's overseas employment letter (Toronto)",
                        kyc_notes="Son employed in Canada; sends periodic family maintenance remittances.",
                        scenario="F4_pensioner_remittance")
    b.background(f4, salary=38000)
    b.add(f4, datetime(2026, 8, 14, 10, 15), "CR", "SWIFT_IN", 1250000, "Ankit Tripathi (son, Toronto)", "individual",
          "INWARD REMIT - FAMILY MAINTENANCE")
    b.add(f4, datetime(2026, 10, 2, 10, 5), "CR", "INTERNAL", 1450000, "Own FD A/c maturity", "self", "FD MATURITY PROCEEDS")
    b.add(f4, datetime(2026, 10, 6, 12, 30), "DR", "INTERNAL", 1400000, "Own FD A/c (renewal)", "self", "NEW FD BOOKED")
    b.add(f4, datetime(2026, 8, 25, 11, 0), "DR", "NEFT", 650000, "Max Super Speciality Hospital", "company",
          "HOSPITAL BILL")

    # ---------------- balances ----------------
    cust_df = pd.DataFrame(b.customers)
    tx = pd.DataFrame(b.txns).sort_values(["cust_id", "ts"]).reset_index(drop=True)
    tx["signed"] = tx.apply(lambda r: r.amount if r.direction == "CR" else -r.amount, axis=1)
    open_bal = cust_df.set_index("cust_id")["opening_balance"]
    tx["balance_after"] = tx.groupby("cust_id")["signed"].cumsum() + tx["cust_id"].map(open_bal)
    # top up any background customer that would go negative (keeps data realistic)
    neg = tx.groupby("cust_id")["balance_after"].min()
    for cid, mn in neg.items():
        if mn < 0:
            cust_df.loc[cust_df.cust_id == cid, "opening_balance"] += round(-mn + 25000, -3)
    open_bal = cust_df.set_index("cust_id")["opening_balance"]
    tx["balance_after"] = (tx.groupby("cust_id")["signed"].cumsum() + tx["cust_id"].map(open_bal)).round(2)
    tx = tx.drop(columns=["signed"]).sort_values("ts").reset_index(drop=True)
    tx["txn_id"] = [f"T{100001 + i}" for i in range(len(tx))]

    # dormant customer's last txn before reactivation (history, outside window)
    cust_df["last_txn_before_window"] = None
    cust_df.loc[cust_df.scenario == "S3_dormant_reactivation", "last_txn_before_window"] = "2024-03-18"
    return cust_df, tx


# Demo watchlist: entirely fictional entries used only to exercise the screening logic.
DEMO_WATCHLIST = [
    {"list_id": "DEMO-001", "name": "Suresh K Nair", "dob": "1961-02-09", "nationality": "Fictionland",
     "note": "Fictional demo entry"},
    {"list_id": "DEMO-002", "name": "Viktor Halden", "dob": "1970-07-01", "nationality": "Fictionland",
     "note": "Fictional demo entry"},
    {"list_id": "DEMO-003", "name": "Orion Maritime Holdings", "dob": "", "nationality": "Fictionland",
     "note": "Fictional demo entry"},
]


if __name__ == "__main__":
    c, t = generate()
    print(len(c), "customers", len(t), "transactions")
    print(c.scenario.value_counts())
