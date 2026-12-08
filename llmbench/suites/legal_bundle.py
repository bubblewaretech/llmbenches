"""Hard legal review: a generated deal bundle with scenario questions.

Each bundle (fully determined by its seed) contains, in date order:
  1. a NON-BINDING term sheet with different numbers (superseded; a distractor)
  2. a Master Services Agreement with an order-of-precedence clause (three variants)
  3. Order Form No. 1 (fees, ramp, committed term, sometimes overriding payment / breach terms)
  4. a Data Protection Addendum
  5. Amendment No. 1, executed by both parties
  6. Amendment No. 2, signed by only one party or marked DRAFT (must be ignored: the MSA requires
     amendments to be signed by both parties)

Questions apply the documents to facts: the fee in effect after compounding escalations, liability caps
computed from 12 months of fees (with ramp months, months before service start, a floor, a super-cap
and uncapped carve-outs), which document controls a conflicting term, whether a breach notice was in
time, payment due dates, a termination-for-convenience fee, courier deemed-receipt over weekends and
listed holidays, assignment to an acquirer that may be a listed Competitor, and terms changed or
deleted by the executed amendment versus terms only proposed in the unexecuted one.
"""
from __future__ import annotations

import datetime as dt
import random
from decimal import ROUND_HALF_UP, Decimal

from .legal_docs import COMPANIES, FOREIGN, PEOPLE, STATES, CITIES, STREETS, long_date, money, pct_text, words

D2 = Decimal("0.01")
COMPETITOR_POOL = ["Vantor Systems, Inc.", "Glasswing Software LLC", "Ironbark Cloud Corp.", "Meridian Stack, Inc.",
                   "Pinecrest Platforms LLC", "Halcyon Ops Corp.", "Tidewater Digital, Inc.", "Oakmont Data LLC"]
ACQUIRER_POOL = ["Brookhaven Partners Holdings, Inc.", "Sterling Ash Group LLC", "Kingsway Acquisition Corp.",
                 "Larchmont Industries, Inc."]


def r2(x) -> Decimal:
    return Decimal(x).quantize(D2, rounding=ROUND_HALF_UP)


def usd(x: Decimal) -> str:
    return f"US${x:,.2f}"


def add_months(d: dt.date, n: int) -> dt.date:
    y, m = divmod(d.month - 1 + n, 12)
    return d.replace(year=d.year + y, month=m + 1)


def months_between(a: dt.date, b: dt.date) -> int:
    return (b.year - a.year) * 12 + (b.month - a.month)


def wd(d: dt.date) -> str:
    return f"{d:%A}, {long_date(d)}"


def iso(d: dt.date) -> str:
    return d.isoformat()


def add_business_days(d: dt.date, n: int, holidays: set) -> dt.date:
    while n:
        d += dt.timedelta(days=1)
        if d.weekday() < 5 and d not in holidays:
            n -= 1
    return d


def _sig(left, right, l_signer, r_signer, date, left_signed=True, right_signed=True):
    def blk(label, name, signer, signed):
        if not signed:
            return f"{label}: {name}\n\nBy: ______________________\nName: ____________________\nTitle: ___________________\nDate: ____________________"
        return f"{label}: {name}\n\nBy: /s/ {signer[0]}\nName: {signer[0]}\nTitle: {signer[1]}\nDate: {long_date(date)}"
    return blk("PROVIDER", left, l_signer, left_signed) + "\n\n" + blk("CUSTOMER", right, r_signer, right_signed)


QUESTIONS = [
    ("initial_term_end_date", "date", "Last day of the Initial Term."),
    ("monthly_fee_for_month", "number", "Monthly Fee (US$) for the service month beginning {fee_date}."),
    ("liability_cap_general_usd", "number",
     "Assume an event on {event_date} gives rise to a claim by Customer against Provider for breach of the service-level "
     "warranty that does not involve Personal Data. Maximum aggregate liability (US$) of Provider for that claim."),
    ("liability_cap_data_protection", "number|UNCAPPED",
     "Same event date, but the claim is a Data Protection Claim. Maximum aggregate liability (US$) of Provider, or \"UNCAPPED\"."),
    ("liability_cap_ip_indemnity", "number|UNCAPPED",
     "Same event date, but the claim is for Provider's obligations under its intellectual-property indemnity. Maximum "
     "aggregate liability (US$) of Provider, or \"UNCAPPED\"."),
    ("breach_notification_hours", "integer",
     "Maximum number of hours within which Provider must notify Customer of a Security Incident, after applying the "
     "order of precedence and any effective amendment."),
    ("breach_hours_controlling_document", "enum:MSA|ORDER_FORM|DPA|AMENDMENT_1",
     "Which document's provision determines that number of hours?"),
    ("breach_notice_timely", "boolean",
     "Provider discovered a Security Incident affecting Customer Personal Data at {disc}. It notified Customer at "
     "{notif}. Was the notice timely?"),
    ("payment_due_date", "date", "Provider issues an invoice under Order Form No. 1 dated {invoice_date}. Date by which payment is due."),
    ("termination_for_convenience_fee", "number|NOT_PERMITTED",
     "On {tfc_notice}, Customer gives written notice terminating the Agreement for convenience effective {tfc_eff}. "
     "Termination fee (US$) payable, or \"NOT_PERMITTED\" if the Agreement does not permit that termination."),
    ("courier_notice_deemed_received", "date",
     "Customer dispatches a notice of non-renewal by overnight courier on {dispatch}. Date on which it is deemed received."),
    ("nonrenewal_notice_timely", "boolean",
     "Is that courier notice timely to prevent the Agreement renewing at the end of the Initial Term?"),
    ("email_nonrenewal_effective", "boolean",
     "Would a notice of non-renewal sent only by email be effective under the Agreement?"),
    ("assignment_consent_required", "boolean",
     "Customer is merging into {acquirer}, which will acquire all of Customer's assets, and Customer will assign the "
     "Agreement to it. Is Provider's consent required for that assignment?"),
    ("governing_law_state", "string|NOT_STATED", "US state whose law governs the Agreement (state name only), or \"NOT_STATED\"."),
    ("subprocessor_objection_days", "integer", "Number of days Customer has to object to a new sub-processor."),
]

CATEGORIES = {
    "initial_term_end_date": "extraction",
    "monthly_fee_for_month": "calculation",
    "liability_cap_general_usd": "calculation",
    "liability_cap_data_protection": "calculation",
    "liability_cap_ip_indemnity": "risk_terms",
    "breach_notification_hours": "precedence",
    "breach_hours_controlling_document": "precedence",
    "breach_notice_timely": "scenario",
    "payment_due_date": "precedence",
    "termination_for_convenience_fee": "calculation",
    "courier_notice_deemed_received": "deadline",
    "nonrenewal_notice_timely": "deadline",
    "email_nonrenewal_effective": "extraction",
    "assignment_consent_required": "scenario",
    "governing_law_state": "amended",
    "subprocessor_objection_days": "amended",
}


def generate_bundle(seed: int, size: str = "standard") -> dict:
    rng = random.Random(f"bundle-{seed}")
    prov, cust = rng.sample(COMPANIES, 2)
    p_state, c_state = rng.choice(list(STATES)), rng.choice(list(STATES))
    signers = rng.sample(PEOPLE, 4)
    city = rng.choice(CITIES)

    # ------------------------------------------------------------ economic terms
    msa_date = dt.date(2024, 1, 1) + dt.timedelta(days=rng.randint(0, 540))
    start = add_months(msa_date.replace(day=1), rng.randint(1, 2))           # Service Start Date (1st of month)
    term_months = rng.choice([24, 36, 36, 48])
    end = add_months(start, term_months) - dt.timedelta(days=1)
    base_fee = Decimal(rng.choice(range(9_500, 62_000, 250)))
    esc = rng.choice([3, 4, 5, 6])
    ramp = rng.random() < 0.6
    ramp_pct = rng.choice([50, 60, 75]) if ramp else 100
    ramp_months = rng.choice([2, 3]) if ramp else 0

    def fee(m: int) -> Decimal:
        f = base_fee
        for _ in range(m // 12):
            f = r2(f * (1 + Decimal(esc) / 100))
        if m < ramp_months:
            f = r2(f * Decimal(ramp_pct) / 100)
        return f

    P = {
        "prec": rng.choice(["DPA_FIRST", "OF_EXPRESS_ONLY", "MSA_FIRST"]),
        "pay_msa": rng.choice([30, 45]),
        "of_pay": rng.choice([None, 60, 15, 60]),
        "of_pay_express": rng.random() < 0.5,
        "late": rng.choice([1.0, 1.5]),
        "nonrenew": rng.choice([60, 90, 120]),
        "tfc": "LOCKIN" if rng.random() < 0.8 else "NONE",
        "tfc_lock": rng.choice([12, 18]),
        "tfc_days": rng.choice([60, 90]),
        "tfc_pct": rng.choice([50, 75, 100]),
        "h_msa": rng.choice([72, 96]),
        "h_dpa": rng.choice([24, 36, 48]),
        "of_breach": rng.choice([None, 12, 24]),
        "of_breach_express": rng.random() < 0.6,
        "cap_mult": rng.choice([1, 1.5, 2]),
        "cap_floor": rng.choice([250_000, 500_000, 750_000, 1_000_000]),
        "dp": rng.choice(["MULT", "FIXED", "UNCAPPED"]),
        "dp_mult": rng.choice([2, 3]),
        "dp_fixed": rng.choice([2_000_000, 3_000_000, 5_000_000]),
        "ip": rng.choice(["UNCAPPED", "MULT"]),
        "law": rng.choice(list(STATES)),
        "email_ok_all": rng.random() < 0.35,
        "subproc": rng.choice([10, 14, 30]),
        "conf_years": rng.choice([3, 5]),
    }
    if P["prec"] == "OF_EXPRESS_ONLY" and P["of_breach"] is None and rng.random() < 0.7:
        P["of_breach"] = rng.choice([12, 24])
    if P["of_breach"] is not None and P["of_breach"] >= P["h_dpa"]:
        P["of_breach"] = 12
    competitors = rng.sample(COMPETITOR_POOL, 3)
    others = [c for c in COMPETITOR_POOL if c not in competitors]
    acquirer_status = rng.choice(["LISTED", "ADDED_A1", "PROPOSED_A2", "NOT_LISTED"])
    acquirer = {"LISTED": rng.choice(competitors), "ADDED_A1": others[0], "PROPOSED_A2": others[1],
                "NOT_LISTED": rng.choice(ACQUIRER_POOL)}[acquirer_status]

    # ------------------------------------------------------------ Amendment No. 1 (executed) and No. 2 (not)
    a1_date = add_months(start, rng.randint(2, 6)) + dt.timedelta(days=rng.randint(3, 20))
    a1_prob = {"cap_mult": 0.45, "cap_floor": 0.35, "law": 0.5, "breach": 0.22, "subproc": 0.5, "payment": 0.35,
               "nonrenew": 0.45, "tfc_delete": 0.2}
    a1 = set()
    while len(a1) < 2:
        a1 = {k for k, pr in a1_prob.items() if rng.random() < pr}
    if acquirer_status == "ADDED_A1":
        a1.add("competitor")
    A1 = {}
    if "cap_mult" in a1:
        A1["cap_mult"] = rng.choice([m for m in (1, 1.5, 2, 3) if m != P["cap_mult"]])
    if "cap_floor" in a1:
        A1["cap_floor"] = rng.choice([f for f in (250_000, 500_000, 750_000, 1_000_000, 1_500_000) if f != P["cap_floor"]])
    if "law" in a1:
        A1["law"] = rng.choice([None, rng.choice([s for s in STATES if s != P["law"]])])
    if "breach" in a1:
        A1["breach"] = rng.choice([h for h in (12, 18, 24, 48) if h not in (P["h_dpa"], P["h_msa"], P["of_breach"])])
    if "subproc" in a1:
        A1["subproc"] = rng.choice([d for d in (15, 20, 45) if d != P["subproc"]])
    if "payment" in a1:
        A1["payment"] = rng.choice([d for d in (20, 40, 50) if d not in (P["pay_msa"], P["of_pay"])])
    if "nonrenew" in a1:
        A1["nonrenew"] = rng.choice([d for d in (45, 75, 150) if d != P["nonrenew"]])
    if "tfc_delete" in a1 and P["tfc"] == "LOCKIN":
        A1["tfc_delete"] = True
    if "competitor" in a1:
        A1["competitor"] = acquirer
    a2_date = a1_date + dt.timedelta(days=rng.randint(40, 160))
    a2_kind = rng.choice(["ONE_SIGNATURE", "DRAFT"])
    A2 = {"law": rng.choice([s for s in STATES if s not in (P["law"], A1.get("law"))]),
          "subproc": rng.choice([d for d in (5, 7, 60) if d not in (P["subproc"], A1.get("subproc"))]),
          "breach": rng.choice([h for h in (6, 8, 120) if h not in (P["h_dpa"], P["h_msa"])]),
          "nonrenew": rng.choice([d for d in (30, 180) if d not in (P["nonrenew"], A1.get("nonrenew"))])}
    if acquirer_status == "PROPOSED_A2":
        A2["competitor"] = acquirer
    A2["keys"] = rng.sample(["law", "subproc", "breach", "nonrenew"], rng.randint(2, 3)) + \
        (["competitor"] if "competitor" in A2 else [])

    # ------------------------------------------------------------ effective terms
    cap_mult = A1.get("cap_mult", P["cap_mult"])
    cap_floor = A1.get("cap_floor", P["cap_floor"])
    law = A1["law"] if "law" in A1 else P["law"]
    subproc = A1.get("subproc", P["subproc"])
    nonrenew = A1.get("nonrenew", P["nonrenew"])
    tfc_allowed = P["tfc"] == "LOCKIN" and not A1.get("tfc_delete")
    comp_list = competitors + ([A1["competitor"]] if "competitor" in A1 else [])

    if "breach" in A1:
        hours, controller = A1["breach"], "AMENDMENT_1"
    elif P["prec"] == "DPA_FIRST":
        hours, controller = P["h_dpa"], "DPA"
    elif P["prec"] == "OF_EXPRESS_ONLY":
        if P["of_breach"] is not None and P["of_breach_express"]:
            hours, controller = P["of_breach"], "ORDER_FORM"
        else:
            hours, controller = P["h_dpa"], "DPA"
    else:
        hours, controller = P["h_msa"], "MSA"

    if "payment" in A1:
        pay_days = A1["payment"]
    elif P["of_pay"] is None or P["prec"] == "MSA_FIRST":
        pay_days = P["pay_msa"]
    elif P["prec"] == "DPA_FIRST":
        pay_days = P["of_pay"]
    else:
        pay_days = P["of_pay"] if P["of_pay_express"] else P["pay_msa"]

    # ------------------------------------------------------------ scenarios
    first_scn = max(a1_date, start) + dt.timedelta(days=1)
    lo_m = max(months_between(start, first_scn) + 1, 7)
    fee_m = rng.randint(max(lo_m, 12), term_months - 1)
    fee_date = add_months(start, fee_m)
    ev_m = rng.randint(lo_m, min(term_months - 1, 30))
    event_date = add_months(start, ev_m) + dt.timedelta(days=rng.randint(4, 24))
    window = [m for m in range(ev_m - 12, ev_m) if 0 <= m < term_months]
    fees12 = sum((fee(m) for m in window), Decimal(0))
    gen_cap = max(Decimal(cap_floor), r2(fees12 * Decimal(str(cap_mult))))
    dp_cap = {"MULT": r2(gen_cap * P["dp_mult"]), "FIXED": Decimal(P["dp_fixed"]), "UNCAPPED": "UNCAPPED"}[P["dp"]]
    ip_cap = "UNCAPPED" if P["ip"] == "UNCAPPED" else r2(gen_cap * 3)

    disc = dt.datetime.combine(first_scn + dt.timedelta(days=rng.randint(20, 300)), dt.time(rng.randint(0, 23), rng.choice([0, 15, 30, 45])))
    lag = hours + rng.choice([-1, 1]) * rng.choice([1, 2, 3, 5, 7, 10])
    lag = max(1, lag)
    notif = disc + dt.timedelta(hours=lag)
    breach_timely = lag <= hours

    invoice_date = first_scn + dt.timedelta(days=rng.randint(10, 400))
    due = invoice_date + dt.timedelta(days=pay_days)

    lock_start = add_months(start, P["tfc_lock"])
    tfc_eff_m = rng.randint(6, P["tfc_lock"] - 1) if rng.random() < 0.3 else rng.randint(P["tfc_lock"], term_months - 3)
    tfc_notice_gap = P["tfc_days"] + rng.randint(3, 25)
    while add_months(start, tfc_eff_m) - dt.timedelta(days=tfc_notice_gap) <= first_scn:
        tfc_eff_m += 1
    tfc_eff = add_months(start, tfc_eff_m)
    tfc_notice = tfc_eff - dt.timedelta(days=tfc_notice_gap)
    if tfc_allowed and tfc_eff >= lock_start:
        tfc_fee = r2(fee(tfc_eff_m) * (term_months - tfc_eff_m) * Decimal(P["tfc_pct"]) / 100)
    else:
        tfc_fee = "NOT_PERMITTED"

    deadline = end - dt.timedelta(days=nonrenew)          # notice must be received on or before this date
    hols = set()
    for y in range(start.year, end.year + 2):
        hols |= {dt.date(y, 1, 1), dt.date(y, 7, 4), dt.date(y, 11, 11), dt.date(y, 12, 25), dt.date(y, 12, 26)}
        for _ in range(2):                                 # two office-closure days per year
            d = dt.date(y, rng.randint(2, 10), rng.randint(1, 28))
            if d.weekday() < 5:
                hols.add(d)
    dispatch = next(d for d in (deadline - dt.timedelta(days=rng.randint(0, 6)) for _ in range(500)) if d.weekday() < 5)
    if rng.random() < 0.5:                                 # plant a closure day inside the courier window
        cands = [dispatch + dt.timedelta(days=k) for k in (1, 2, 3) if (dispatch + dt.timedelta(days=k)).weekday() < 5]
        if cands:
            hols.add(rng.choice(cands))
    received = add_business_days(dispatch, 2, hols)
    nonrenew_timely = (end - received).days >= nonrenew
    email_ok = P["email_ok_all"]
    assign_consent = acquirer in comp_list

    # ------------------------------------------------------------ documents
    hol_txt = "; ".join(long_date(h) for h in sorted(hols))
    term_sheet = _term_sheet(rng, prov, cust, msa_date, base_fee, P, competitors)
    msa = _msa(P, prov, cust, p_state, c_state, msa_date, city, hol_txt, competitors, signers, esc)
    of = _order_form(P, prov, cust, msa_date, start, term_months, base_fee, ramp, ramp_pct, ramp_months, signers)
    dpa = _dpa(P, prov, cust, msa_date, signers)
    am1 = _amendment1(A1, P, prov, cust, msa_date, a1_date, signers)
    am2 = _amendment2(A2, a2_kind, prov, cust, msa_date, a2_date, signers)
    docs = [term_sheet, msa, of, dpa, am1, am2]
    if size == "long":
        from .legal_docs import _msa_long_exhibits
        docs.insert(4, "EXHIBITS TO THE MASTER SERVICES AGREEMENT\n\n" + _msa_long_exhibits())
    text = "\n\n\n".join(docs)

    fmt = {"fee_date": long_date(fee_date), "event_date": long_date(event_date),
           "disc": f"{disc:%H:%M} on {long_date(disc.date())}", "notif": f"{notif:%H:%M} on {long_date(notif.date())}",
           "invoice_date": long_date(invoice_date), "tfc_notice": long_date(tfc_notice), "tfc_eff": long_date(tfc_eff),
           "dispatch": wd(dispatch), "acquirer": acquirer}
    questions = [(k, t, d.format(**fmt)) for k, t, d in QUESTIONS]
    answers = {
        "initial_term_end_date": iso(end),
        "monthly_fee_for_month": float(fee(fee_m)),
        "liability_cap_general_usd": float(gen_cap),
        "liability_cap_data_protection": dp_cap if isinstance(dp_cap, str) else float(dp_cap),
        "liability_cap_ip_indemnity": ip_cap if isinstance(ip_cap, str) else float(ip_cap),
        "breach_notification_hours": hours,
        "breach_hours_controlling_document": controller,
        "breach_notice_timely": breach_timely,
        "payment_due_date": iso(due),
        "termination_for_convenience_fee": tfc_fee if isinstance(tfc_fee, str) else float(tfc_fee),
        "courier_notice_deemed_received": iso(received),
        "nonrenewal_notice_timely": nonrenew_timely,
        "email_nonrenewal_effective": email_ok,
        "assignment_consent_required": assign_consent,
        "governing_law_state": law or "NOT_STATED",
        "subprocessor_objection_days": subproc,
    }
    cats = dict(CATEGORIES)
    for k, field in (("governing_law_state", "law"), ("subprocessor_objection_days", "subproc")):
        if field in A1:
            cats[k] = "not_stated" if answers[k] == "NOT_STATED" else "amended"
        elif field in A2["keys"]:
            cats[k] = "unexecuted_trap"
        else:
            cats[k] = "extraction"
    if acquirer_status == "PROPOSED_A2":
        cats["assignment_consent_required"] = "unexecuted_trap"
    elif acquirer_status == "ADDED_A1":
        cats["assignment_consent_required"] = "amended"
    return {
        "doc_id": f"bundle-{seed}",
        "family": "bundle",
        "title": "Commercial deal bundle",
        "text": text,
        "questions": questions,
        "answers": answers,
        "categories": cats,
        "meta": {"precedence": P["prec"], "amendment": {"status": "executed", "changes": sorted(A1)},
                 "amendment2": {"status": a2_kind, "changes": A2["keys"]}, "ramp": ramp,
                 "cap_window_months": len(window), "floor_applies": gen_cap == Decimal(cap_floor),
                 "acquirer": acquirer_status, "errors": []},
    }


def _term_sheet(rng, prov, cust, msa_date, base_fee, P, competitors) -> str:
    ts_date = msa_date - dt.timedelta(days=rng.randint(30, 90))
    fake_fee = base_fee + Decimal(rng.choice([-2000, -1500, 1500, 2500]))
    return (
        "NON-BINDING TERM SHEET\n\n"
        f"Date: {long_date(ts_date)}\nParties: {prov} (\"Provider\") and {cust} (\"Customer\")\n\n"
        "This term sheet summarizes proposed terms for discussion only. It is not an offer and creates no legal "
        "obligation. Any agreement will be set out only in definitive written agreements signed by both parties.\n\n"
        f"1. Services: managed platform services, with a committed term of {words(24)} (24) months.\n"
        f"2. Monthly Fee: {usd(fake_fee)} per month, fixed for the committed term.\n"
        f"3. Payment: net {words(P['pay_msa'] + 15)} ({P['pay_msa'] + 15}) days from invoice.\n"
        f"4. Liability: each party's liability capped at the fees paid in the preceding twelve (12) months, with no floor.\n"
        f"5. Security incidents: notice within {words(P['h_msa'] + 24)} ({P['h_msa'] + 24}) hours.\n"
        f"6. Governing law: {rng.choice([s for s in STATES if s != P['law']])}.\n"
        "7. Exclusivity: none."
    )


def _msa(P, prov, cust, p_state, c_state, msa_date, city, hol_txt, competitors, signers, esc) -> str:
    prec = {
        "DPA_FIRST": ("In the event of any conflict or inconsistency among the documents forming this Agreement, the "
                      "following order of precedence applies: (a) the DPA, solely with respect to the processing and "
                      "security of Personal Data (including Security Incidents); (b) the applicable Order Form; (c) the "
                      "body of this Agreement; and (d) any other exhibit or schedule. This order applies even if an Order "
                      "Form states that it prevails over, or modifies, the DPA."),
        "OF_EXPRESS_ONLY": ("In the event of any conflict or inconsistency among the documents forming this Agreement, the "
                            "following order of precedence applies: (a) the applicable Order Form, but only to the extent "
                            "that the Order Form expressly identifies, by section number, the provision of this Agreement "
                            "or of the DPA that it modifies; (b) the DPA; (c) the body of this Agreement; and (d) any other "
                            "exhibit or schedule. A provision of an Order Form that does not expressly identify the section "
                            "it modifies does not prevail over the DPA or the body of this Agreement."),
        "MSA_FIRST": ("In the event of any conflict or inconsistency among the documents forming this Agreement, the "
                      "following order of precedence applies: (a) the body of this Agreement; (b) the DPA; (c) the "
                      "applicable Order Form; and (d) any other exhibit or schedule. No Order Form may modify the body of "
                      "this Agreement or the DPA, regardless of any statement to the contrary in the Order Form."),
    }[P["prec"]] + (" Where two documents set different periods, amounts or deadlines for the same obligation, they "
                    "conflict, and the period, amount or deadline in the higher-ranking document applies.")
    tfc = {
        "LOCKIN": (f"5.2 Termination for Convenience. Customer may terminate this Agreement for convenience upon at least "
                   f"{words(P['tfc_days'])} ({P['tfc_days']}) days' prior written notice to Provider, provided that the "
                   f"termination may not take effect earlier than the date that is {words(P['tfc_lock'])} ({P['tfc_lock']}) "
                   "months after the Service Start Date. Upon any such termination, Customer shall pay Provider a termination fee "
                   f"equal to {words(P['tfc_pct'])} percent ({P['tfc_pct']}%) of the Monthly Fees that would have been "
                   "payable for the remainder of the Initial Term after the effective date of termination (including the "
                   "month in which termination takes effect), calculated at the Monthly Fee in effect on the effective "
                   "date of termination."),
        "NONE": ("5.2 No Termination for Convenience. Neither Party may terminate this Agreement or any Order Form for "
                 "convenience. The Fees reflect Customer's commitment to the full Initial Term."),
    }[P["tfc"]]
    dp = {
        "MULT": (f"10.3 Data Protection Claims. For claims arising from a breach of Article 7 or of the DPA (\"Data "
                 f"Protection Claims\"), Provider's aggregate liability shall not exceed {words(P['dp_mult'])} ({P['dp_mult']}) "
                 "times the amount determined under Section 10.2 for the relevant claim, in lieu of the limit in Section 10.2."),
        "FIXED": ("10.3 Data Protection Claims. For claims arising from a breach of Article 7 or of the DPA (\"Data "
                  f"Protection Claims\"), Provider's aggregate liability shall not exceed {money(P['dp_fixed'])}, in lieu "
                  "of the limit in Section 10.2."),
        "UNCAPPED": ("10.3 Data Protection Claims. Claims arising from a breach of Article 7 or of the DPA (\"Data "
                     "Protection Claims\") are not subject to any limitation of liability under this Article 10."),
    }[P["dp"]]
    ip = {
        "UNCAPPED": ("10.4 Exclusions. The limitations in Sections 10.1 and 10.2 do not apply to (a) a Party's obligations "
                     "under Article 9 (Indemnification); (b) a Party's gross negligence, fraud or willful misconduct; or (c) "
                     "a breach of Article 6 (Confidentiality) that does not involve Personal Data."),
        "MULT": ("10.4 Exclusions and Indemnity Limit. The limitations in Sections 10.1 and 10.2 do not apply to a Party's "
                 "gross negligence, fraud or willful misconduct, or to a breach of Article 6 (Confidentiality) that does not "
                 "involve Personal Data. Provider's aggregate liability under Section 9.1 shall not exceed three (3) times "
                 "the amount determined under Section 10.2 for the relevant claim."),
    }[P["ip"]]
    notices = (
        "12.1 Notices. All notices under this Agreement must be in writing and delivered (a) by hand, effective on "
        "delivery; (b) by nationally recognized overnight courier, deemed received on the second (2nd) Business Day after "
        "the day of dispatch; or (c) by email to the addresses below, effective when sent"
        + (", for all notices under this Agreement." if P["email_ok_all"] else
           ", except that notices of breach, termination or non-renewal are not effective if given by email and must be "
           "delivered by hand or courier.")
    )
    mult_txt = {1: "one (1) times", 1.5: "one and one-half (1.5) times", 2: "two (2) times"}[P["cap_mult"]]
    comp_txt = "; ".join(c.rstrip(".") for c in competitors)
    arts = [
        f"MASTER SERVICES AGREEMENT\n\nThis Master Services Agreement (this \"Agreement\") is entered into as of "
        f"{long_date(msa_date)} (the \"Effective Date\") by and between {prov}, a {p_state} corporation (\"Provider\"), "
        f"and {cust}, a {c_state} entity (\"Customer\"). Provider and Customer are each a \"Party\".",
        "ARTICLE 1. DEFINITIONS",
        "1.1 \"Affiliate\" means any entity that directly or indirectly controls, is controlled by, or is under common "
        "control with a Party, where \"control\" means ownership of more than fifty percent (50%) of the voting interests.",
        f"1.2 \"Business Day\" means any day other than a Saturday, a Sunday, or one of the following dates: {hol_txt}.",
        "1.3 \"Competitor\" means an entity listed in Schedule 2, as Schedule 2 may be amended in accordance with Section 14.2.",
        "1.4 \"Customer Data\" means all data submitted to the Services by or on behalf of Customer.",
        "1.5 \"DPA\" means the Data Protection Addendum entered into by the Parties in connection with this Agreement.",
        "1.6 \"Fees\" means all amounts payable by Customer under an Order Form, including the Monthly Fee.",
        "1.7 \"Monthly Fee\" means the recurring monthly fee for the Services stated in an Order Form, as adjusted under "
        "this Agreement.",
        "1.8 \"Order Form\" means an ordering document executed by both Parties that references this Agreement.",
        "1.9 \"Personal Data\" has the meaning given in the DPA.",
        "1.10 \"Security Incident\" has the meaning given in the DPA.",
        "1.11 \"Service Start Date\" means the date stated as such in the applicable Order Form.",
        "ARTICLE 2. STRUCTURE AND PRECEDENCE",
        "2.1 Structure. This Agreement consists of this body, each Order Form, the DPA and the schedules hereto.",
        "2.2 Order of Precedence. " + prec,
        "ARTICLE 3. FEES AND PAYMENT",
        "3.1 Fees. Customer shall pay the Fees set out in each Order Form. Provider invoices the Monthly Fee monthly in advance.",
        f"3.2 Payment Terms. Customer shall pay each undisputed invoice within {words(P['pay_msa'])} ({P['pay_msa']}) days "
        "after the invoice date.",
        f"3.3 Late Payment. Overdue amounts accrue interest at {pct_text(P['late'])} per month or the maximum lawful rate, "
        "whichever is less.",
        f"3.4 Annual Adjustment. On each anniversary of the Service Start Date, the Monthly Fee then in effect increases by "
        f"{words(esc)} percent ({esc}%), rounded to the nearest cent.",
        "3.5 Taxes. Fees exclude taxes, which Customer shall pay other than taxes on Provider's net income.",
        "ARTICLE 4. TERM AND RENEWAL",
        "4.1 Term. This Agreement begins on the Effective Date and continues until the expiration or termination of all "
        "Order Forms.",
        "4.2 Initial Term. The initial term of each Order Form begins on its Service Start Date and continues for the "
        "committed term stated in the Order Form (the \"Initial Term\").",
        "4.3 Renewal. At the end of the Initial Term and each renewal term, the Order Form renews automatically for a "
        "further twelve (12) months unless either Party's written notice of non-renewal is received by the other Party at "
        f"least {words(P['nonrenew'])} ({P['nonrenew']}) days before the end of the then-current term.",
        "ARTICLE 5. TERMINATION",
        "5.1 Termination for Cause. Either Party may terminate this Agreement if the other Party materially breaches it and "
        "fails to cure the breach within thirty (30) days after written notice.",
        tfc,
        "5.3 Effect of Termination. Upon termination, Customer shall pay all Fees accrued through the effective date of "
        "termination, and each Party shall return or destroy the other Party's Confidential Information.",
        "ARTICLE 6. CONFIDENTIALITY",
        "6.1 Definition. \"Confidential Information\" means non-public information disclosed by a Party that is marked or "
        "would reasonably be understood to be confidential.",
        "6.2 Obligations. The receiving Party shall use Confidential Information only to perform this Agreement and shall "
        "protect it with at least reasonable care.",
        f"6.3 Duration. The obligations in this Article 6 continue for {words(P['conf_years'])} ({P['conf_years']}) years "
        "after termination of this Agreement.",
        "ARTICLE 7. DATA PROTECTION AND SECURITY",
        "7.1 DPA. Each Party shall comply with the DPA with respect to Personal Data.",
        "7.2 Security Program. Provider shall maintain a written information security program with administrative, "
        "technical and physical safeguards appropriate to the risk.",
        f"7.3 Security Incidents. Provider shall notify Customer of any Security Incident within {words(P['h_msa'])} "
        f"({P['h_msa']}) hours after Provider becomes aware of it.",
        "ARTICLE 8. WARRANTIES AND SERVICE LEVELS",
        "8.1 Services Warranty. Provider warrants that the Services will perform materially in accordance with the "
        "documentation and will meet the service levels in the applicable Order Form.",
        "8.2 Disclaimer. Except as expressly stated, neither Party makes any warranty, express or implied.",
        "ARTICLE 9. INDEMNIFICATION",
        "9.1 By Provider. Provider shall defend Customer against any third-party claim alleging that the Services infringe "
        "or misappropriate that third party's intellectual property rights, and shall pay resulting damages and costs.",
        "9.2 By Customer. Customer shall defend Provider against any third-party claim arising from Customer Data or "
        "Customer's use of the Services in violation of this Agreement.",
        "9.3 Procedure. The indemnified Party shall give prompt notice of the claim and reasonable cooperation.",
        "ARTICLE 10. LIMITATION OF LIABILITY",
        "10.1 Exclusion of Damages. Neither Party is liable for indirect, incidental, special or consequential damages or "
        "lost profits.",
        f"10.2 General Cap. Except as provided in Sections 10.3 and 10.4, each Party's aggregate liability arising out of "
        f"or relating to this Agreement shall not exceed the greater of (a) {money(P['cap_floor'])} and (b) {mult_txt} the "
        "Fees paid or payable for the twelve (12) full calendar months immediately preceding the calendar month in which "
        "the event giving rise to the liability occurred.",
        dp,
        ip,
        "ARTICLE 11. ASSIGNMENT",
        "11.1 General. Neither Party may assign this Agreement without the prior written consent of the other Party, "
        "except as provided in Section 11.2.",
        "11.2 Successors. Either Party may assign this Agreement in its entirety, without consent, to a successor in a "
        "merger, acquisition or sale of all or substantially all of its assets, provided that the successor is not a "
        "Competitor of the other Party. Any attempted assignment in violation of this Article is void.",
        "ARTICLE 12. NOTICES",
        notices,
        f"12.2 Addresses. Notices to Provider: General Counsel, {prov}, {rng_addr(prov, city)}. Notices to Customer: "
        f"Legal Department, {cust}, {rng_addr(cust, city)}.",
        "ARTICLE 13. GOVERNING LAW AND VENUE",
        f"13.1 Governing Law. This Agreement is governed by the laws of the State of {P['law']}, without regard to its "
        "conflict-of-laws rules.",
        f"13.2 Venue. The state and federal courts located in {STATES[p_state]}, {p_state}, have exclusive jurisdiction "
        "over any dispute arising out of this Agreement.",
        "ARTICLE 14. GENERAL",
        "14.1 Entire Agreement. This Agreement, including each Order Form, the DPA and the schedules, is the entire "
        "agreement of the Parties on its subject matter and supersedes all prior proposals, term sheets, negotiations "
        "and understandings, whether written or oral.",
        "14.2 Amendment. No amendment of this Agreement, any Order Form, the DPA or any schedule is effective unless it is "
        "in writing and signed by authorized representatives of both Parties.",
        "14.3 Severability. If any provision is held unenforceable, the remaining provisions remain in effect.",
        "14.4 Force Majeure. Neither Party is liable for delay caused by events beyond its reasonable control, other than "
        "payment obligations.",
        "14.5 Counterparts. This Agreement may be executed in counterparts, including by electronic signature.",
        f"SCHEDULE 2 - COMPETITORS\n\n{comp_txt}.",
        _sig(prov, cust, (signers[0], "Chief Executive Officer"), (signers[1], "Chief Operating Officer"), msa_date),
    ]
    return "\n\n".join(arts)


def rng_addr(name: str, city: str) -> str:
    h = sum(map(ord, name))
    return f"{100 + h % 8800} {STREETS[h % len(STREETS)]}, {city}"


def _order_form(P, prov, cust, msa_date, start, term_months, base_fee, ramp, ramp_pct, ramp_months, signers) -> str:
    lines = [
        "ORDER FORM NO. 1",
        f"This Order Form No. 1 is entered into under the Master Services Agreement dated {long_date(msa_date)} between "
        f"{prov} (\"Provider\") and {cust} (\"Customer\") (the \"Agreement\").",
        f"1. Services: managed platform services, tier {['Standard', 'Professional', 'Enterprise'][int(base_fee) % 3]}.",
        f"2. Service Start Date: {long_date(start)}.",
        f"3. Committed Term: {words(term_months)} ({term_months}) months from the Service Start Date.",
        f"4. Monthly Fee: {usd(base_fee)}, subject to adjustment under the Agreement."
        + (f" Ramp: for the first {words(ramp_months)} ({ramp_months}) months after the Service Start Date, the Monthly "
           f"Fee is {words(ramp_pct)} percent ({ramp_pct}%) of the amount stated above." if ramp else ""),
        "5. Service Levels: 99.9% monthly availability, with service credits as described in the service-level exhibit.",
    ]
    n = 6
    if P["of_pay"] is not None:
        ref = "Notwithstanding Section 3.2 of the Agreement, " if P["of_pay_express"] else "Notwithstanding anything to the contrary, "
        lines.append(f"{n}. Payment Terms: {ref}Customer shall pay each invoice under this Order Form within "
                     f"{words(P['of_pay'])} ({P['of_pay']}) days after the invoice date.")
        n += 1
    if P["of_breach"] is not None:
        ref = ("This Section modifies Section 4.2 of the DPA and Section 7.3 of the Agreement: "
               if P["of_breach_express"] else "Notwithstanding anything in the Agreement or the DPA, ")
        lines.append(f"{n}. Security Incidents: {ref}Provider shall notify Customer of any Security Incident within "
                     f"{words(P['of_breach'])} ({P['of_breach']}) hours after becoming aware of it.")
        n += 1
    lines.append(f"{n}. All other terms are as set out in the Agreement.")
    lines.append(_sig(prov, cust, (signers[0], "Chief Executive Officer"), (signers[1], "Chief Operating Officer"), msa_date))
    return "\n\n".join(lines)


def _dpa(P, prov, cust, msa_date, signers) -> str:
    return "\n\n".join([
        "DATA PROTECTION ADDENDUM",
        f"This Data Protection Addendum (\"DPA\") is entered into as of {long_date(msa_date)} between {prov} (\"Provider\") "
        f"and {cust} (\"Customer\") and forms part of the Master Services Agreement between them (the \"Agreement\").",
        "1. Definitions. \"Personal Data\" means any information relating to an identified or identifiable natural person "
        "that Provider processes on behalf of Customer. \"Security Incident\" means a breach of security leading to the "
        "accidental or unlawful destruction, loss, alteration, unauthorized disclosure of, or access to, Personal Data.",
        "2. Processing. Provider shall process Personal Data only on Customer's documented instructions.",
        f"3. Sub-processors. Provider shall give Customer written notice of any new sub-processor. Customer may object on "
        f"reasonable data-protection grounds within {words(P['subproc'])} ({P['subproc']}) days after the notice.",
        f"4. Security Incidents.\n4.1 Provider shall maintain incident-response procedures.\n4.2 Provider shall notify "
        f"Customer of any Security Incident without undue delay and in any event within {words(P['h_dpa'])} ({P['h_dpa']}) "
        "hours after becoming aware of it.",
        "5. Audits. Customer may audit Provider's compliance with this DPA once in any twelve (12) month period on thirty "
        "(30) days' notice.",
        "6. Deletion. On termination, Provider shall delete Personal Data within thirty (30) days unless retention is "
        "required by law.",
        _sig(prov, cust, (signers[0], "Chief Executive Officer"), (signers[1], "Chief Operating Officer"), msa_date),
    ])


def _amendment1(A1, P, prov, cust, msa_date, a1_date, signers) -> str:
    items = []
    if "cap_mult" in A1:
        old = {1: "one (1) times", 1.5: "one and one-half (1.5) times", 2: "two (2) times"}[P["cap_mult"]]
        new = {1: "one (1) times", 1.5: "one and one-half (1.5) times", 2: "two (2) times", 3: "three (3) times"}[A1["cap_mult"]]
        items.append(f"In Section 10.2 of the Agreement, the words \"{old}\" are replaced with \"{new}\".")
    if "cap_floor" in A1:
        items.append(f"In Section 10.2 of the Agreement, the amount in clause (a) is replaced with {money(A1['cap_floor'])}.")
    if "law" in A1:
        if A1["law"] is None:
            items.append("Section 13.1 of the Agreement (Governing Law) is deleted in its entirety. Section 13.2 (Venue) "
                         "remains in effect.")
        else:
            items.append(f"Section 13.1 of the Agreement is amended by replacing \"State of {P['law']}\" with \"State of "
                         f"{A1['law']}\".")
    if "breach" in A1:
        items.append(f"Notwithstanding anything to the contrary in the Agreement, the DPA or any Order Form, Provider shall "
                     f"notify Customer of any Security Incident within {words(A1['breach'])} ({A1['breach']}) hours after "
                     "becoming aware of it, and Section 7.3 of the Agreement, Section 4.2 of the DPA and any Order Form are "
                     "amended accordingly.")
    if "subproc" in A1:
        items.append(f"In Section 3 of the DPA, the objection period is changed to {words(A1['subproc'])} ({A1['subproc']}) days.")
    if "payment" in A1:
        items.append(f"The payment terms in Section 3.2 of the Agreement and in Order Form No. 1 are each replaced so that "
                     f"Customer shall pay each undisputed invoice within {words(A1['payment'])} ({A1['payment']}) days "
                     "after the invoice date.")
    if "nonrenew" in A1:
        items.append(f"In Section 4.3 of the Agreement, the non-renewal notice period is changed to "
                     f"{words(A1['nonrenew'])} ({A1['nonrenew']}) days.")
    if A1.get("tfc_delete"):
        items.append("Section 5.2 of the Agreement (Termination for Convenience) is deleted in its entirety, and Customer "
                     "may not terminate the Agreement or any Order Form for convenience.")
    if "competitor" in A1:
        items.append(f"Schedule 2 (Competitors) is amended by adding: {A1['competitor']}.")
    items.append("Except as amended by this Amendment, the Agreement, the DPA and Order Form No. 1 remain in full force "
                 "and effect. If this Amendment conflicts with any of them, this Amendment controls.")
    body = "\n\n".join(f"{i}. {t}" for i, t in enumerate(items, 1))
    return (f"AMENDMENT NO. 1 TO MASTER SERVICES AGREEMENT\n\nThis Amendment No. 1 is entered into as of "
            f"{long_date(a1_date)} by {prov} (\"Provider\") and {cust} (\"Customer\") and amends the Master Services "
            f"Agreement dated {long_date(msa_date)}, including the DPA and Order Form No. 1 (together, the \"Agreement\").\n\n"
            + body + "\n\n"
            + _sig(prov, cust, (signers[2], "General Counsel"), (signers[3], "Vice President, Procurement"), a1_date))


def _amendment2(A2, kind, prov, cust, msa_date, a2_date, signers) -> str:
    items = []
    for k in A2["keys"]:
        if k == "law":
            items.append(f"Section 13.1 of the Agreement is amended so that the Agreement is governed by the laws of the "
                         f"State of {A2['law']}.")
        elif k == "subproc":
            items.append(f"In Section 3 of the DPA, the objection period is changed to {words(A2['subproc'])} ({A2['subproc']}) days.")
        elif k == "breach":
            items.append(f"Provider shall notify Customer of any Security Incident within {words(A2['breach'])} "
                         f"({A2['breach']}) hours, notwithstanding any other provision of the Agreement.")
        elif k == "nonrenew":
            items.append(f"In Section 4.3 of the Agreement, the non-renewal notice period is changed to "
                         f"{words(A2['nonrenew'])} ({A2['nonrenew']}) days.")
        elif k == "competitor":
            items.append(f"Schedule 2 (Competitors) is amended by adding: {A2['competitor']}.")
    items.append("Except as amended by this Amendment, the Agreement remains in full force and effect.")
    body = "\n\n".join(f"{i}. {t}" for i, t in enumerate(items, 1))
    head = "AMENDMENT NO. 2 TO MASTER SERVICES AGREEMENT"
    if kind == "DRAFT":
        head = "DRAFT - FOR DISCUSSION ONLY - NOT FOR SIGNATURE\n\n" + head
    sig = _sig(prov, cust, (signers[2], "General Counsel"), (signers[3], "Vice President, Procurement"), a2_date,
               left_signed=(kind == "ONE_SIGNATURE"), right_signed=False)
    return (f"{head}\n\nThis Amendment No. 2 is dated {long_date(a2_date)} and is between {prov} (\"Provider\") and "
            f"{cust} (\"Customer\"). It amends the Master Services Agreement dated {long_date(msa_date)} (the \"Agreement\").\n\n"
            + body + "\n\n" + sig)
