"""Expert legal review: a generated "deal room" whose answers need several documents, several rules and arithmetic.

Each deal room is fully determined by its seed. It contains:
  - two distractors: a non-binding term sheet and Customer's internal procurement summary (not part of the
    Agreement, and partly wrong);
  - the MSA, with definitions that change everyday meanings: Affiliate and Control (more than 50%, counted
    through controlled entities only), Business Day by recipient city, Contract Year, Fees before credits;
  - Order Form No. 1: platform fee, graduated usage bands, and a payment term that may or may not override the
    MSA under the precedence clause;
  - four amendments, out of order: No. 1 (valid), No. 2 (signed by someone whose title the MSA does not
    accept, so it has no effect), No. 3 (amends Amendment No. 1, effective from the next Contract Year), and
    No. 4 (effective only after a fee is paid in full);
  - schedules and records: CPI index values, competitors, holiday calendars for both cities, Customer's group
    structure, usage, invoices, uptime with credit claims, Expansion Fee payments, a claims register, and a
    correspondence log with UTC timestamps.

Questions apply all of this to facts: fees after a CPI escalation clamped to a floor and ceiling, usage under
graduated bands and an amended rate, which amendments are in effect on a date, General and Data Breach caps
from 12 months of invoices with aggregate erosion by earlier claims in the same Contract Year, carve-outs,
SLA credits with a claim window and a per-Contract-Year cap, deemed receipt (hand delivery after 5 p.m.
local time, courier on the 2nd Business Day, email not effective), cure periods, termination validity,
renewal deadlines, affiliate status through an ownership chart, assignment to an acquirer linked to a
competitor, and order of precedence.
"""
from __future__ import annotations

import datetime as dt
import random
from decimal import ROUND_HALF_UP, Decimal

from .legal_bundle import add_business_days, add_months, iso, r2
from .legal_docs import CITIES, COMPANIES, PEOPLE, STATES, STREETS, long_date

D2 = Decimal("0.01")
COMPETITORS = ["Vantor Systems, Inc.", "Glasswing Software LLC", "Ironbark Cloud Corp.", "Meridian Stack, Inc.",
               "Pinecrest Platforms LLC", "Halcyon Ops Corp.", "Tidewater Digital, Inc.", "Oakmont Data LLC"]
ACQUIRERS = ["Brookhaven Partners Holdings, Inc.", "Sterling Ash Group LLC", "Kingsway Acquisition Corp.",
             "Larchmont Industries, Inc.", "Northgate Capital Corp.", "Redfern Holdings LLC"]
GROUP_WORDS = ["Holdings", "Ventures", "Labs", "Services", "Europe", "Logistics", "Analytics", "Capital", "Retail",
               "Health", "Payments", "Robotics"]
VALID_TITLES = ["Vice President, Legal", "Senior Vice President, Operations", "Chief Financial Officer",
                "Executive Vice President", "President", "Chief Operating Officer", "Vice President, Finance"]
INVALID_TITLES = ["Director of Procurement", "Senior Contracts Manager", "Head of Vendor Management",
                  "Associate General Counsel", "Senior Account Executive"]
OFFSETS = ["-08:00", "-07:00", "-06:00", "-05:00"]
NUM_WORDS = {1: "one", 1.5: "one and one-half", 2: "two", 2.5: "two and one-half", 3: "three", 4: "four", 5: "five"}


def usd(x) -> str:
    return f"${Decimal(x):,.2f}"


def ym(d: dt.date) -> tuple:
    return (d.year, d.month)


def ym_add(t: tuple, n: int) -> tuple:
    y, m = divmod(t[0] * 12 + t[1] - 1 + n, 12)
    return (y, m + 1)


def ym_name(t: tuple) -> str:
    return dt.date(t[0], t[1], 1).strftime("%B %Y")


def last_day(t: tuple) -> dt.date:
    return dt.date(*ym_add(t, 1), 1) - dt.timedelta(days=1)


def _observed(d: dt.date) -> dt.date:
    return d - dt.timedelta(days=1) if d.weekday() == 5 else d + dt.timedelta(days=1) if d.weekday() == 6 else d


def _nth_weekday(y, m, wd_, n):
    d = dt.date(y, m, 1)
    d += dt.timedelta(days=(wd_ - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def _last_weekday(y, m, wd_):
    d = last_day((y, m))
    return d - dt.timedelta(days=(d.weekday() - wd_) % 7)


def holidays_for(years, extra_sets: bool) -> set:
    out = set()
    for y in years:
        out |= {_observed(dt.date(y, 1, 1)), _last_weekday(y, 5, 0), _observed(dt.date(y, 7, 4)),
                _nth_weekday(y, 9, 0, 1), _nth_weekday(y, 11, 3, 4), _nth_weekday(y, 11, 3, 4) + dt.timedelta(days=1),
                _observed(dt.date(y, 12, 25))}
        if extra_sets:
            out |= {_nth_weekday(y, 1, 0, 3), _nth_weekday(y, 2, 0, 3), _nth_weekday(y, 10, 0, 2)}
    return out


def is_bd(d: dt.date, hol: set) -> bool:
    return d.weekday() < 5 and d not in hol


def next_bd(d: dt.date, hol: set) -> dt.date:
    d += dt.timedelta(days=1)
    while not is_bd(d, hol):
        d += dt.timedelta(days=1)
    return d


def parse_off(off: str) -> dt.timedelta:
    sign = -1 if off[0] == "-" else 1
    h, m = off[1:].split(":")
    return sign * dt.timedelta(hours=int(h), minutes=int(m))


def hand_receipt(utc: dt.datetime, off: str, hol: set) -> dt.date:
    local = utc + parse_off(off)
    if is_bd(local.date(), hol) and local.time() < dt.time(17, 0):
        return local.date()
    return next_bd(local.date(), hol)


def controls(owner: dict) -> dict:
    """owner[(holder, held)] = pct. Returns {entity: set of entities it Controls} per the MSA definition."""
    ents = {a for a, _ in owner} | {b for _, b in owner}
    ctl = {e: set() for e in ents}
    changed = True
    while changed:
        changed = False
        for x in ents:
            for y in ents:
                if y == x or y in ctl[x]:
                    continue
                pct = owner.get((x, y), 0) + sum(owner.get((z, y), 0) for z in ctl[x] if z != y)
                if pct > 50:
                    ctl[x].add(y)
                    changed = True
    return ctl


def is_affiliate(a: str, b: str, ctl: dict) -> bool:
    if b in ctl.get(a, ()) or a in ctl.get(b, ()):
        return True
    return any(a in s and b in s for w, s in ctl.items() if w not in (a, b))


QUESTION_CATS = {
    "platform_fee_contract_year_2_monthly": "calculation",
    "platform_fee_contract_year_3_monthly": "calculation",
    "usage_fees_for_month": "calculation",
    "amendments_in_effect_on_date": "amendments",
    "amendment_4_effective_date": "amendments",
    "nonrenewal_notice_period_days": "amendments",
    "general_cap_for_incident_usd": "liability",
    "data_breach_cap_for_incident_usd": "liability",
    "recoverable_general_claim_usd": "liability",
    "recoverable_data_breach_claim_usd": "liability",
    "recoverable_confidentiality_claim_usd": "liability",
    "total_service_credits_usd": "sla",
    "breach_notice_deemed_received": "notices",
    "cure_period_end_date": "notices",
    "termination_for_cause_valid": "notices",
    "nonrenewal_notice_deemed_received": "notices",
    "nonrenewal_notice_timely": "term",
    "entity_a_is_affiliate": "corporate",
    "entity_b_is_affiliate": "corporate",
    "assignment_requires_consent": "corporate",
    "payment_due_days": "precedence",
}


def generate_dealroom(seed: int, size: str = "standard") -> dict:
    rng = random.Random(f"dealroom-{seed}")
    for _ in range(400):
        doc = _try(rng, seed, size)
        if doc:
            return doc
    raise RuntimeError("dealroom generator failed")


def _try(rng, seed, size):  # noqa: C901 - one linear story
    prov, cust = rng.sample([c for c in COMPANIES if "Health" not in c], 2)
    cust_short = cust.split(",")[0].split(" ")[0]
    p_state, c_state = rng.sample(sorted(STATES), 2)
    p_city, c_city = rng.sample(CITIES, 2)
    p_off, c_off = rng.sample(OFFSETS, 2)
    people = rng.sample(PEOPLE, 10)

    # ------------------------------------------------------------ dates and term
    E = dt.date(rng.choice([2025, 2026]), rng.randint(1, 10), rng.randint(1, 28))
    S1 = dt.date(*ym_add(ym(E), 1), 1)
    term_end = add_months(S1, 36) - dt.timedelta(days=1)
    cy_start = [add_months(S1, 12 * i) for i in range(5)]       # cy_start[n-1] = start of Contract Year n

    def cy_of(d: dt.date) -> int:
        return max(i + 1 for i, s in enumerate(cy_start) if d >= s)

    years = range(S1.year - 1, S1.year + 5)
    hol_p = holidays_for(years, rng.random() < 0.5)
    hol_c = holidays_for(years, rng.random() < 0.5)

    # ------------------------------------------------------------ CPI and platform fee
    floor_pct, ceil_pct = rng.choice([(Decimal("2.00"), Decimal("4.50")), (Decimal("2.50"), Decimal("5.00")),
                                      (Decimal("3.00"), Decimal("4.00")), (Decimal("1.50"), Decimal("3.50"))])
    first_m = ym_add(ym(S1), -18)
    n_cpi = 18 + 26
    idx = [Decimal(rng.randint(298000, 331000)) / 1000]
    targets = [rng.choice(["below", "inside", "above"]) for _ in range(4)]
    for i in range(1, n_cpi):
        seg = targets[min(3, i // 12)]
        g = {"below": rng.uniform(0.2, float(floor_pct) - 0.4), "inside": rng.uniform(float(floor_pct) + 0.3, float(ceil_pct) - 0.3),
             "above": rng.uniform(float(ceil_pct) + 0.4, float(ceil_pct) + 3.0)}[seg]
        step = Decimal(str(round(g / 12 + rng.uniform(-0.04, 0.04), 4)))
        idx.append((idx[-1] * (1 + step / 100)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
    cpi = {ym_add(first_m, i): idx[i] for i in range(n_cpi)}

    def cpi_change(n):  # Contract Year n >= 2
        m_new = ym_add(ym(cy_start[n - 1]), -3)
        m_old = ym_add(m_new, -12)
        pct = ((cpi[m_new] / cpi[m_old] - 1) * 100).quantize(D2, rounding=ROUND_HALF_UP)
        return pct, min(ceil_pct, max(floor_pct, pct)), m_new, m_old
    P = {1: Decimal(rng.randrange(18000, 64000, 50))}
    chg = {}
    for n in (2, 3):
        raw, applied, mn, mo = cpi_change(n)
        unrounded = (cpi[mn] / cpi[mo] - 1) * 10000          # percent x 100
        if abs(unrounded % 1 - Decimal("0.5")) < Decimal("0.02") or raw in (floor_pct, ceil_pct):
            return None
        chg[n] = (raw, applied, mn, mo)
        P[n] = r2(P[n - 1] * (1 + applied / 100))

    # ------------------------------------------------------------ usage bands
    included = rng.choice([1_000_000, 2_000_000, 500_000])
    b2_top = rng.choice([5_000_000, 6_000_000, 8_000_000])
    b3_top = rng.choice([15_000_000, 20_000_000, 25_000_000])
    rates = {2: Decimal(rng.choice(["0.80", "0.75", "0.90", "0.85"])), 3: Decimal(rng.choice(["0.55", "0.50", "0.60"])),
             4: Decimal(rng.choice(["0.30", "0.25", "0.35"]))}
    a4_rate = rates[2] - Decimal(rng.choice(["0.10", "0.15", "0.20"]))

    def usage_fee(calls: int, r2_rate: Decimal) -> Decimal:
        bands = [(included, b2_top, r2_rate), (b2_top, b3_top, rates[3]), (b3_top, 10 ** 12, rates[4])]
        tot = Decimal(0)
        for lo, hi, rate in bands:
            if calls > lo:
                tot += Decimal(min(calls, hi) - lo) * rate / 1000
        return r2(tot)

    # ------------------------------------------------------------ amendments
    a1_date = add_months(S1, rng.randint(2, 9)) + dt.timedelta(days=rng.randint(0, 25))
    m0 = rng.choice([Decimal(1), Decimal("1.5")])
    m1 = m0 + rng.choice([Decimal("0.5"), Decimal(1)])
    m3 = rng.choice([x for x in (Decimal(1), Decimal("1.5"), Decimal(2), Decimal("2.5"), Decimal(3)) if x not in (m0, m1)])
    a3_date = add_months(a1_date, rng.randint(4, 12)) + dt.timedelta(days=rng.randint(0, 20))
    a3_eff = next(s for s in cy_start if s > a3_date)
    notice0 = rng.choice([60, 90])
    notice1 = rng.choice([x for x in (75, 90, 120) if x != notice0])
    a4_notice = rng.random() < 0.5
    notice4 = rng.choice([x for x in (60, 75, 90, 120) if x not in (notice0, notice1)])
    dbm = rng.choice([2, 3])
    a2_date = add_months(a1_date, rng.randint(1, 5)) + dt.timedelta(days=rng.randint(0, 20))
    a2_bad_side = rng.choice(["Customer", "Provider"])
    a4_date = add_months(S1, rng.randint(10, 20)) + dt.timedelta(days=rng.randint(0, 20))
    exp_fee = Decimal(rng.randrange(20000, 90000, 500))
    a4_paid = rng.random() < 0.75
    pay1 = r2(exp_fee * Decimal(rng.choice(["0.4", "0.5", "0.6"])))
    pay1_date = a4_date + dt.timedelta(days=rng.randint(5, 25))
    pay2_date = pay1_date + dt.timedelta(days=rng.randint(10, 60))
    pay2 = exp_fee - pay1 if a4_paid else r2((exp_fee - pay1) * Decimal("0.5"))
    a4_eff = dt.date(*ym_add(ym(pay2_date), 1), 1) if a4_paid else None

    m_eff = lambda d: (m3 if d >= a3_eff else m1 if d >= a1_date else m0)  # noqa: E731

    def notice_eff(d):
        n = notice0
        if d >= a1_date:
            n = notice1
        if a4_notice and a4_eff and d >= a4_eff:
            n = notice4
        return n

    def r2_rate_for(t: tuple) -> Decimal:
        return a4_rate if a4_eff and dt.date(*t, 1) >= a4_eff else rates[2]

    # ------------------------------------------------------------ records window
    n_ledger = rng.randint(25, 30)
    ledger_months = [ym_add(ym(S1), i) for i in range(n_ledger)]
    record_date = last_day(ledger_months[-1]) + dt.timedelta(days=rng.randint(5, 20))
    if not (a1_date < a3_date < record_date and a4_date < record_date):
        return None
    calls = {}
    c = rng.randint(2_000_000, 9_000_000)
    for t in ledger_months:
        c = max(600_000, int(c * rng.uniform(0.85, 1.25)))
        calls[t] = c
    pf = lambda t: P[cy_of(dt.date(*t, 1))]  # noqa: E731
    ledger = {t: pf(t) + usage_fee(calls[t], r2_rate_for(t)) for t in ledger_months}

    # usage-fee question month: after A4 effectiveness if paid (tests the amended rate), else any month
    uq_pool = [t for t in ledger_months if calls[t] > b2_top]
    if a4_eff:
        later = [t for t in uq_pool if dt.date(*t, 1) >= a4_eff]
        if not later:
            return None
        uq = rng.choice(later)
    else:
        uq = rng.choice(uq_pool) if uq_pool else None
    if uq is None:
        return None

    # ------------------------------------------------------------ liability incident and claims
    inc_m = rng.choice([t for t in ledger_months[12:] if t != ledger_months[-1]])
    inc_date = dt.date(*inc_m, rng.randint(1, 28))
    prev12 = [ym_add(inc_m, -i) for i in range(1, 13)]
    fees12 = sum(ledger[t] for t in prev12)
    mult = m_eff(inc_date)
    cap_floor = Decimal(rng.choice([250000, 500000, 750000, 1000000, 1500000]))
    general_cap = max(cap_floor, r2(mult * fees12))
    if abs(cap_floor - r2(mult * fees12)) < Decimal(20000):
        return None
    db_cap = general_cap * dbm
    inc_cy = cy_of(inc_date)
    prior_gen_same = r2(general_cap * Decimal(rng.choice(["0.2", "0.35", "0.5", "0.7"])))
    prior_db_same = r2(db_cap * Decimal(rng.choice(["0.1", "0.25", "0.4"])))
    prior_other_cy = r2(general_cap * Decimal(rng.choice(["0.3", "0.6"])))
    d_gen = r2((general_cap - prior_gen_same) * Decimal(rng.choice(["0.55", "0.85", "1.2", "1.6"])) + rng.randint(1000, 9000))
    d_db = r2((db_cap - prior_db_same) * Decimal(rng.choice(["0.6", "0.9", "1.3", "1.8"])) + rng.randint(1000, 9000))
    d_conf = r2(general_cap * Decimal(rng.choice(["1.4", "2.2", "3.1"])))
    rec_gen = max(Decimal(0), min(d_gen, general_cap - prior_gen_same))
    rec_db = max(Decimal(0), min(d_db, db_cap - prior_db_same))
    prev_cy_start = cy_start[inc_cy - 2]
    other_cy_date = prev_cy_start + dt.timedelta(days=rng.randint(20, 300))
    same_cy_d1 = cy_start[inc_cy - 1] + dt.timedelta(days=rng.randint(0, max(1, (inc_date - cy_start[inc_cy - 1]).days)))
    same_cy_d2 = cy_start[inc_cy - 1] + dt.timedelta(days=rng.randint(0, max(1, (inc_date - cy_start[inc_cy - 1]).days)))
    if other_cy_date >= cy_start[inc_cy - 1] or same_cy_d1 > inc_date or same_cy_d2 > inc_date:
        return None

    # ------------------------------------------------------------ SLA window spanning the CY1/CY2 boundary
    sla_start = ym_add(ym(cy_start[1]), -rng.randint(2, 4))
    sla_months = [ym_add(sla_start, i) for i in range(6)]
    tiers = [(Decimal("99.9"), 0), (Decimal("99.5"), 5), (Decimal("99.0"), 10), (Decimal("0"), 25)]
    uptime, claims, credits = {}, {}, {}
    for t in sla_months:
        u = Decimal(rng.choice(["99.95", "99.92", "99.90", "99.71", "99.50", "99.38", "99.12", "99.00", "98.74", "97.90", "99.97"]))
        uptime[t] = u
        pctc = next(p for lo, p in tiers if u >= lo)
        on_time = rng.random() < 0.7
        if pctc:
            claims[t] = last_day(t) + dt.timedelta(days=rng.randint(3, 29) if on_time else rng.randint(31, 45))
        credits[t] = r2(pf(t) * pctc / 100) if pctc and on_time else Decimal(0)
    by_cy = {}
    for t in sla_months:
        by_cy.setdefault(cy_of(dt.date(*t, 1)), []).append(credits[t])
    credit_cap_pct = Decimal(rng.choice([10, 15, 20, 30]))
    total_credits = sum(min(sum(v), r2(P[n] * credit_cap_pct / 100)) for n, v in by_cy.items())
    if sum(1 for t in sla_months if claims.get(t)) < 3:
        return None

    # ------------------------------------------------------------ non-renewal
    nr_method = rng.choices(["courier", "email"], [0.82, 0.18])[0]
    deadline_guess = term_end - dt.timedelta(days=notice_eff(term_end - dt.timedelta(days=135)))
    nr_day = deadline_guess + dt.timedelta(days=rng.randint(-8, 3))
    nr_recv = add_business_days(nr_day, 2, hol_p) if nr_method == "courier" else None
    if any(abs((x - nr_day).days) <= 10 for x in (a1_date, a3_eff, a4_eff or dt.date(1900, 1, 1))):
        return None
    period = notice_eff(nr_day)
    nr_timely = bool(nr_recv) and nr_recv <= term_end - dt.timedelta(days=period)
    if nr_day <= record_date:
        return None

    # ------------------------------------------------------------ notices: breach, cure, termination
    b_method = rng.choices(["courier", "hand", "email"], [0.4, 0.42, 0.18])[0]
    b_day = nr_day + dt.timedelta(days=rng.randint(2, 6))
    b_utc = None
    if b_method == "hand":
        local = dt.datetime.combine(b_day, dt.time(rng.choice([15, 16, 17, 18]), rng.choice([10, 25, 40, 55])))
        b_utc = local - parse_off(p_off)
        b_recv = hand_receipt(b_utc, p_off, hol_p)
    elif b_method == "courier":
        if rng.random() < 0.5:   # plant a closure inside the two-Business-Day window
            planted = add_business_days(b_day, 1, hol_p)
            if nr_recv and planted <= nr_recv:
                return None      # would silently change the earlier non-renewal receipt date
            hol_p.add(planted)
        b_recv = add_business_days(b_day, 2, hol_p)
    else:
        b_recv = None
    if b_recv:
        raw_end = b_recv + dt.timedelta(days=30)
        if rng.random() < 0.4 and is_bd(raw_end, hol_p):
            hol_p.add(raw_end)   # the 30th day becomes a closure day
        cure_end = raw_end if is_bd(raw_end, hol_p) else next_bd(raw_end, hol_p)
    else:
        cure_end = None
    anchor = cure_end or (b_day + dt.timedelta(days=33))
    cure_kind = rng.choices(["before", "after", "never"], [0.4, 0.4, 0.2])[0]
    cure_date = {"before": anchor - dt.timedelta(days=rng.randint(2, 12)), "after": anchor + dt.timedelta(days=rng.randint(3, 15)),
                 "never": None}[cure_kind]
    t_kind = rng.choices(["after", "premature"], [0.7, 0.3])[0]
    t_local_day = anchor + dt.timedelta(days=rng.randint(1, 6)) if t_kind == "after" else anchor - dt.timedelta(days=rng.randint(1, 4))
    t_local = dt.datetime.combine(t_local_day, dt.time(rng.choice([10, 14, 16, 17, 18]), rng.choice([5, 35, 50])))
    t_utc = t_local - parse_off(p_off)
    t_recv = hand_receipt(t_utc, p_off, hol_p)
    if cure_date and cure_date >= t_local_day:
        cure_kind = "after_termination"
    if cure_end and (t_recv == cure_end or (cure_date and cure_date == cure_end)):
        return None
    term_valid = bool(cure_end) and (cure_date is None or cure_date > cure_end) and t_recv > cure_end
    final_date = max([t_recv] + ([cure_date] if cure_date else [])) + dt.timedelta(days=rng.randint(3, 10))
    if final_date >= term_end:
        return None

    # ------------------------------------------------------------ group structure and assignment
    hold = f"{cust_short} Group Holdings, Inc."
    words = rng.sample(GROUP_WORDS, 6)
    ents = [f"{cust_short} {w} {rng.choice(['LLC', 'Inc.', 'Ltd.'])}" for w in words]
    sub1, sub2, x_ind, x_minor, sister, sister2 = ents
    own = {}
    own[(hold, cust)] = rng.choice([55, 62, 70, 80, 100])
    own[(cust, sub1)] = rng.choice([51, 60, 75, 100])
    own[(cust, sub2)] = rng.choice([40, 45, 50])
    own[(cust, x_ind)] = rng.choice([20, 25, 30, 35])
    own[(sub1, x_ind)] = rng.choice([18, 22, 26, 31])
    own[(cust, x_minor)] = rng.choice([22, 30, 35])
    own[(sub2, x_minor)] = rng.choice([20, 25, 30])
    own[(hold, sister)] = rng.choice([50, 51, 65, 49])
    own[(hold, sister2)] = rng.choice([30, 40])
    own[(sub1, sister2)] = rng.choice([12, 15, 25])
    ctl = controls(own)
    cand = [sub2, x_ind, x_minor, sister, sister2]
    ea, eb = rng.sample(cand, 2)
    aff_a, aff_b = is_affiliate(cust, ea, ctl), is_affiliate(cust, eb, ctl)
    competitors = rng.sample(COMPETITORS, 4)
    acq = rng.choice(ACQUIRERS)
    acq_kind = rng.choice(["controlled_by_comp", "minority_comp", "controls_comp", "unrelated"])
    comp_link = rng.choice(competitors)
    acq_txt = {
        "controlled_by_comp": f"{comp_link} owns {rng.choice([55, 62, 75])}% of the voting interests of {acq}.",
        "minority_comp": f"{comp_link} owns {rng.choice([35, 45, 50])}% of the voting interests of {acq}; no other shareholder holds more than 10%.",
        "controls_comp": f"{acq} owns {rng.choice([60, 80, 100])}% of the voting interests of {comp_link}.",
        "unrelated": f"{acq} is a privately held company; none of its shareholders is listed in Schedule 3, and it holds no interest in any company listed there.",
    }[acq_kind]
    consent_needed = acq_kind in ("controlled_by_comp", "controls_comp")

    # ------------------------------------------------------------ payment terms and precedence
    of_express = rng.random() < 0.5
    pay_days = 45 if of_express else 30

    # ------------------------------------------------------------ amendments-in-effect question
    q_date = record_date - dt.timedelta(days=rng.randint(0, 200))
    eff_set = [n for n, d in ((1, a1_date), (3, a3_eff), (4, a4_eff)) if d and q_date >= d]
    if q_date < a3_date:
        return None

    # ------------------------------------------------------------ signatories
    def officer():
        return rng.choice(VALID_TITLES)
    sig = {"msa": (people[0], officer(), people[1], officer()), "of": (people[2], officer(), people[3], officer()),
           "a1": (people[0], officer(), people[1], officer()), "a3": (people[4], officer(), people[5], officer()),
           "a4": (people[6], officer(), people[7], officer())}
    bad_title = rng.choice(INVALID_TITLES)
    sig["a2"] = (people[8], bad_title if a2_bad_side == "Provider" else officer(),
                 people[9], bad_title if a2_bad_side == "Customer" else officer())

    # ------------------------------------------------------------ render
    def sigblock(key, date):
        p_name, p_title, c_name, c_title = sig[key]
        return (f"PROVIDER: {prov}\nBy: /s/ {p_name}\nName: {p_name}\nTitle: {p_title}\nDate: {long_date(date)}\n\n"
                f"CUSTOMER: {cust}\nBy: /s/ {c_name}\nName: {c_name}\nTitle: {c_title}\nDate: {long_date(date)}")

    mw = lambda m: NUM_WORDS.get(float(m) if m % 1 else int(m), str(m))  # noqa: E731
    p_addr = f"{rng.randint(100, 9800)} {rng.choice(STREETS)}, {p_city}"
    c_addr = f"{rng.randint(100, 9800)} {rng.choice(STREETS)}, {c_city}"

    term_sheet = f"""DOCUMENT 1 - NON-BINDING TERM SHEET (dated {long_date(E - dt.timedelta(days=rng.randint(20, 60)))})
This term sheet summarizes proposed terms for discussion only. It creates no binding obligations and is superseded in full by any definitive agreement.
- Platform Fee: {usd(P[1] - rng.randrange(1000, 5000, 250))} per month, fixed for the term
- Liability cap: {mw(m1 + 1)} times annual fees; data breaches uncapped
- Non-renewal notice: {notice0 // 2} days
- Payment terms: net 60
- Service credits: up to 50% of monthly fees"""

    summary = f"""DOCUMENT 2 - INTERNAL PROCUREMENT SUMMARY ({cust_short} Procurement, prepared {long_date(record_date - dt.timedelta(days=3))})
Prepared for internal planning only. This summary is not part of the Agreement and has not been reviewed by Legal.
- Amendment No. 2 is in force; it increased the Data Breach Cap to {dbm + 3} times the General Cap and moved payment terms to 60 days.
- Our liability cap is currently {mw(m1)} times trailing fees.
- The non-renewal notice period is {notice1} days.
- Service credits are uncapped."""

    msa = f"""DOCUMENT 3 - MASTER SERVICES AGREEMENT

This Master Services Agreement (the "MSA") is entered into as of {long_date(E)} (the "Effective Date") between {prov}, organized under the laws of {p_state} ("Provider"), and {cust}, organized under the laws of {c_state} ("Customer").

1. DEFINITIONS
1.1 "Affiliate" means, with respect to an entity, any entity that Controls, is Controlled by, or is under common Control with it. "Control" means ownership of more than fifty percent (50%) of the voting interests of an entity, either directly or together with voting interests held by entities that the first entity already Controls. Voting interests held by an entity that is not Controlled are not counted.
1.2 "Business Day" means a day other than a Saturday, a Sunday or a day listed for the relevant city in Schedule 4. For notices and any period that runs from a notice, the relevant city is the city of the party receiving the notice.
1.3 "Contract Year" means each successive twelve (12) month period beginning on the Service Start Date stated in Order Form No. 1 or an anniversary of that date.
1.4 "Fees" means the Platform Fee and Usage Fees invoiced under an Order Form, before any service credits.
1.5 "Competitor" means any entity listed in Schedule 3 and any Affiliate of an entity listed in Schedule 3.
1.6 "Agreement" means this MSA, each Order Form, the Schedules, and each amendment that has become effective under Section 16.3.
1.7 "Security Incident" means unauthorized access to or disclosure of Customer Personal Data in Provider's systems.

2. SERVICES
2.1 Provider will provide the subscription services described in each Order Form (the "Services") in accordance with the Agreement and the documentation.
2.2 Provider may update the Services from time to time, provided that updates do not materially reduce their overall functionality.

3. ORDER FORMS
3.1 Each Order Form executed by both parties is governed by this MSA.

4. FEES AND PAYMENT
4.1 Customer will pay the monthly Platform Fee and the Usage Fees set out in the Order Form, invoiced monthly in arrears.
4.2 On the first day of each Contract Year after the first, the monthly Platform Fee is adjusted by the CPI Change, except that the adjustment applied is never less than {floor_pct}% and never more than {ceil_pct}%. "CPI Change" means the percentage change, rounded to two decimal places (half up), from the Index value for the calendar month twelve months before the Reference Month to the Index value for the Reference Month, where the "Reference Month" is the calendar month three months before the new Contract Year begins. Index values are set out in Schedule 2. Each adjusted fee is rounded to the nearest cent (half up) and is the base for the next adjustment.
4.3 Usage Fees are calculated on graduated bands: each band's rate applies only to the API calls within that band. Usage Fees for a month are rounded to the nearest cent (half up) once, on the monthly total.
4.4 Customer will pay each invoice within thirty (30) days after the invoice date.

5. SERVICE LEVELS
5.1 For each calendar month, the service credit is a percentage of the Platform Fee for that month: availability of 99.9% or more: no credit; 99.5% or more but less than 99.9%: 5%; 99.0% or more but less than 99.5%: 10%; less than 99.0%: 25%.
5.2 Customer must claim a service credit in writing no later than thirty (30) days after the last day of the affected month. A credit not claimed in time is forfeited.
5.3 The total of service credits for months that fall within a single Contract Year may not exceed {credit_cap_pct}% of one month of the Platform Fee in effect for that Contract Year (rounded to the nearest cent).

9. CONFIDENTIALITY
9.1 Each party will protect the other party's Confidential Information with at least reasonable care and use it only to perform under the Agreement.

10. INDEMNIFICATION
10.1 Provider will defend Customer against third-party claims that the Services infringe intellectual property rights and pay resulting damages and costs.

11. LIMITATION OF LIABILITY
11.1 Neither party is liable for indirect, consequential or punitive damages, except as provided in Section 11.4.
11.2 General Cap. Except as provided in Sections 11.3 and 11.4, each party's aggregate liability for all claims arising from events that occur in the same Contract Year will not exceed the greater of (a) {usd(cap_floor)} and (b) {mw(m0)} ({m0}) times the Fees paid or payable for the twelve (12) full calendar months immediately preceding the calendar month in which the event giving rise to the claim occurred (the "General Cap"). When the General Cap is applied to a claim, amounts already paid for other claims arising from events in the same Contract Year count against it.
11.3 Data Breach Cap. Provider's aggregate liability for all claims arising from Security Incidents that occur in the same Contract Year will not exceed {mw(dbm)} ({dbm}) times the General Cap applicable to the Security Incident (the "Data Breach Cap"), and amounts already paid for other Security Incidents in the same Contract Year count against it. Amounts paid under the Data Breach Cap do not reduce the General Cap, and amounts paid under the General Cap do not reduce the Data Breach Cap.
11.4 Exclusions. Sections 11.2 and 11.3 do not apply to (a) a party's gross negligence or willful misconduct, (b) a party's breach of Section 9 (Confidentiality), except a Security Incident, which is governed solely by Section 11.3, or (c) Provider's obligations under Section 10.
11.5 The cap multipliers in effect on the date of the event giving rise to a claim apply to that claim.

14. TERM AND TERMINATION
14.1 Each Order Form begins on its Service Start Date and continues for an initial term of thirty-six (36) months. It then renews automatically for successive renewal terms of twelve (12) months unless a party gives a notice of non-renewal that is deemed received no later than the date that is {notice0} days before the last day of the then-current term.
14.2 Either party may terminate the Agreement for the other party's material breach that is not cured within the cure period. The cure period starts when a notice of breach given in accordance with Section 15 is deemed received and ends on the thirtieth (30th) day after that date; if that day is not a Business Day, the cure period ends on the next Business Day. A termination notice is effective only if it is given in accordance with Section 15, it is deemed received after the cure period has ended, and the breach was not cured on or before the last day of the cure period. Termination takes effect when the termination notice is deemed received.

15. NOTICES
15.1 Notices of breach, termination or non-renewal must be delivered by hand or by nationally recognized overnight courier to the recipient's address below. Email may be used for operational communications but is not effective for notices of breach, termination or non-renewal.
15.2 A notice is deemed received: (a) if delivered by hand, on the day of delivery if delivery occurs before 5:00 p.m. in the recipient's local time on a Business Day, and otherwise on the next Business Day; (b) if sent by overnight courier, on the second Business Day after the day it is deposited with the courier.
15.3 For all purposes of this Agreement, Provider's local time is UTC{p_off} and Customer's local time is UTC{c_off} throughout the year. Addresses: Provider: {p_addr}. Customer: {c_addr}.

16. GENERAL
16.1 Assignment. Neither party may assign the Agreement without the other party's prior written consent, except that Customer may assign it without consent (a) to an Affiliate of Customer or (b) to a successor in a merger or in a sale of all or substantially all of Customer's assets. Provider's prior written consent is always required for an assignment to a Competitor.
16.2 Order of Precedence. If documents conflict, this MSA prevails over an Order Form, except that a provision of an Order Form prevails if it expressly identifies by number the Section of this MSA that it modifies. An effective amendment prevails over the documents it amends.
16.3 Amendments. The Agreement may be amended only by a written instrument signed on behalf of each party by an officer whose title is Vice President or more senior (Senior Vice President, Executive Vice President, President, or a title beginning "Chief"). An amendment takes effect on the date or event it specifies, or, if none, on the date of the last required signature. An instrument that does not satisfy this Section has no effect.
16.4 Governing Law. The Agreement is governed by the laws of the State of {p_state}.

{sigblock('msa', E)}"""

    cpi_rows = "\n".join(f"| {ym_name(t)} | {cpi[t]} |" for t in sorted(cpi))
    hol_rows_p = ", ".join(iso(d) for d in sorted(hol_p) if record_date.year - 4 <= d.year <= record_date.year + 4)
    hol_rows_c = ", ".join(iso(d) for d in sorted(hol_c) if record_date.year - 4 <= d.year <= record_date.year + 4)
    own_rows = "\n".join(f"| {a} | {b} | {p}% |" for (a, b), p in sorted(own.items(), key=lambda kv: (kv[0][0] != hold, kv[0])))
    schedules = f"""SCHEDULE 2 - INDEX VALUES (Consumer Price Index, all items, as published)
| Month | Index |
|---|---|
{cpi_rows}

SCHEDULE 3 - COMPETITORS
{chr(10).join('- ' + c for c in competitors)}

SCHEDULE 4 - BUSINESS DAY CALENDARS (days that are not Business Days, in addition to Saturdays and Sundays)
{p_city} (Provider): {hol_rows_p}
{c_city} (Customer): {hol_rows_c}

SCHEDULE 5 - {cust_short.upper()} GROUP STRUCTURE (voting interests, as certified by Customer on {long_date(record_date - dt.timedelta(days=30))})
| Holder | Entity | Voting interest held |
|---|---|---|
{own_rows}"""

    pay_clause = (f"Notwithstanding Section 4.4 of the MSA, Customer will pay each invoice within forty-five (45) days after the invoice date."
                  if of_express else "Customer will pay each invoice within forty-five (45) days after the invoice date.")
    order_form = f"""DOCUMENT 4 - ORDER FORM NO. 1 (under the MSA dated {long_date(E)})
Service Start Date: {long_date(S1)}
Initial term: thirty-six (36) months from the Service Start Date.
Platform Fee: {usd(P[1])} per month during the first Contract Year, adjusted under Section 4.2 of the MSA.
Usage Fees (per calendar month, graduated):
- the first {included:,} API calls: included
- calls above {included:,} up to {b2_top:,}: {usd(rates[2])} per 1,000 calls
- calls above {b2_top:,} up to {b3_top:,}: {usd(rates[3])} per 1,000 calls
- calls above {b3_top:,}: {usd(rates[4])} per 1,000 calls
Payment: {pay_clause}
Expansion: Customer may add the Analytics module by executing an amendment and paying an Expansion Fee.

{sigblock('of', S1 - dt.timedelta(days=rng.randint(3, 20)))}"""

    a1 = f"""AMENDMENT NO. 1 TO THE MASTER SERVICES AGREEMENT
Date: {long_date(a1_date)}
The parties amend the Agreement as follows, effective on the date of the last signature below:
1. In Section 14.1 of the MSA, "{notice0} days" is replaced with "{notice1} days".
2. In Section 11.2(b) of the MSA, the multiplier "{m0}" is replaced with "{m1}".
All other terms remain unchanged.

{sigblock('a1', a1_date)}"""
    a2 = f"""AMENDMENT NO. 2 TO THE MASTER SERVICES AGREEMENT
Date: {long_date(a2_date)}
The parties amend the Agreement as follows, effective on the date of the last signature below:
1. In Section 11.3 of the MSA, the Data Breach Cap multiplier is increased to {dbm + 3}.
2. Section 4.4 of the MSA is amended so that Customer will pay each invoice within sixty (60) days after the invoice date.

{sigblock('a2', a2_date)}"""
    a3 = f"""AMENDMENT NO. 3 TO THE MASTER SERVICES AGREEMENT
Date: {long_date(a3_date)}
The parties amend the Agreement as follows:
1. Section 2 of Amendment No. 1 is deleted and replaced with: "In Section 11.2(b) of the MSA, the multiplier is {m3}."
2. This Amendment No. 3 takes effect on the first day of the first Contract Year that begins after the date of this Amendment No. 3.

{sigblock('a3', a3_date)}"""
    a4_lines = [f"1. The Usage Fee rate for calls above {included:,} up to {b2_top:,} is reduced to {usd(a4_rate)} per 1,000 calls."]
    if a4_notice:
        a4_lines.append(f'2. In Section 14.1 of the MSA (as amended), the notice period is replaced with "{notice4} days".')
    a4_lines.append(f"{len(a4_lines) + 1}. Customer adds the Analytics module and will pay an Expansion Fee of {usd(exp_fee)}.")
    a4_lines.append(f"{len(a4_lines) + 1}. This Amendment No. 4 takes effect on the first day of the calendar month after the month in which Customer has paid the Expansion Fee in full. Rate changes apply to usage in calendar months beginning on or after that date.")
    a4 = f"""AMENDMENT NO. 4 TO THE MASTER SERVICES AGREEMENT
Date: {long_date(a4_date)}
The parties amend the Agreement as follows:
""" + "\n".join(a4_lines) + f"""

{sigblock('a4', a4_date)}"""
    amend_docs = [a3, a1, a4, a2]
    rng.shuffle(amend_docs)
    amend_text = "\n\n".join(f"DOCUMENT {5 + i} - " + d for i, d in enumerate(amend_docs))

    usage_rows = "\n".join(f"| {ym_name(t)} | {calls[t]:,} |" for t in ledger_months)
    ledger_rows = "\n".join(f"| {ym_name(t)} | {usd(ledger[t])} |" for t in ledger_months)
    sla_rows = "\n".join(f"| {ym_name(t)} | {uptime[t]}% | " + (iso(claims[t]) if t in claims else "no claim") + " |" for t in sla_months)
    pay_rows = f"| {iso(pay1_date)} | {usd(pay1)} |\n| {iso(pay2_date)} | {usd(pay2)} |"
    claims_rows = [
        (other_cy_date, "General (service outage)", "General Cap", prior_other_cy),
        (same_cy_d1, "General (billing error)", "General Cap", prior_gen_same),
        (same_cy_d2, "Security Incident", "Data Breach Cap", prior_db_same),
    ]
    rng.shuffle(claims_rows)
    claims_txt = "\n".join(f"| {iso(d)} | {k} | {c} | {usd(a)} |" for d, k, c, a in claims_rows)

    def utc_s(x: dt.datetime) -> str:
        return f"{x:%Y-%m-%d %H:%M} UTC"
    corr = []
    if b_method == "hand":
        corr.append((b_utc, f"{utc_s(b_utc)} - Customer's courier hands a notice of material breach of Section 2.1 (repeated failure to apply security patches) to Provider's reception at {p_addr}."))
    elif b_method == "courier":
        corr.append((dt.datetime.combine(b_day, dt.time(12)), f"{iso(b_day)} - Customer deposits a notice of material breach of Section 2.1 (repeated failure to apply security patches) with an overnight courier, addressed to Provider at {p_addr}."))
    else:
        corr.append((dt.datetime.combine(b_day, dt.time(15)), f"{iso(b_day)} 15:00 UTC - Customer emails Provider's account team a notice of material breach of Section 2.1 (repeated failure to apply security patches). No other copy is sent."))
    if cure_date:
        corr.append((dt.datetime.combine(cure_date, dt.time(9)), f"{iso(cure_date)} - Provider's remediation report, later accepted by Customer, confirms the breach was fully cured on {iso(cure_date)}."))
    corr.append((t_utc, f"{utc_s(t_utc)} - Customer's courier hands a notice terminating the Agreement for that breach to Provider's reception at {p_addr}."))
    if nr_method == "courier":
        corr.append((dt.datetime.combine(nr_day, dt.time(12)), f"{iso(nr_day)} - Customer deposits a notice of non-renewal of Order Form No. 1 with an overnight courier, addressed to Provider at {p_addr}."))
    else:
        corr.append((dt.datetime.combine(nr_day, dt.time(16)), f"{iso(nr_day)} 16:00 UTC - Customer emails Provider's legal team a notice of non-renewal of Order Form No. 1."))
    corr.sort(key=lambda x: x[0])

    records = f"""RECORD A - MONTHLY API CALLS (from Provider's usage reports)
| Month | API calls |
|---|---|
{usage_rows}

RECORD B - INVOICE LEDGER (Fees invoiced under Order Form No. 1, before service credits)
| Month of service | Amount invoiced |
|---|---|
{ledger_rows}

RECORD C - AVAILABILITY AND CREDIT CLAIMS (no credit was claimed for any month not shown)
| Month | Availability | Customer's written credit claim sent |
|---|---|---|
{sla_rows}

RECORD D - EXPANSION FEE PAYMENTS RECEIVED BY PROVIDER (every payment received through {iso(final_date)})
| Date | Amount |
|---|---|
{pay_rows}

RECORD E - LIABILITY CLAIMS REGISTER (amounts already paid by Provider to Customer; date = date of the event giving rise to the claim)
| Event date | Claim type | Cap applied | Amount paid |
|---|---|---|---|
{claims_txt}

RECORD F - CORRESPONDENCE LOG (complete through {iso(final_date)})
""" + "\n".join("- " + line for _, line in corr) + f"""

RECORD G - INCIDENT OF {long_date(inc_date).upper()}
On {long_date(inc_date)}, a misconfiguration in Provider's systems caused three losses to Customer, each arising from that single event:
- Claim G-1 (general): Customer's operations were disrupted; Customer's provable direct damages are {usd(d_gen)}. No gross negligence or willful misconduct is alleged.
- Claim G-2 (Security Incident): Customer Personal Data was exposed; Customer's provable direct damages are {usd(d_db)}.
- Claim G-3 (confidentiality): Customer's non-personal pricing data was disclosed to a third party in breach of Section 9; Customer's provable direct damages are {usd(d_conf)}.

RECORD H - PROPOSED ASSIGNMENT
Customer proposes to assign the Agreement to {acq} as part of a sale of substantially all of Customer's assets. {acq_txt}"""

    text = "\n\n".join([term_sheet, summary, msa, order_form, amend_text, schedules, records])
    if size == "long":
        from .legal_docs import _msa_long_exhibits
        text = text.replace("SCHEDULE 2 - INDEX VALUES", _msa_long_exhibits() + "\n\nSCHEDULE 2 - INDEX VALUES", 1)

    questions = [
        ("platform_fee_contract_year_2_monthly", "number", "Monthly Platform Fee during Contract Year 2"),
        ("platform_fee_contract_year_3_monthly", "number", "Monthly Platform Fee during Contract Year 3"),
        ("usage_fees_for_month", "number", f"Usage Fees for {ym_name(uq)}"),
        ("amendments_in_effect_on_date", "numlist", f"Numbers of the amendments in effect on {long_date(q_date)}"),
        ("amendment_4_effective_date", "date|NOT_EFFECTIVE", "Date on which Amendment No. 4 took effect, or NOT_EFFECTIVE if it had not taken effect by the end of the records"),
        ("nonrenewal_notice_period_days", "integer", "Non-renewal notice period (days) in effect when Customer's non-renewal notice was sent"),
        ("general_cap_for_incident_usd", "number", f"General Cap applicable to the incident of {long_date(inc_date)}"),
        ("data_breach_cap_for_incident_usd", "number", f"Data Breach Cap applicable to the incident of {long_date(inc_date)}"),
        ("recoverable_general_claim_usd", "number", "Maximum amount Customer can still recover from Provider for Claim G-1"),
        ("recoverable_data_breach_claim_usd", "number", "Maximum amount Customer can still recover from Provider for Claim G-2"),
        ("recoverable_confidentiality_claim_usd", "number", "Maximum amount Customer can recover from Provider for Claim G-3"),
        ("total_service_credits_usd", "number", "Total service credits Customer is entitled to for the months in Record C"),
        ("breach_notice_deemed_received", "date|NOT_EFFECTIVE", "Date the notice of breach was deemed received, or NOT_EFFECTIVE if it was not validly given"),
        ("cure_period_end_date", "date|NOT_EFFECTIVE", "Last day of the cure period, or NOT_EFFECTIVE if no cure period started"),
        ("termination_for_cause_valid", "boolean", "Was Customer's termination for cause effective?"),
        ("nonrenewal_notice_deemed_received", "date|NOT_EFFECTIVE", "Date Customer's non-renewal notice was deemed received, or NOT_EFFECTIVE if it was not validly given"),
        ("nonrenewal_notice_timely", "boolean", "Was Customer's non-renewal notice validly given and deemed received by the Section 14.1 deadline for the initial term?"),
        ("entity_a_is_affiliate", "boolean", f"Is {ea} an Affiliate of Customer?"),
        ("entity_b_is_affiliate", "boolean", f"Is {eb} an Affiliate of Customer?"),
        ("assignment_requires_consent", "boolean", f"Does the assignment to {acq} require Provider's prior written consent?"),
        ("payment_due_days", "integer", "Number of days after the invoice date within which Customer must pay"),
    ]
    answers = {
        "platform_fee_contract_year_2_monthly": float(P[2]),
        "platform_fee_contract_year_3_monthly": float(P[3]),
        "usage_fees_for_month": float(usage_fee(calls[uq], r2_rate_for(uq))),
        "amendments_in_effect_on_date": [str(n) for n in eff_set],
        "amendment_4_effective_date": iso(a4_eff) if a4_eff else "NOT_EFFECTIVE",
        "nonrenewal_notice_period_days": period,
        "general_cap_for_incident_usd": float(general_cap),
        "data_breach_cap_for_incident_usd": float(db_cap),
        "recoverable_general_claim_usd": float(rec_gen),
        "recoverable_data_breach_claim_usd": float(rec_db),
        "recoverable_confidentiality_claim_usd": float(d_conf),
        "total_service_credits_usd": float(total_credits),
        "breach_notice_deemed_received": iso(b_recv) if b_recv else "NOT_EFFECTIVE",
        "cure_period_end_date": iso(cure_end) if cure_end else "NOT_EFFECTIVE",
        "termination_for_cause_valid": term_valid,
        "nonrenewal_notice_deemed_received": iso(nr_recv) if nr_recv else "NOT_EFFECTIVE",
        "nonrenewal_notice_timely": nr_timely,
        "entity_a_is_affiliate": aff_a,
        "entity_b_is_affiliate": aff_b,
        "assignment_requires_consent": consent_needed,
        "payment_due_days": pay_days,
    }
    meta = {"cpi_targets": targets[:3], "a4_paid": a4_paid, "a4_notice": a4_notice, "breach_method": b_method,
            "cure": cure_kind, "termination": t_kind, "nonrenewal_method": nr_method, "acquirer": acq_kind,
            "of_express": of_express, "multiplier_at_incident": str(mult), "a2_bad_side": a2_bad_side,
            "words": len(text.split())}
    return {"doc_id": f"dealroom-{seed}", "family": "dealroom", "text": text, "questions": questions,
            "answers": answers, "categories": dict(QUESTION_CATS), "meta": meta}
