"""Expert-level generated clinical cases: closed-world protocols with many interacting rules.

Each case states its own protocol, with constants randomised per case so they differ from textbook
values. Recalled defaults therefore give wrong answers, and the model has to apply what it is given.
Most families are step-by-step simulations, where one early slip carries through every later answer.

  pk_infusion   one-compartment PK with zero-order infusions: a late dose and a held dose, superposition
                at a level time, peak, time to fall below a threshold, steady-state peak of the intended plan
  anticoag      anti-Xa heparin protocol with a capped dosing weight, rebolus, holds, a schedule that
                lengthens after two therapeutic levels, a pause that must not count; total units infused
  dka           hourly insulin-infusion protocol: potassium holds and resumption, dextrose switch with
                halving and a rate floor, KCl by band; totals over the record
  bayes_dx      naive-Bayes differential from a likelihood table (absent findings count, unassessed ones
                don't), priors given as counts, then a test result and a threshold decision
  formulary     fictional drugs and interaction rules: enzyme-specific inhibition/induction, persistence of
                stopped drugs, renal adjustment, QT points, dose capping and rounding to tablet strength
"""
from __future__ import annotations

import datetime as dt
import math
import random

from .medical_cases import _case, _round_half_up, _who

EXPERT_FAMILIES = ["pk_infusion", "anticoag", "dka", "bayes_dx", "formulary"]

_DAY0 = dt.datetime(2027, 3, 1)


def _stamp(t: dt.datetime) -> str:
    return f"Day {(t.date() - _DAY0.date()).days + 1} {t:%H:%M}"


def _fmt(x: float, nd: int = 2) -> str:
    s = f"{x:,.{nd}f}".rstrip("0").rstrip(".")
    return s


# ====================================================================== pk_infusion
def gen_pk_infusion(seed: int) -> dict:
    rng = random.Random(f"pk_infusion-{seed}")
    sex = rng.choice("MF")
    who = _who(rng, sex)
    age = rng.randint(24, 82)
    wt = rng.randint(52, 118)
    in_lb = rng.random() < 0.4
    vpk = rng.choice([0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85])
    a = rng.choice([0.006, 0.008, 0.010, 0.012])
    b = rng.choice([0.0009, 0.0010, 0.0011, 0.0012, 0.0013])
    crcl = rng.randint(32, 115)
    tau = rng.choice([8, 12])
    tinf = rng.choice([1.0, 1.5, 2.0])
    dose = rng.choice([750, 1000, 1250, 1500])
    n_sched = rng.choice([5, 6])
    start = _DAY0 + dt.timedelta(hours=rng.choice([6, 8, 9, 10]))
    late = rng.randint(1, n_sched - 3)
    late_by = rng.choice([1.5, 2.0, 2.5, 3.0])
    held = rng.choice([None, late + 1]) if late + 1 < n_sched - 1 else None
    wtxt = f"{round(wt * 2.2046)} lb" if in_lb else f"{wt} kg"
    wt_used = round(wt * 2.2046) / 2.2046 if in_lb else wt   # key uses the weight exactly as displayed
    V = vpk * wt_used
    k = a + b * crcl
    pron = "his" if sex == "M" else "her"
    sched = [start + dt.timedelta(hours=tau * i) for i in range(n_sched)]
    given = []
    for i, t in enumerate(sched):
        if i == held:
            continue
        given.append(t + dt.timedelta(hours=late_by) if i == late else t)
    R = dose / tinf

    def conc(t: dt.datetime) -> float:
        c = 0.0
        for g in given:
            h = (t - g).total_seconds() / 3600
            if h <= 0:
                continue
            if h <= tinf:
                c += R / (k * V) * (1 - math.exp(-k * h))
            else:
                c += R / (k * V) * (1 - math.exp(-k * tinf)) * math.exp(-k * (h - tinf))
        return c

    last_end = given[-1] + dt.timedelta(hours=tinf)
    level_t = given[-2] + dt.timedelta(hours=tinf + rng.choice([2, 3, 4, 5]), minutes=rng.choice([0, 15, 30, 45]))
    if level_t >= given[-1]:
        level_t = given[-1] - dt.timedelta(minutes=30)
    c_level = conc(level_t)
    c_peak = conc(last_end)
    thr = float(max(2, int(c_peak * rng.choice([0.25, 0.3, 0.35, 0.4]))))
    if thr >= c_peak * 0.9:
        thr = float(max(1, int(c_peak / 2)))
    t_below = math.log(c_peak / thr) / k
    cmax_ss = R / (k * V) * (1 - math.exp(-k * tinf)) / (1 - math.exp(-k * tau))

    mar = []
    for i, t in enumerate(sched):
        if i == held:
            mar.append(f"- Scheduled {_stamp(t)}: NOT GIVEN (held: patient off the ward for imaging)")
        elif i == late:
            mar.append(f"- Scheduled {_stamp(t)}: infusion started {_stamp(t + dt.timedelta(hours=late_by))} (delayed)")
        else:
            mar.append(f"- Scheduled {_stamp(t)}: infusion started on time")
    text = f"""{who}, a {age}-year-old {'man' if sex == 'M' else 'woman'} weighing {wtxt}, is receiving corvamycin, an investigational antibiotic, as intermittent IV infusions of {dose} mg, each run at a constant rate over {_fmt(tinf)} h, scheduled every {tau} h. The pharmacy estimates {pron} creatinine clearance at {crcl} mL/min.

Corvamycin protocol (population PK, one compartment, first-order elimination):
- Volume of distribution: {vpk} L/kg of actual body weight.
- Elimination rate constant k (per hour) = {a} + {b} x CrCl (mL/min).
- Treat every infusion as a constant-rate (zero-order) input over its stated duration and superpose all doses. Assume no corvamycin was present before the first dose.

Medication administration record:
""" + "\n".join(mar) + f"""

A level is drawn at {_stamp(level_t)}. No further doses are given after the last infusion shown."""
    qs = [
        ("volume_of_distribution_l", "number", "Volume of distribution in litres"),
        ("k_per_hour", "number", "Elimination rate constant k (per hour), to at least 4 decimal places"),
        ("half_life_h", "number", "Elimination half-life in hours"),
        ("concentration_at_level_mg_l", "number", f"Predicted concentration at the {_stamp(level_t)} level (mg/L)"),
        ("peak_after_last_dose_mg_l", "number", "Predicted concentration at the end of the last infusion given (mg/L)"),
        ("hours_until_below_threshold", "number",
         f"Hours from the end of the last infusion until the concentration falls below {thr:g} mg/L"),
        ("steady_state_peak_mg_l", "number",
         "Steady-state peak (end of infusion) if the scheduled regimen were given on time indefinitely (mg/L)"),
    ]
    ans = {"volume_of_distribution_l": round(V, 2), "k_per_hour": round(k, 5), "half_life_h": round(math.log(2) / k, 3),
           "concentration_at_level_mg_l": round(c_level, 3), "peak_after_last_dose_mg_l": round(c_peak, 3),
           "hours_until_below_threshold": round(t_below, 3), "steady_state_peak_mg_l": round(cmax_ss, 3)}
    tol = {"volume_of_distribution_l": (0.3, 0.005), "k_per_hour": (0.0002, 0.005), "half_life_h": (0, 0.01),
           "concentration_at_level_mg_l": (0, 0.03), "peak_after_last_dose_mg_l": (0, 0.03),
           "hours_until_below_threshold": (0, 0.03), "steady_state_peak_mg_l": (0, 0.03)}
    return _case("pk_infusion", seed, text, qs, ans, tol,
                 {"late_dose": late + 1, "held_dose": None if held is None else held + 1, "weight_in_lb": in_lb})


# ====================================================================== anticoag
def gen_anticoag(seed: int) -> dict:
    rng = random.Random(f"anticoag-{seed}")
    for _ in range(200):
        case = _try_anticoag(rng, seed)
        if case:
            return case
    raise RuntimeError("anticoag generator failed")


def _try_anticoag(rng, seed):
    sex = rng.choice("MF")
    who = _who(rng, sex)
    wt = rng.randint(58, 150)
    cap = rng.choice([100, 110, 120])
    dw = min(wt, cap)
    b0, r0 = rng.choice([60, 70, 80]), rng.choice([12, 15, 18])
    bmax = rng.choice([5000, 7500, 10000])
    lo = rng.choice([0.30, 0.35])
    hi = 0.70
    reb = rng.choice([30, 40])
    reb_max = rng.choice([4000, 5000])
    up_big, up_small = rng.choice([(3, 2), (4, 2), (3, 1)])
    dn_small, dn_big = rng.choice([(2, 3), (1, 3), (2, 4)])
    hold_h = rng.choice([1, 2])
    bands = [("lt", f"below {lo - 0.10:.2f}"), ("low", f"{lo - 0.10:.2f} to {lo - 0.01:.2f}"),
             ("ther", f"{lo:.2f} to {hi:.2f}"), ("high", f"{hi + 0.01:.2f} to 0.90"), ("vhigh", "above 0.90")]

    def pump(u):  # units/kg/h -> units/h, nearest 50 (25 rounds up)
        return int(_round_half_up(u * dw, 50))

    def bolus(ukg, mx):
        return int(min(mx, _round_half_up(ukg * dw, 100)))

    t0 = _DAY0 + dt.timedelta(hours=rng.choice([7, 9, 13, 16, 20]), minutes=rng.choice([0, 30]))
    n_levels = rng.randint(5, 7)
    seq = [rng.choice(["lt", "low", "low", "ther", "high", "vhigh"]) for _ in range(n_levels)]
    if "ther" not in seq:
        seq[rng.randrange(n_levels)] = "ther"
    i = rng.randrange(n_levels - 1)
    if rng.random() < 0.6:
        seq[i], seq[i + 1] = "ther", "ther"   # exercise the 24 h rule
    ukgh = r0
    rate = pump(ukgh)
    segs = []      # (start, end, units/h)
    seg_start, cur = t0, rate
    total_bolus = bolus(b0, bmax)
    t = t0
    next_t = t0 + dt.timedelta(hours=6)
    consec = 0
    results = []
    held_count = 0
    for band in seq:
        t = next_t
        lo_v, hi_v = {"lt": (0.08, lo - 0.12), "low": (lo - 0.09, lo - 0.02), "ther": (lo + 0.02, hi - 0.02),
                      "high": (hi + 0.02, 0.88), "vhigh": (0.93, 1.30)}[band]
        val = round(rng.uniform(lo_v, hi_v), 2)
        results.append((t, val))
        segs.append((seg_start, t, cur))
        if band == "ther":
            consec += 1
            next_t = t + dt.timedelta(hours=24 if consec >= 2 else 6)
            seg_start = t
            continue
        consec = 0
        if band == "lt":
            total_bolus += bolus(reb, reb_max)
            ukgh += up_big
        elif band == "low":
            ukgh += up_small
        elif band == "high":
            ukgh -= dn_small
        else:
            ukgh -= dn_big
            held_count += 1
            segs.append((t, t + dt.timedelta(hours=hold_h), 0))
            t = t + dt.timedelta(hours=hold_h)
        if ukgh < 4:
            return None
        cur = pump(ukgh)
        seg_start = t
        next_t = t + dt.timedelta(hours=6)
    end = results[-1][0]
    # a line-change pause inside one of the infusing segments (does not move the schedule)
    cand = [(s, e, r) for s, e, r in segs if r > 0 and (e - s) >= dt.timedelta(hours=5)]
    if not cand:
        return None
    s, e, r = rng.choice(cand)
    p0 = s + dt.timedelta(hours=rng.randint(1, int((e - s).total_seconds() // 3600) - 3), minutes=rng.choice([0, 15, 30]))
    pmin = rng.choice([30, 45, 60, 90])
    p1 = p0 + dt.timedelta(minutes=pmin)
    infused = 0.0
    for s2, e2, r2 in segs:
        infused += r2 * (e2 - s2).total_seconds() / 3600
    infused -= r * pmin / 60
    final_rate = cur
    q_ther = sum(1 for _, v in results if lo <= v <= hi)

    lines = [f"- {_stamp(tt)}: anti-Xa {v:.2f} units/mL" for tt, v in results]
    text = f"""{who}, weighing {wt} kg, starts an unfractionated heparin infusion for pulmonary embolism. The initial bolus is given and the infusion starts at {_stamp(t0)}.

Hospital heparin protocol (anti-Xa monitored):
1. Dosing weight = actual body weight, capped at {cap} kg.
2. Initial bolus {b0} units/kg, rounded to the nearest 100 units, maximum {bmax:,} units. Initial infusion {r0} units/kg/h.
3. Track the infusion in units/kg/h. The pump rate in units/h is units/kg/h x dosing weight, rounded to the nearest 50 units/h (25 rounds up).
4. Act on each anti-Xa result at the time shown:
   - {bands[0][1]}: rebolus {reb} units/kg (nearest 100 units, maximum {reb_max:,} units) and increase by {up_big} units/kg/h
   - {bands[1][1]}: increase by {up_small} units/kg/h
   - {bands[2][1]}: therapeutic, no change
   - {bands[3][1]}: decrease by {dn_small} units/kg/h
   - {bands[4][1]}: stop the infusion for {hold_h} h, then restart {dn_big} units/kg/h lower
5. The first check is 6 h after the infusion starts. After that, the next check is 6 h after each result (for a hold, 6 h after the restart), except that after two or more consecutive therapeutic results the next check is 24 h after the latest one.
6. Interruptions for line care do not change the rate or the check schedule.

Course:
""" + "\n".join(lines) + f"""
- The infusion was also stopped from {_stamp(p0)} to {_stamp(p1)} for a line change and restarted at the same rate."""
    qs = [
        ("dosing_weight_kg", "number", "Dosing weight (kg)"),
        ("initial_bolus_units", "integer", "Initial bolus (units)"),
        ("initial_rate_units_h", "integer", "Initial pump rate (units/h)"),
        ("final_rate_units_h", "integer", "Pump rate after acting on the last result (units/h; the restart rate if it was a hold)"),
        ("total_bolus_units", "integer", "Total bolus heparin given, including the initial bolus (units)"),
        ("infused_units_until_last_result", "number",
         "Heparin delivered by the infusion (not boluses) from the start until the time of the last result (units)"),
        ("therapeutic_results", "integer", "Number of therapeutic anti-Xa results"),
        ("times_held", "integer", "Number of protocol holds (the line change does not count)"),
        ("next_check_time", "time", 'Clock time of the next anti-Xa check after the last result ("HH:MM")'),
    ]
    nxt = next_t
    ans = {"dosing_weight_kg": dw, "initial_bolus_units": bolus(b0, bmax), "initial_rate_units_h": pump(r0),
           "final_rate_units_h": final_rate, "total_bolus_units": total_bolus,
           "infused_units_until_last_result": round(infused, 1), "therapeutic_results": q_ther,
           "times_held": held_count, "next_check_time": f"{nxt:%H:%M}"}
    tol = {"dosing_weight_kg": (0.01, 0), "infused_units_until_last_result": (0, 0.005)}
    return _case("anticoag", seed, text, qs, ans, tol,
                 {"bands": seq, "capped": wt > cap, "end": _stamp(end)})


# ====================================================================== dka
def gen_dka(seed: int) -> dict:
    rng = random.Random(f"dka-{seed}")
    for _ in range(500):
        c = _try_dka(rng, seed)
        if c:
            return c
    raise RuntimeError("dka generator failed")


def _kband(k):
    if k < 3.3:
        return 40
    if k <= 3.9:
        return 30
    if k <= 5.2:
        return 20
    return 0


def _try_dka(rng, seed):
    sex = rng.choice("MF")
    who = _who(rng, sex)
    wt = rng.randint(48, 112)
    i0 = rng.choice([0.08, 0.1, 0.12, 0.14])
    A, B = rng.choice([(50, 100), (50, 90), (40, 100), (60, 110)])
    inc, dec = rng.choice([(1, 1), (2, 1), (1, 2), (2, 2)])
    G = rng.choice([250, 220, 200])
    floor = rng.choice([1.5, 2.0, 3.0])
    lo_t, hi_t = rng.choice([(140, 200), (150, 200), (150, 220)])
    N = rng.randint(8, 10)
    glu = [rng.randint(430, 640)]
    kk = [round(rng.uniform(2.9, 5.6), 1)]
    for h in range(1, N + 1):
        g = glu[-1]
        if g >= G + 10:
            drop = rng.choice([rng.randint(15, A - 6), rng.randint(A + 6, B - 6), rng.randint(B + 6, B + 40)])
            ng = max(g - drop, 90)
        else:
            ng = rng.choice([rng.randint(lo_t - 40, lo_t - 6), rng.randint(lo_t + 6, hi_t - 6), rng.randint(hi_t + 6, hi_t + 50)])
        glu.append(ng)
        kk.append(round(min(6.0, max(2.8, kk[-1] + rng.uniform(-0.6, 0.4))), 1))
    if not any(g < G for g in glu[1:]) or glu[0] < G + 60:
        return None
    if any(abs(g - G) < 4 for g in glu):
        return None
    first_below = next(h for h in range(1, N + 1) if glu[h] < G)
    if any(abs((glu[h - 1] - glu[h]) - x) < 4 for h in range(1, first_below) for x in (A, B)):
        return None
    if any(abs(glu[h] - glu[h - 1]) > 90 for h in range(first_below + 1, N + 1)):
        return None

    rate = _round_half_up(i0 * wt, 0.5)
    init_rate = rate
    held = kk[0] < 3.3
    saved = rate
    dex_hour = None
    rates = []          # rate running during hour h -> h+1
    kcl = _kband(kk[0])
    rates.append(0.0 if held else rate)
    flags_bad = False
    for h in range(1, N + 1):
        g, k = glu[h], kk[h]
        kcl += _kband(k)
        resumed = False
        if k < 3.3:
            if not held:
                saved, held = rate, True
            cur = 0.0
        else:
            if held:
                held, rate, resumed = False, saved, True
            cur = rate
        if not held and not resumed:
            if dex_hour is None and g < G:
                dex_hour = h
                rate = max(floor, _round_half_up(rate / 2, 0.5))
            elif dex_hour is None:
                drop = glu[h - 1] - g
                if drop < A:
                    rate += inc
                elif drop > B:
                    rate = max(floor, rate - dec)
            else:
                if g < lo_t:
                    rate = max(floor, rate - 1)
                elif g > hi_t:
                    rate += 1
            cur = rate
        elif dex_hour is None and g < G:
            flags_bad = True   # crossing while held: allowed by the rules but we avoid it
        rates.append(cur)
    if flags_bad or dex_hour is None or dex_hour == N:
        return None
    total_insulin = sum(rates[:N])
    hours_held = sum(1 for r in rates[:N] if r == 0)
    if hours_held == 0 and rng.random() < 0.5:
        return None   # make holds common
    hq = rng.randint(2, N - 1)
    rows = "\n".join(f"| {h} | {glu[h]} | {kk[h]:.1f} |" for h in range(N + 1))
    text = f"""{who}, {wt} kg, is admitted with diabetic ketoacidosis. Fluids are running per protocol; hourly point-of-care glucose and potassium are below (hour 0 = arrival, before insulin).

| Hour | Glucose (mg/dL) | K (mmol/L) |
|---|---|---|
{rows}

Unit insulin-infusion protocol (no insulin bolus). At hour 0, and then each hour, apply the steps in this order:
1. Potassium (every hour, including hour 0): K below 3.3: give KCl 40 mmol that hour and hold insulin (rate 0) until K is 3.3 or higher; K 3.3 to 3.9: KCl 30 mmol; K 4.0 to 5.2: KCl 20 mmol; K above 5.2: no KCl.
   When insulin restarts after a hold, resume at the rate that was running before the hold (at hour 0, the starting rate) and make no other change in that hour.
2. At hour 0 only: the starting rate is {i0} units/kg/h, rounded to the nearest 0.5 units/h (0.25 rounds up).
3. The first time glucose is below {G} mg/dL: start dextrose and halve the insulin rate (nearest 0.5 units/h, 0.25 rounds up), but never below {floor:g} units/h. No other change that hour.
4. Before dextrose starts, compare glucose with the previous hour: a fall of less than {A} mg/dL (or a rise): increase by {inc} units/h; a fall of more than {B} mg/dL: decrease by {dec} units/h (never below {floor:g}); otherwise no change.
5. After dextrose has started (from the following hour): glucose below {lo_t}: decrease by 1 unit/h (never below {floor:g}); above {hi_t}: increase by 1 unit/h; otherwise no change.
Steps 3 to 5 are skipped while insulin is held and in the hour it resumes. A rate set at hour h runs from hour h to hour h+1."""
    qs = [
        ("starting_rate_units_h", "number", "Starting insulin rate from step 2 (units/h)"),
        (f"rate_running_hour_{hq}_units_h", "number", f"Insulin rate set at hour {hq}, running from hour {hq} to {hq + 1} (units/h; 0 if held)"),
        ("rate_set_at_last_hour_units_h", "number", f"Insulin rate set at hour {N} (units/h; 0 if held)"),
        ("dextrose_start_hour", "integer", "Hour at which dextrose starts"),
        ("hours_insulin_held", "integer", f"Number of hours from hour 0 to hour {N} during which insulin was held"),
        ("total_insulin_units", "number", f"Total insulin infused from hour 0 to hour {N} (units)"),
        ("total_kcl_mmol", "integer", f"Total KCl ordered across hours 0 to {N} inclusive (mmol)"),
    ]
    ans = {"starting_rate_units_h": init_rate, f"rate_running_hour_{hq}_units_h": rates[hq],
           "rate_set_at_last_hour_units_h": rates[N], "dextrose_start_hour": dex_hour, "hours_insulin_held": hours_held,
           "total_insulin_units": round(total_insulin, 2), "total_kcl_mmol": kcl}
    tol = {k: (0.01, 0) for k, t, _ in qs if t == "number"}
    return _case("dka", seed, text, qs, ans, tol, {"hours": N, "held_hours": hours_held, "dextrose_hour": dex_hour})


# ====================================================================== bayes_dx
# Base P(finding | diagnosis) in %, roughly clinical; each case perturbs them by up to +/-10 points.
_DX_SETS = [
    ("acute dyspnoea", ["PULMONARY_EMBOLISM", "PNEUMONIA", "HEART_FAILURE", "COPD_EXACERBATION"], {
        "pleuritic chest pain": (45, 35, 10, 10), "fever above 38 C": (15, 70, 10, 20),
        "bilateral leg oedema": (10, 10, 70, 15), "unilateral calf swelling": (30, 5, 5, 5),
        "wheeze": (10, 25, 35, 85), "orthopnoea": (15, 15, 75, 35), "haemoptysis": (15, 10, 5, 5),
        "crackles": (20, 75, 80, 30)}),
    ("acute abdominal pain", ["APPENDICITIS", "CHOLECYSTITIS", "PANCREATITIS", "BOWEL_OBSTRUCTION"], {
        "right lower quadrant tenderness": (85, 15, 10, 20), "Murphy's sign": (10, 65, 15, 5),
        "pain radiating to the back": (5, 30, 70, 10), "vomiting": (60, 55, 80, 85),
        "absent bowel sounds": (10, 10, 25, 40), "fever above 38 C": (45, 40, 30, 15),
        "abdominal distension": (15, 10, 30, 80), "anorexia": (80, 50, 55, 50)}),
    ("acute headache", ["SUBARACHNOID_HAEMORRHAGE", "MIGRAINE", "MENINGITIS", "TENSION_HEADACHE"], {
        "thunderclap onset": (75, 5, 5, 5), "photophobia": (35, 80, 70, 15), "neck stiffness": (60, 10, 75, 20),
        "fever above 38 C": (10, 5, 85, 5), "nausea": (70, 75, 55, 15), "prior similar episodes": (5, 85, 5, 80),
        "visual aura": (5, 30, 5, 5), "bilateral band-like pain": (10, 10, 10, 75)}),
]


def gen_bayes_dx(seed: int) -> dict:
    rng = random.Random(f"bayes_dx-{seed}")
    for _ in range(2000):
        c = _try_bayes(rng, seed)
        if c:
            return c
    raise RuntimeError("bayes generator failed")


def _post(priors, lik, findings):
    w = list(priors)
    for f, state in findings.items():
        if state == "present":
            w = [wi * lik[i][f] for i, wi in enumerate(w)]
        elif state == "absent":
            w = [wi * (1 - lik[i][f]) for i, wi in enumerate(w)]
    s = sum(w)
    return [100 * x / s for x in w]


def _try_bayes(rng, seed):
    setting, dxs, base = rng.choice(_DX_SETS)
    nd = rng.choice([3, 4])
    keep = sorted(rng.sample(range(4), nd))
    dxs = [dxs[i] for i in keep]
    feats = rng.sample(sorted(base), rng.choice([5, 6]))
    counts = [rng.randint(80, 450) for _ in dxs]
    total = sum(counts)
    priors = [c / total for c in counts]
    lik = [{f: min(95, max(2, base[f][keep[i]] + rng.randint(-10, 10))) / 100 for f in feats} for i in range(nd)]
    states = {}
    for f in feats:
        states[f] = rng.choice(["present", "present", "absent", "absent"])
    na = rng.choice(feats)
    states[na] = "not assessed"
    if "present" not in states.values() or "absent" not in states.values():
        return None
    post = _post(priors, lik, states)
    naive = _post(priors, lik, {f: s for f, s in states.items() if s == "present"})
    order = sorted(range(nd), key=lambda i: -post[i])
    if post[order[0]] - post[order[1]] < 3:
        return None
    if max(abs(a - b) for a, b in zip(post, naive)) < 6:
        return None    # the absent-findings trap must matter
    target = rng.randrange(nd)
    sens, spec = rng.choice([0.85, 0.9, 0.95, 0.97]), rng.choice([0.7, 0.8, 0.85, 0.9])
    test_pos = rng.random() < 0.5
    p = post[target] / 100
    lr = sens / (1 - spec) if test_pos else (1 - sens) / spec
    o = p / (1 - p) * lr
    p2 = 100 * o / (1 + o)
    treat, test_thr = rng.choice([(60, 10), (50, 5), (70, 15), (40, 8)])
    if min(abs(p2 - treat), abs(p2 - test_thr)) < 3:
        return None
    decision = "TREAT" if p2 >= treat else ("NO_FURTHER_TESTING" if p2 <= test_thr else "FURTHER_TESTING")
    dname = lambda d: d.replace("_", " ").lower().replace("copd", "COPD")  # noqa: E731
    hdr = "| Finding | " + " | ".join(dname(d) for d in dxs) + " |"
    sep = "|---|" + "---|" * nd
    rows = "\n".join(f"| {f} | " + " | ".join(f"{int(round(100 * lik[i][f]))}%" for i in range(nd)) + " |" for f in feats)
    pres = [f for f in feats if states[f] == "present"]
    absn = [f for f in feats if states[f] == "absent"]
    sexw = rng.choice(["man", "woman"])
    text = f"""A {rng.randint(22, 79)}-year-old {sexw} presents to the emergency department with {setting}.

Local derivation cohort of {total} patients with this presentation, all of whom had one of these diagnoses: """ + ", ".join(
        f"{dname(d)} {c}" for d, c in zip(dxs, counts)) + f""".

Probability of each finding given the diagnosis (from the same cohort):
{hdr}
{sep}
{rows}

On examination: present: {', '.join(pres)}. Absent: {', '.join(absn)}. {na[0].upper() + na[1:]}: not assessed.

Department method: treat the diagnoses as mutually exclusive and exhaustive, use the cohort frequencies as priors, and assume findings are conditionally independent given the diagnosis (naive Bayes). An absent finding contributes (1 - probability of the finding); a finding that was not assessed contributes nothing.

Then a test for {dname(dxs[target])} (sensitivity {int(sens * 100)}%, specificity {int(spec * 100)}% against all other diagnoses here) comes back {'POSITIVE' if test_pos else 'NEGATIVE'}. Pathway for {dname(dxs[target])}: treat if its probability is {treat}% or more; stop testing for it if {test_thr}% or less; otherwise further testing."""
    qs = [(f"posterior_{d.lower()}_pct", "number", f"Probability of {dname(d)} after the examination, before the test (%)") for d in dxs]
    qs += [
        ("most_likely_before_test", "enum:" + "|".join(dxs), "Most likely diagnosis after the examination"),
        (f"probability_{dxs[target].lower()}_after_test_pct", "number", f"Probability of {dname(dxs[target])} after the test (%)"),
        ("pathway_decision", "enum:TREAT|FURTHER_TESTING|NO_FURTHER_TESTING", "Decision for that diagnosis"),
    ]
    ans = {f"posterior_{d.lower()}_pct": round(post[i], 2) for i, d in enumerate(dxs)}
    ans.update({"most_likely_before_test": dxs[order[0]], f"probability_{dxs[target].lower()}_after_test_pct": round(p2, 2),
                "pathway_decision": decision})
    tol = {k: (0.5, 0) for k, t, _ in qs if t == "number"}
    return _case("bayes_dx", seed, text, qs, ans, tol,
                 {"setting": setting, "naive_most_likely": dxs[max(range(nd), key=lambda i: naive[i])]})


# ====================================================================== formulary
_SYL1 = ["tav", "mel", "cor", "dra", "ves", "pol", "quin", "zer", "lom", "bri", "sar", "nef", "hal", "ox", "pex", "rul"]
_SYL2 = ["or", "an", "il", "e", "u", "a", "i", "o"]
_SYL3 = ["exin", "afib", "tralol", "parone", "vudine", "lazine", "pramet", "dronate", "mectin", "zepam", "tinib", "solide"]
_CYP = ["CYP3A4", "CYP2D6"]


def _drug_names(rng, n):
    out = set()
    while len(out) < n:
        out.add((rng.choice(_SYL1) + rng.choice(_SYL2) + rng.choice(_SYL3)).capitalize())
    return sorted(out)


def gen_formulary(seed: int) -> dict:
    rng = random.Random(f"formulary-{seed}")
    # pick the outcome first so decisions and contraindication reasons are balanced across seeds
    target = rng.choice(["STRONG_INHIBITOR_INTERACTION", "QT_RISK", "RENAL", "ADJUSTED", "ADJUSTED", "AS_INTENDED"])
    want_stopped_active = rng.random() < 0.5
    want_affected = target in ("ADJUSTED", "AS_INTENDED") and rng.random() < 0.6
    for _ in range(50000):
        c = _try_formulary(rng, seed, target)
        if c and (c["meta"]["stopped_still_active"] or c["meta"]["stopped_induction_active"]) != want_stopped_active:
            continue
        if c and want_affected and c["answers"]["current_drug_affected"] == "NONE":
            continue
        if c:
            return c
    raise RuntimeError("formulary generator failed")


def _try_formulary(rng, seed, target):
    names = _drug_names(rng, 11)
    roles = ["sensitive substrate", "strong inhibitor", "moderate inhibitor", "inducer", "-"]
    drugs = {}
    for n in names:
        d = {e: rng.choice(roles + ["-", "-"]) for e in _CYP}
        if d["CYP3A4"] != "-" and d["CYP2D6"] != "-" and rng.random() < 0.7:
            d[rng.choice(_CYP)] = "-"
        strength = rng.choice([5, 10, 20, 25, 50])
        d.update({
            "qt": rng.choice([0, 0, 0, 1, 1, 2]),
            "sero": rng.random() < 0.3,
            "renal": rng.choice([None, None, ("reduce", rng.choice([30, 45, 60])), ("avoid", rng.choice([15, 30]))]),
            "half_life": rng.choice([6, 12, 18, 24, 36, 48, 72]),
            "strength": strength,
            "max": strength * rng.choice([8, 10, 12, 16]),
        })
        drugs[n] = d
    qt_ecg, qt_contra = rng.choice([(4, 6), (3, 5), (4, 7)])
    ind_days = rng.choice([14, 21])
    egfr = rng.randint(18, 95)
    new = rng.choice(names)
    current = rng.sample([n for n in names if n != new], rng.randint(4, 5))
    stopped = rng.choice([n for n in names if n != new and n not in current])
    days_ago = rng.randint(2, 25)
    nd = drugs[new]
    intended = nd["strength"] * rng.choice([2, 3, 4, 6])
    cur_dose = {n: drugs[n]["strength"] * rng.choice([1, 2, 3, 4]) for n in current}

    sd = drugs[stopped]
    hours_ago = days_ago * 24

    def stopped_active_for(prop_role):
        if prop_role == "inducer":
            return days_ago < ind_days
        return hours_ago < 5 * sd["half_life"]

    def active_roles(enzyme, include_new: bool):
        roles_ = [drugs[n][enzyme] for n in current]
        if sd[enzyme] != "-" and stopped_active_for(sd[enzyme]):
            roles_.append(sd[enzyme])
        if include_new:
            roles_.append(nd[enzyme])
        return roles_

    stopped_counts = hours_ago < 5 * sd["half_life"]
    qt_total = sum(drugs[n]["qt"] for n in current) + nd["qt"] + (sd["qt"] if stopped_counts else 0)
    sero_n = sum(drugs[n]["sero"] for n in current) + nd["sero"] + (sd["sero"] if stopped_counts else 0)

    reasons = []
    factor = 1.0
    for e in _CYP:
        if nd[e] == "sensitive substrate":
            others = active_roles(e, include_new=False)
            if "strong inhibitor" in others:
                reasons.append("STRONG_INHIBITOR_INTERACTION")
            if "moderate inhibitor" in others:
                factor *= 0.5
            if "inducer" in others:
                factor *= 2
    if qt_total >= qt_contra:
        reasons.append("QT_RISK")
    if nd["renal"] and nd["renal"][0] == "avoid" and egfr < nd["renal"][1]:
        reasons.append("RENAL")
    if nd["renal"] and nd["renal"][0] == "reduce" and egfr < nd["renal"][1]:
        factor *= 0.5
    if len(reasons) > 1:
        return None
    # margins: keep eGFR away from renal cut-offs and stopped-drug windows away from their edges
    if nd["renal"] and abs(egfr - nd["renal"][1]) < 3:
        return None
    if abs(hours_ago - 5 * sd["half_life"]) < 12 or abs(days_ago - ind_days) < 2:
        return None

    if (reasons[0] if reasons else ("ADJUSTED" if factor != 1 else "AS_INTENDED")) != target:
        return None
    if reasons:
        decision, final = "CONTRAINDICATED", 0
        reason = reasons[0]
    else:
        reason = "NONE"
        raw = min(intended * factor, nd["max"])
        final = int(raw // nd["strength"] * nd["strength"])
        if final < nd["strength"]:
            return None
        decision = "PRESCRIBE_AS_INTENDED" if final == intended else "PRESCRIBE_ADJUSTED"

    # effect of the proposed drug on current drugs
    affected = []
    for n in current:
        for e in _CYP:
            if drugs[n][e] == "sensitive substrate" and nd[e] in ("strong inhibitor", "moderate inhibitor", "inducer"):
                affected.append((n, e, nd[e]))
    if len(affected) > 1:
        return None
    if decision == "CONTRAINDICATED":
        affected = []
    if affected:
        n, e, role = affected[0]
        dd = drugs[n]
        if role == "strong inhibitor":
            action, new_dose = "STOP", 0
        else:
            raw = cur_dose[n] * (0.5 if role == "moderate inhibitor" else 2)
            raw = min(raw, dd["max"])
            new_dose = int(raw // dd["strength"] * dd["strength"])
            action = "REDUCE_DOSE" if new_dose < cur_dose[n] else ("INCREASE_DOSE" if new_dose > cur_dose[n] else "NO_CHANGE")
            if new_dose < dd["strength"] or new_dose == cur_dose[n]:
                return None
        aff_name = n
    else:
        aff_name, action, new_dose = "NONE", "NO_CHANGE", 0
    # variety: don't let every case be the trivial path
    if decision == "PRESCRIBE_AS_INTENDED" and not affected and rng.random() < 0.8:
        return None
    if decision == "PRESCRIBE_ADJUSTED" and intended * factor > nd["max"] and rng.random() < 0.5:
        pass   # cap applied: keep

    sd_relevant = sd["CYP3A4"] != "-" or sd["CYP2D6"] != "-" or sd["qt"] or sd["sero"]
    if not sd_relevant:
        return None

    def renal_txt(r):
        if not r:
            return "-"
        return f"halve dose if eGFR < {r[1]}" if r[0] == "reduce" else f"avoid if eGFR < {r[1]}"
    table = ["| Drug | CYP3A4 | CYP2D6 | QT points | Serotonergic | Renal | Half-life (h) | Tablet (mg) | Max daily (mg) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        d = drugs[n]
        table.append(f"| {n} | {d['CYP3A4']} | {d['CYP2D6']} | {d['qt']} | {'yes' if d['sero'] else 'no'} | "
                     f"{renal_txt(d['renal'])} | {d['half_life']} | {d['strength']} | {d['max']} |")
    meds = "\n".join(f"- {n} {cur_dose[n]} mg daily" for n in current)
    text = f"""Closed formulary exercise: the drugs below are fictional; use only the table and rules given.

{chr(10).join(table)}

Interaction rules:
1. A sensitive substrate of an enzyme is contraindicated while any active drug is a strong inhibitor of that same enzyme.
2. While an active drug is a moderate inhibitor of that enzyme, the substrate's daily dose is halved; while an active drug is an inducer of it, the dose is doubled.
3. Adjustments (rule 2, for each enzyme, and renal halving) multiply. Then cap at the maximum daily dose, then round down to a whole multiple of the tablet strength.
4. QT: add the QT points of every active drug, including the proposed one. A total of {qt_ecg} or more requires an ECG before starting; {qt_contra} or more makes the proposed drug contraindicated.
5. Two or more active serotonergic drugs (including the proposed one) trigger a serotonin-syndrome alert; the alert alone does not contraindicate.
6. A stopped drug stays active for enzyme inhibition, QT points and serotonergic effect until 5 half-lives after its last dose. An inducer's induction lasts {ind_days} days after its last dose.
7. Starting the proposed drug also affects current drugs. A current drug that is a sensitive substrate of an enzyme must be stopped if the proposed drug is a strong inhibitor of that enzyme. If the proposed drug is a moderate inhibitor or an inducer of that enzyme, multiply the current daily dose by 0.5 or 2, then cap and round down as in rule 3. Current doses already reflect every other interaction and renal adjustment. If the proposed drug is contraindicated, it is not started and this rule does not apply.

Patient: eGFR {egfr} mL/min/1.73 m2. Current medicines:
{meds}
{stopped} {cur_dose.get(stopped, sd['strength'] * 2)} mg daily was stopped; the last dose was {days_ago} days ago.

Proposed: start {new} {intended} mg daily."""
    enum_names = "|".join(["NONE"] + current)
    qs = [
        ("proposed_drug_decision", "enum:PRESCRIBE_AS_INTENDED|PRESCRIBE_ADJUSTED|CONTRAINDICATED", f"Decision for {new}"),
        ("contraindication_reason", "enum:NONE|STRONG_INHIBITOR_INTERACTION|QT_RISK|RENAL", "Reason if contraindicated, else NONE"),
        ("proposed_daily_dose_mg", "integer", f"Daily dose of {new} to prescribe (0 if contraindicated)"),
        ("total_qt_points", "integer", "Total QT points of all active drugs including the proposed drug"),
        ("ecg_required", "boolean", "Does the QT total reach the ECG threshold in rule 4?"),
        ("serotonin_alert", "boolean", "Counting the proposed drug, is there a serotonin-syndrome alert under rule 5?"),
        ("current_drug_affected", f"enum:{enum_names}", "Current medicine whose use must change because of the proposed drug (rule 7), or NONE"),
        ("current_drug_action", "enum:STOP|REDUCE_DOSE|INCREASE_DOSE|NO_CHANGE", "What happens to that medicine (NO_CHANGE if NONE)"),
        ("current_drug_new_daily_dose_mg", "integer", "Its new daily dose in mg (0 if it must be stopped or if NONE)"),
    ]
    ans = {"proposed_drug_decision": decision, "contraindication_reason": reason, "proposed_daily_dose_mg": final,
           "total_qt_points": qt_total, "ecg_required": qt_total >= qt_ecg, "serotonin_alert": sero_n >= 2,
           "current_drug_affected": aff_name, "current_drug_action": action, "current_drug_new_daily_dose_mg": new_dose}
    return _case("formulary", seed, text, qs, ans, {},
                 {"stopped_still_active": stopped_counts,
                  "stopped_induction_active": "inducer" in (sd["CYP3A4"], sd["CYP2D6"]) and days_ago < ind_days,
                  "decision": decision})


EXPERT_GENERATORS = {"pk_infusion": gen_pk_infusion, "anticoag": gen_anticoag, "dka": gen_dka,
                     "bayes_dx": gen_bayes_dx, "formulary": gen_formulary}
