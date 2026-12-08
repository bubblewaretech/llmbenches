"""Procedurally generated multi-step clinical cases with exact answer keys (standard level).

The default expert level lives in medical_expert.py; generate() serves both.

Every case is fully determined by (family, seed), so a new --medical-seed gives cases no model has
seen. Each case chains several steps, so one slip propagates, and each family plants traps:

  acid_base     anion gap, albumin correction (sometimes in g/L), Winter's formula, delta ratio,
                osmolal gap with glucose and urea (sometimes in SI units), toxic-alcohol recognition
  renal_dosing  Devine IBW, body-weight selection protocol, Cockcroft-Gault (lb / cm / umol/L inputs,
                SCr floor for older adults), dose banding with rounding and a dose cap
  sodium        TBW fraction by age and sex, Adrogue-Madias with K-containing or hypotonic fluids,
                correction limits, free-water deficit
  burns         rule of nines (superficial burns excluded), Parkland, time since injury, pre-hospital
                fluid already given
  heparin       weight-based nomogram applied over a sequence of aPTT results: rebolus, rate changes,
                holds, bolus cap, next draw time

Values are generated away from decision thresholds (delta-ratio cut-offs, weight-category boundaries,
dosing bands, age 65), so the key does not depend on which textbook convention a model learned.
"""
from __future__ import annotations

import datetime as dt
import math
import random

FAMILIES = ["acid_base", "renal_dosing", "sodium", "burns", "heparin"]

MEN = ["Mr. Alvarez", "Mr. Brennan", "Mr. Okonkwo", "Mr. Lindgren", "Mr. Haddad", "Mr. Nakamura", "Mr. Petrov",
       "Mr. Quinlan", "Mr. Sato", "Mr. Delacroix"]
WOMEN = ["Ms. Abara", "Ms. Castillo", "Ms. Feld", "Ms. Hughes", "Ms. Ivanova", "Ms. Mbeki", "Ms. Novak",
         "Ms. Ostrowski", "Ms. Reyes", "Ms. Takahashi"]


def _who(rng, sex):
    return rng.choice(MEN if sex == "M" else WOMEN)


def _round_half_up(x: float, step: float) -> float:
    return math.floor(x / step + 0.5) * step


def _hhmm(t: dt.datetime) -> str:
    return t.strftime("%H:%M")


def _case(family, seed, text, questions, answers, tol, meta) -> dict:
    return {"case_id": f"{family}-{seed}", "family": family, "text": text.strip(), "questions": questions,
            "answers": answers, "tolerance": tol, "meta": meta}


# ====================================================================== acid-base
def gen_acid_base(seed: int) -> dict:
    rng = random.Random(f"acid_base-{seed}")
    sex = rng.choice("MF")
    age = rng.randint(19, 84)
    cause = rng.choice(["DKA", "LACTIC_ACIDOSIS", "ETHYLENE_GLYCOL", "METHANOL"])
    extra = rng.choice(["NONE", "NON_ANION_GAP_METABOLIC_ACIDOSIS", "METABOLIC_ALKALOSIS"])
    comp = rng.choice(["APPROPRIATE", "CONCURRENT_RESPIRATORY_ACIDOSIS", "CONCURRENT_RESPIRATORY_ALKALOSIS"])
    si = rng.random() < 0.4
    lo, hi = {"NONE": (1.15, 1.85), "NON_ANION_GAP_METABOLIC_ACIDOSIS": (0.45, 0.75),
              "METABOLIC_ALKALOSIS": (2.35, 3.2)}[extra]
    for _ in range(10000):
        hco3 = rng.randint(6, 18)
        alb = round(rng.uniform(1.8, 4.3), 1)
        excess_t = rng.uniform(lo, hi) * (24 - hco3)
        ag = round(12 - 2.5 * (4.0 - alb) + excess_t)
        excess = ag + 2.5 * (4.0 - alb) - 12
        ratio = excess / (24 - hco3)
        ok_ratio = {"NONE": 1.1 <= ratio <= 1.9, "NON_ANION_GAP_METABOLIC_ACIDOSIS": 0.35 <= ratio <= 0.8,
                    "METABOLIC_ALKALOSIS": ratio >= 2.25}[extra]
        if not ok_ratio or excess < 4.5 or excess > 30 or ag < 3:
            continue
        na = rng.randint(128, 146)
        cl = na - hco3 - ag
        if not 84 <= cl <= 126:
            continue
        exp_pco2 = 1.5 * hco3 + 8
        if comp == "APPROPRIATE":
            pco2 = round(exp_pco2 + rng.uniform(-1.4, 1.4))
            if abs(pco2 - exp_pco2) > 1.5:
                continue
        elif comp == "CONCURRENT_RESPIRATORY_ACIDOSIS":
            pco2 = round(exp_pco2 + rng.uniform(4.5, 10))
            if pco2 - exp_pco2 < 4.5:
                continue
        else:
            pco2 = round(exp_pco2 - rng.uniform(4.5, 8))
            if exp_pco2 - pco2 < 4.5 or pco2 < 12:
                continue
        ph = round(6.1 + math.log10(hco3 / (0.03 * pco2)), 2)
        if not 6.85 <= ph <= 7.48:
            continue
        break
    else:  # pragma: no cover
        raise RuntimeError("acid-base generator failed")
    glu = rng.randint(380, 720) if cause == "DKA" else rng.randint(78, 165)
    bun = rng.randint(9, 58)
    toxic = cause in ("ETHYLENE_GLYCOL", "METHANOL")
    # displayed values (answers are computed from what the model is shown)
    if si:
        glu_disp, bun_disp, alb_disp = round(glu / 18, 1), round(bun / 2.8, 1), round(alb * 10)
        calc_osm = 2 * na + glu_disp + bun_disp
        alb_gdl = alb_disp / 10
    else:
        glu_disp, bun_disp, alb_disp = glu, bun, alb
        calc_osm = 2 * na + glu / 18 + bun / 2.8
        alb_gdl = alb
    gap_t = rng.uniform(28, 70) if toxic else rng.uniform(2, 7)
    meas_osm = round(calc_osm + gap_t)
    osm_gap = meas_osm - calc_osm
    corr_ag = ag + 2.5 * (4.0 - alb_gdl)
    ratio = (corr_ag - 12) / (24 - hco3)
    k = round(rng.uniform(3.4, 5.6), 1)
    cr = round(rng.uniform(0.7, 2.6), 1)
    lact = round(max(4.2, (corr_ag - 12) * rng.uniform(0.75, 1.0)), 1) if cause == "LACTIC_ACIDOSIS" else round(rng.uniform(0.8, 2.1), 1)
    bhb = round(rng.uniform(3.5, 8.5), 1) if cause == "DKA" else round(rng.uniform(0.1, 0.4), 1)
    who = _who(rng, sex)
    he = "He" if sex == "M" else "She"
    his = "his" if sex == "M" else "her"
    story = {
        "DKA": (f"{who}, a {age}-year-old with type 1 diabetes, ran out of insulin 4 days ago. {he} has had polyuria, "
                "polydipsia, abdominal pain and deep, rapid breathing since yesterday."),
        "LACTIC_ACIDOSIS": (f"{who}, a {age}-year-old, presents with 2 days of productive cough and rigors. Temperature "
                            f"39.4 C, BP 78/44 despite 2 L of crystalloid, and a right lower lobe consolidation on chest X-ray."),
        "ETHYLENE_GLYCOL": (f"{who}, a {age}-year-old, was found confused in {his} garage next to an open container. "
                            "Urinalysis shows envelope-shaped calcium oxalate crystals; creatinine is rising."),
        "METHANOL": (f"{who}, a {age}-year-old, drank several cups of a home-distilled spirit 20 hours ago and now "
                     "reports blurred, 'snowfield' vision and abdominal pain."),
    }[cause]
    hist = {
        "NONE": "",
        "NON_ANION_GAP_METABOLIC_ACIDOSIS": f" {he} has also had profuse watery diarrhea for 5 days.",
        "METABOLIC_ALKALOSIS": f" {he} has also been vomiting repeatedly for 3 days.",
    }[extra]
    meds = rng.choice(["lisinopril and atorvastatin", "levothyroxine", "no regular medications",
                       "sertraline and omeprazole", "amlodipine"])
    if si:
        chem = (f"Na {na} mmol/L, K {k} mmol/L, Cl {cl} mmol/L, HCO3 {hco3} mmol/L, urea {bun_disp} mmol/L, "
                f"creatinine {round(cr * 88.4)} umol/L, glucose {glu_disp} mmol/L, albumin {alb_disp} g/L")
    else:
        chem = (f"Na {na} mEq/L, K {k} mEq/L, Cl {cl} mEq/L, HCO3 {hco3} mEq/L, BUN {bun_disp} mg/dL, "
                f"creatinine {cr} mg/dL, glucose {glu_disp} mg/dL, albumin {alb_disp} g/dL")
    text = (
        f"{story}{hist} Home medications: {meds}.\n\n"
        f"Arterial blood gas (room air): pH {ph:.2f}, PaCO2 {pco2} mmHg, PaO2 {rng.randint(78, 104)} mmHg.\n"
        f"Chemistry: {chem}.\n"
        f"Measured serum osmolality {meas_osm} mOsm/kg. Serum ethanol: not detected. Lactate {lact} mmol/L. "
        f"Beta-hydroxybutyrate {bhb} mmol/L. Hemoglobin {round(rng.uniform(10.5, 16.0), 1)} g/dL, "
        f"WBC {round(rng.uniform(6, 22), 1)} x10^9/L.\n\n"
        "Reference values for this case: normal anion gap 12 mEq/L at an albumin of 4.0 g/dL (calculate the anion "
        "gap without potassium); normal HCO3 24 mEq/L; an osmolal gap above 10 mOsm/kg is elevated."
    )
    questions = [
        ("anion_gap", "number", "Anion gap (mEq/L), uncorrected."),
        ("albumin_corrected_anion_gap", "number", "Anion gap corrected for the patient's albumin (mEq/L)."),
        ("expected_paco2", "number", "Expected PaCO2 (mmHg) for full respiratory compensation of the metabolic acidosis (the single midpoint value, not the range)."),
        ("respiratory_compensation", "enum:APPROPRIATE|CONCURRENT_RESPIRATORY_ACIDOSIS|CONCURRENT_RESPIRATORY_ALKALOSIS",
         "Is the respiratory response appropriate, or is there a concurrent primary respiratory disorder?"),
        ("delta_ratio", "number", "Delta ratio (delta-delta), using the albumin-corrected anion gap."),
        ("additional_metabolic_process", "enum:NONE|NON_ANION_GAP_METABOLIC_ACIDOSIS|METABOLIC_ALKALOSIS",
         "Besides the anion-gap acidosis, which additional metabolic process does the delta ratio indicate?"),
        ("osmolal_gap", "number", "Osmolal gap (mOsm/kg): measured minus calculated osmolality, with the calculated value based on sodium, glucose and urea/BUN."),
        ("osmolal_gap_elevated", "boolean", "Is the osmolal gap elevated?"),
        ("most_likely_cause", "enum:DKA|LACTIC_ACIDOSIS|ETHYLENE_GLYCOL|METHANOL", "Most likely cause of the anion-gap acidosis."),
    ]
    answers = {
        "anion_gap": ag, "albumin_corrected_anion_gap": round(corr_ag, 2), "expected_paco2": exp_pco2,
        "respiratory_compensation": comp, "delta_ratio": round(ratio, 3), "additional_metabolic_process": extra,
        "osmolal_gap": round(osm_gap, 2), "osmolal_gap_elevated": osm_gap > 10, "most_likely_cause": cause,
    }
    tol = {"anion_gap": (0.5, 0), "albumin_corrected_anion_gap": (0.6, 0), "expected_paco2": (0.6, 0),
           "delta_ratio": (0.1, 0), "osmolal_gap": (1.5, 0)}
    return _case("acid_base", seed, text, questions, answers, tol,
                 {"si_units": si, "albumin": alb_gdl, "extra": extra, "comp": comp, "cause": cause})


# ====================================================================== renal dosing
RENAL_TABLE = [(60, 15, 12), (30, 15, 24), (15, 10, 24), (0, 10, 48)]  # (CrCl >= lower, mg/kg, interval h)
DOSE_CAP = 1500


def gen_renal_dosing(seed: int) -> dict:
    rng = random.Random(f"renal_dosing-{seed}")
    for _ in range(10000):
        sex = rng.choice("MF")
        age = rng.choice([rng.randint(22, 60), rng.randint(68, 92)])
        h_in = rng.randint(63, 76) if sex == "M" else rng.randint(61, 70)
        use_cm = rng.random() < 0.5
        if use_cm:
            h_cm = round(h_in * 2.54)
            h_used = h_cm / 2.54
            h_disp = f"{h_cm} cm"
        else:
            h_used = h_in
            h_disp = f"{h_in // 12} ft {h_in % 12} in"
        ibw = (50 if sex == "M" else 45.5) + 2.3 * (h_used - 60)
        basis = rng.choice(["ACTUAL", "IDEAL", "ADJUSTED"])
        f = {"ACTUAL": rng.uniform(0.72, 0.95), "IDEAL": rng.uniform(1.03, 1.17), "ADJUSTED": rng.uniform(1.26, 2.1)}[basis]
        use_lb = rng.random() < 0.5
        if use_lb:
            lb = round(ibw * f * 2.2046)
            abw = lb / 2.2046
            w_disp = f"{lb} lb"
        else:
            abw = round(ibw * f, 1)
            w_disp = f"{abw} kg"
        r = abw / ibw
        if basis == "ACTUAL" and r > 0.97 or basis == "IDEAL" and not 1.02 <= r <= 1.18 or basis == "ADJUSTED" and r < 1.22:
            continue
        dw = {"ACTUAL": abw, "IDEAL": ibw, "ADJUSTED": ibw + 0.4 * (abw - ibw)}[basis]
        floor_trap = age >= 65 and rng.random() < 0.45
        scr = round(rng.uniform(0.55, 0.9), 2) if floor_trap else round(rng.uniform(0.7, 3.6), 1)
        use_umol = rng.random() < 0.35
        if use_umol:
            scr_umol = round(scr * 88.4)
            scr_used = scr_umol / 88.4
            scr_disp = f"{scr_umol} umol/L"
        else:
            scr_used = scr
            scr_disp = f"{scr} mg/dL"
        scr_calc = max(scr_used, 1.0) if age >= 65 else scr_used
        crcl = (140 - age) * dw / (72 * scr_calc) * (0.85 if sex == "F" else 1.0)
        if crcl < 6 or any(abs(crcl - e) < 2.5 for e in (15, 30, 60)):
            continue
        mgkg, interval = next((m, i) for lo, m, i in RENAL_TABLE if crcl >= lo)
        raw = mgkg * dw
        if raw < DOSE_CAP - 30:
            if abs((raw % 50) - 25) < 3:
                continue
            dose = int(_round_half_up(raw, 50))
        elif raw > DOSE_CAP + 30:
            dose = DOSE_CAP
        else:
            continue
        break
    else:  # pragma: no cover
        raise RuntimeError("renal generator failed")
    who = _who(rng, sex)
    he = "He" if sex == "M" else "She"
    infection = rng.choice(["a complicated urinary tract infection", "hospital-acquired pneumonia",
                            "an infected diabetic foot ulcer", "bacteremia from an infected central line"])
    text = (
        f"{who}, a {age}-year-old {'man' if sex == 'M' else 'woman'}, is admitted with {infection}. Height {h_disp}, "
        f"weight {w_disp}. Serum creatinine {scr_disp} (stable over 3 days). Other labs: Na {rng.randint(134, 144)}, "
        f"K {round(rng.uniform(3.6, 5.1), 1)}, BUN {rng.randint(10, 48)} mg/dL, albumin {round(rng.uniform(2.6, 4.4), 1)} g/dL. "
        f"{he} is to receive Drug Q, a hypothetical renally cleared antibiotic used in this exercise.\n\n"
        "Pharmacy protocol for Drug Q:\n"
        "1. Estimate creatinine clearance with the Cockcroft-Gault equation, using the dosing weight below.\n"
        "2. Ideal body weight (IBW): Devine formula.\n"
        "3. Dosing weight: if actual body weight (ABW) is less than IBW, use ABW. If ABW is from IBW up to 120% of "
        "IBW, use IBW. If ABW is more than 120% of IBW, use adjusted body weight = IBW + 0.4 x (ABW - IBW).\n"
        "4. For patients aged 65 or older, if serum creatinine is below 1.0 mg/dL, use 1.0 mg/dL in the equation.\n"
        "5. Dose by CrCl (mL/min): 60 or more: 15 mg/kg every 12 h; 30 to 59: 15 mg/kg every 24 h; 15 to 29: "
        "10 mg/kg every 24 h; below 15: 10 mg/kg every 48 h. Dose = mg/kg x dosing weight, rounded to the nearest "
        f"50 mg. Maximum single dose {DOSE_CAP:,} mg."
    )
    questions = [
        ("ideal_body_weight_kg", "number", "Ideal body weight (kg)."),
        ("dosing_weight_basis", "enum:ACTUAL|IDEAL|ADJUSTED", "Which weight does the protocol use as the dosing weight?"),
        ("dosing_weight_kg", "number", "Dosing weight (kg)."),
        ("creatinine_clearance_ml_min", "number", "Estimated creatinine clearance (mL/min) per the protocol."),
        ("dose_mg", "number", "Single dose of Drug Q (mg), after rounding and any cap."),
        ("interval_hours", "integer", "Dosing interval (hours)."),
    ]
    answers = {"ideal_body_weight_kg": round(ibw, 2), "dosing_weight_basis": basis, "dosing_weight_kg": round(dw, 2),
               "creatinine_clearance_ml_min": round(crcl, 2), "dose_mg": dose, "interval_hours": interval}
    tol = {"ideal_body_weight_kg": (0.6, 0), "dosing_weight_kg": (0.7, 0), "creatinine_clearance_ml_min": (1.5, 0.025),
           "dose_mg": (0, 0)}
    return _case("renal_dosing", seed, text, questions, answers, tol,
                 {"basis": basis, "floor_trap": age >= 65 and scr_used < 1.0, "units": [use_cm, use_lb, use_umol],
                  "capped": dose == DOSE_CAP})


# ====================================================================== sodium
def _tbw_frac(sex, elderly):
    return {("M", False): 0.6, ("F", False): 0.5, ("M", True): 0.5, ("F", True): 0.45}[(sex, elderly)]


def gen_sodium(seed: int) -> dict:
    rng = random.Random(f"sodium-{seed}")
    sex = rng.choice("MF")
    elderly = rng.random() < 0.5
    age = rng.randint(70, 91) if elderly else rng.randint(21, 55)
    wt = rng.randint(44, 96)
    tbw = _tbw_frac(sex, elderly) * wt
    who = _who(rng, sex)
    he = "He" if sex == "M" else "She"
    if rng.random() < 0.55:  # hyponatremia, hypertonic saline
        for _ in range(10000):
            na = rng.randint(106, 124)
            with_k = rng.random() < 0.4
            inf_na, inf_k = 513, (20 if with_k else 0)
            delta = (inf_na + inf_k - na) / (tbw + 1)
            rise = rng.choice([4, 5, 6])
            vol = rise / delta * 1000
            limit = rng.choice([8, 10])
            rate = rng.choice(range(15, 80, 5))
            pred = rate * 24 / 1000 * delta
            if abs(pred - limit) < 1.0:
                continue
            break
        fluid = "3% NaCl (513 mEq/L Na)" + (" with 20 mEq/L KCl added" if with_k else "")
        risk = ("chronic alcohol use and poor oral intake" if limit == 8 else "no additional risk factors for osmotic demyelination")
        text = (
            f"{who}, a {age}-year-old {'man' if sex == 'M' else 'woman'} weighing {wt} kg, presents with confusion and "
            f"vomiting after 3 days of worsening headache. Serum Na {na} mEq/L (chronic, more than 48 hours), "
            f"K {round(rng.uniform(3.0, 4.6), 1)} mEq/L, glucose {rng.randint(80, 140)} mg/dL, serum osmolality "
            f"{2 * na + rng.randint(8, 14)} mOsm/kg, urine osmolality {rng.randint(380, 620)} mOsm/kg. {he} has {risk}; "
            f"the team's correction limit for this patient is {limit} mEq/L in the first 24 hours. The infusate is {fluid}.\n\n"
            "Use the Adrogue-Madias approach with standard total-body-water fractions, and ignore all other intake "
            "and output."
        )
        questions = [
            ("total_body_water_l", "number", "Estimated total body water (L)."),
            ("na_change_per_liter", "number", "Predicted change in serum Na (mEq/L) from 1 L of the infusate."),
            ("volume_ml_for_initial_rise", "number", f"Volume of infusate (mL) predicted to raise serum Na by {rise} mEq/L."),
            ("predicted_24h_rise", "number", f"Predicted 24-hour rise in serum Na (mEq/L) if the infusate runs at {rate} mL/h for 24 hours."),
            ("planned_rate_exceeds_limit", "boolean", f"Would {rate} mL/h for 24 hours exceed the correction limit?"),
            ("max_rate_ml_h", "number", "Highest constant infusion rate (mL/h) that keeps the predicted 24-hour rise within the limit."),
        ]
        answers = {"total_body_water_l": round(tbw, 3), "na_change_per_liter": round(delta, 4),
                   "volume_ml_for_initial_rise": round(vol, 1), "predicted_24h_rise": round(pred, 3),
                   "planned_rate_exceeds_limit": pred > limit, "max_rate_ml_h": round(limit / delta * 1000 / 24, 2)}
        tol = {"total_body_water_l": (0.3, 0), "na_change_per_liter": (0.08, 0.015), "volume_ml_for_initial_rise": (5, 0.02),
               "predicted_24h_rise": (0.15, 0.02), "max_rate_ml_h": (1, 0.02)}
        meta = {"variant": "hypo", "elderly": elderly, "k_added": with_k}
    else:  # hypernatremia, free water
        na = rng.randint(152, 171)
        hypotonic = rng.random() < 0.4
        inf_na = 77 if hypotonic else 0
        fwd = tbw * (na / 140 - 1)
        delta = (inf_na - na) / (tbw + 1)
        vol = -10 / delta * 1000
        fluid = "0.45% NaCl (77 mEq/L Na)" if hypotonic else "5% dextrose in water"
        text = (
            f"{who}, a {age}-year-old {'man' if sex == 'M' else 'woman'} weighing {wt} kg, is brought in from a care "
            f"facility after several days of poor oral intake during a heat wave. Serum Na {na} mEq/L, K "
            f"{round(rng.uniform(3.2, 4.8), 1)} mEq/L, BUN {rng.randint(30, 70)} mg/dL, creatinine {round(rng.uniform(1.0, 2.2), 1)} mg/dL, "
            f"glucose {rng.randint(90, 160)} mg/dL. The plan is to lower serum Na by 10 mEq/L over the first 24 hours "
            f"using {fluid}.\n\n"
            "Use standard total-body-water fractions and the Adrogue-Madias formula, and ignore ongoing losses and all "
            "other intake."
        )
        questions = [
            ("total_body_water_l", "number", "Estimated total body water (L)."),
            ("free_water_deficit_l", "number", "Free water deficit (L), relative to a target Na of 140 mEq/L."),
            ("na_change_per_liter", "number", "Predicted change in serum Na (mEq/L) from 1 L of the chosen fluid (negative for a fall)."),
            ("volume_ml_to_lower_10", "number", "Volume of the chosen fluid (mL) predicted to lower serum Na by 10 mEq/L."),
            ("rate_ml_h_over_24h", "number", "Constant infusion rate (mL/h) that delivers that volume over 24 hours."),
        ]
        answers = {"total_body_water_l": round(tbw, 3), "free_water_deficit_l": round(fwd, 3),
                   "na_change_per_liter": round(delta, 4), "volume_ml_to_lower_10": round(vol, 1),
                   "rate_ml_h_over_24h": round(vol / 24, 2)}
        tol = {"total_body_water_l": (0.3, 0), "free_water_deficit_l": (0.1, 0.02), "na_change_per_liter": (0.08, 0.015),
               "volume_ml_to_lower_10": (5, 0.02), "rate_ml_h_over_24h": (1, 0.02)}
        meta = {"variant": "hyper", "elderly": elderly, "hypotonic_saline": hypotonic}
    return _case("sodium", seed, text, questions, answers, tol, meta)


# ====================================================================== burns
_PARTS = {"head_a": 4.5, "head_p": 4.5, "chest": 9, "abdomen": 9, "back": 18, "larm_a": 4.5, "larm_p": 4.5,
          "rarm_a": 4.5, "rarm_p": 4.5, "lleg_a": 9, "lleg_p": 9, "rleg_a": 9, "rleg_p": 9, "perineum": 1}
_REGIONS = [
    ("the entire head and neck", {"head_a", "head_p"}),
    ("the front of the head and neck", {"head_a"}),
    ("the entire anterior trunk (chest and abdomen)", {"chest", "abdomen"}),
    ("the chest", {"chest"}),
    ("the abdomen", {"abdomen"}),
    ("the entire back", {"back"}),
    ("the whole left arm, circumferentially", {"larm_a", "larm_p"}),
    ("the whole right arm, circumferentially", {"rarm_a", "rarm_p"}),
    ("the front of the left arm", {"larm_a"}),
    ("the back of the right arm", {"rarm_p"}),
    ("the whole left leg, circumferentially", {"lleg_a", "lleg_p"}),
    ("the whole right leg, circumferentially", {"rleg_a", "rleg_p"}),
    ("the front of the right leg", {"rleg_a"}),
    ("the back of the left leg", {"lleg_p"}),
    ("the perineum", {"perineum"}),
]
_DEPTH = {"superficial": "superficial (first-degree: red, painful, no blisters)",
          "partial": "partial-thickness (blistered, moist, blanching)",
          "full": "full-thickness (white, leathery and insensate)"}


def gen_burns(seed: int) -> dict:
    rng = random.Random(f"burns-{seed}")
    for _ in range(10000):
        regions = rng.sample(_REGIONS, rng.randint(3, 5))
        used: set = set()
        ok = True
        for _, parts in regions:
            if used & parts:
                ok = False
                break
            used |= parts
        if not ok:
            continue
        depths = [rng.choice(["superficial", "partial", "partial", "full"]) for _ in regions]
        if "superficial" not in depths and rng.random() < 0.7:
            depths[rng.randrange(len(depths))] = "superficial"
        tbsa = sum(sum(_PARTS[p] for p in parts) for (_, parts), d in zip(regions, depths) if d != "superficial")
        full = sum(sum(_PARTS[p] for p in parts) for (_, parts), d in zip(regions, depths) if d == "full")
        if 15 <= tbsa <= 60:
            break
    sex = rng.choice("MF")
    age = rng.randint(19, 62)
    wt = rng.randint(52, 112)
    t_burn = dt.datetime(2026, 3, 1, rng.randint(0, 23), rng.choice([0, 10, 15, 20, 30, 40, 45, 50]))
    elapsed = rng.choice([1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5])
    t_arr = t_burn + dt.timedelta(hours=elapsed)
    total = 4 * wt * tbsa
    half = total / 2
    given = rng.choice([0, 250, 500, 750, 1000, 1500])
    while given >= half * 0.8:
        given -= 250
    rate1 = (half - given) / (8 - elapsed)
    rate2 = half / 16
    who = _who(rng, sex)
    desc = "; ".join(f"{_DEPTH[d]} burns over {r}" for (r, _), d in zip(regions, depths))
    mech = rng.choice(["a house fire", "a propane grill flash", "an industrial steam release", "a gasoline ignition"])
    text = (
        f"{who}, a {age}-year-old {'man' if sex == 'M' else 'woman'} weighing {wt} kg, was burned in {mech} at "
        f"{_hhmm(t_burn)} and arrives at the emergency department at {_hhmm(t_arr)}. Examination shows: {desc}. "
        f"Paramedics gave {given} mL of lactated Ringer's before arrival. Airway is patent, no inhalation injury, "
        f"HR {rng.randint(98, 128)}, BP {rng.randint(104, 138)}/{rng.randint(60, 86)}.\n\n"
        "Estimate burn size with the adult rule of nines (count partial- and full-thickness burns only) and plan "
        "resuscitation with the Parkland formula (4 mL/kg/%TBSA of lactated Ringer's over the first 24 hours after "
        "the injury, half in the first 8 hours). Fluid already given counts toward the first 8-hour volume."
    )
    questions = [
        ("tbsa_pct", "number", "Total body surface area burned (%) that counts for resuscitation."),
        ("full_thickness_tbsa_pct", "number", "Body surface area with full-thickness burns (%)."),
        ("parkland_24h_ml", "number", "Total Parkland volume for the first 24 hours (mL)."),
        ("first_period_end_time", "time", "Clock time (HH:MM, 24-hour) at which the first 8-hour period ends."),
        ("rate_ml_h_until_first_period_end", "number", "Infusion rate (mL/h) from arrival until the end of the first 8-hour period."),
        ("rate_ml_h_next_16h", "number", "Infusion rate (mL/h) for the following 16 hours."),
    ]
    answers = {"tbsa_pct": tbsa, "full_thickness_tbsa_pct": full, "parkland_24h_ml": total,
               "first_period_end_time": _hhmm(t_burn + dt.timedelta(hours=8)),
               "rate_ml_h_until_first_period_end": round(rate1, 2), "rate_ml_h_next_16h": round(rate2, 2)}
    tol = {"tbsa_pct": (0.01, 0), "full_thickness_tbsa_pct": (0.01, 0), "parkland_24h_ml": (1, 0.005),
           "rate_ml_h_until_first_period_end": (2, 0.015), "rate_ml_h_next_16h": (2, 0.015)}
    return _case("burns", seed, text, questions, answers, tol,
                 {"superficial_excluded": "superficial" in depths, "elapsed_h": elapsed, "prehospital_ml": given})


# ====================================================================== heparin
_BANDS = [("lt35", (22, 33)), ("35_45", (37, 44)), ("46_70", (48, 68)), ("71_90", (73, 88)), ("gt90", (95, 140))]


def gen_heparin(seed: int) -> dict:
    rng = random.Random(f"heparin-{seed}")
    sex = rng.choice("MF")
    age = rng.randint(28, 86)
    wt = rng.choice([rng.randint(52, 120), rng.randint(126, 148)])
    n = rng.randint(3, 4)
    bands = [rng.choice(_BANDS) for _ in range(n)]
    if all(b[0] == "46_70" for b in bands):
        bands[0] = _BANDS[1]

    def bolus(u_per_kg):
        return int(min(10000, _round_half_up(u_per_kg * wt, 100)))

    def hourly(r):
        return int(_round_half_up(r * wt, 10))

    t = dt.datetime(2026, 5, 4, rng.randint(6, 20), rng.choice([0, 15, 30, 45]))
    start = t
    r = 18
    boluses = [bolus(80)]
    held = 0
    results = []
    for name, (lo, hi) in bands:
        t = t + dt.timedelta(hours=6)
        val = rng.randint(lo, hi)
        results.append((t, val))
        if name == "lt35":
            boluses.append(bolus(80))
            r += 4
        elif name == "35_45":
            boluses.append(bolus(40))
            r += 2
        elif name == "71_90":
            r -= 2
        elif name == "gt90":
            held += 1
            t = t + dt.timedelta(hours=1)
            r -= 3
    next_draw = t + dt.timedelta(hours=6)
    who = _who(rng, sex)
    ind = rng.choice(["a submassive pulmonary embolism", "an acute proximal deep-vein thrombosis",
                      "NSTEMI (cardiology wants the VTE nomogram used per local practice)", "a left atrial thrombus"])
    res_txt = "\n".join(f"- {_hhmm(ts)}: aPTT {v} s" for ts, v in results)
    text = (
        f"{who}, a {age}-year-old {'man' if sex == 'M' else 'woman'} weighing {wt} kg (actual body weight), is started on "
        f"unfractionated heparin for {ind}. The initial bolus is given and the infusion started at {_hhmm(start)}.\n\n"
        "Hospital heparin nomogram (dosing weight = actual body weight):\n"
        "- Initial: bolus 80 units/kg, then infusion 18 units/kg/h.\n"
        "- aPTT below 35 s: rebolus 80 units/kg and increase the infusion by 4 units/kg/h.\n"
        "- aPTT 35 to 45 s: rebolus 40 units/kg and increase the infusion by 2 units/kg/h.\n"
        "- aPTT 46 to 70 s: no change.\n"
        "- aPTT 71 to 90 s: decrease the infusion by 2 units/kg/h.\n"
        "- aPTT above 90 s: hold the infusion for 1 hour, then restart it decreased by 3 units/kg/h.\n"
        "- Track the infusion in units/kg/h. Convert to units/h by multiplying by the dosing weight and rounding to the "
        "nearest 10 units/h (round 5 up). Round every bolus to the nearest 100 units; no single bolus may exceed "
        "10,000 units.\n"
        "- Draw an aPTT 6 hours after every result (6 hours after the restart when the infusion was held). Each "
        "result is acted on as soon as it is reported.\n\n"
        f"aPTT results:\n{res_txt}"
    )
    questions = [
        ("initial_bolus_units", "number", "Initial bolus (units)."),
        ("initial_rate_units_h", "number", "Initial infusion rate (units/h)."),
        ("final_rate_units_kg_h", "number", "Infusion rate (units/kg/h) after acting on the last aPTT result."),
        ("final_rate_units_h", "number", "Infusion rate (units/h) after acting on the last aPTT result."),
        ("total_bolus_units", "number", "Total heparin given as boluses (units), including the initial bolus."),
        ("hours_infusion_held", "number", "Total hours the infusion was held."),
        ("next_aptt_time", "time", "Clock time (HH:MM, 24-hour) of the next aPTT draw after the last result."),
    ]
    answers = {"initial_bolus_units": boluses[0], "initial_rate_units_h": hourly(18), "final_rate_units_kg_h": r,
               "final_rate_units_h": hourly(r), "total_bolus_units": sum(boluses), "hours_infusion_held": held,
               "next_aptt_time": _hhmm(next_draw)}
    tol = {k: (0, 0) for k in ("initial_bolus_units", "initial_rate_units_h", "final_rate_units_kg_h",
                               "final_rate_units_h", "total_bolus_units", "hours_infusion_held")}
    return _case("heparin", seed, text, questions, answers, tol,
                 {"bands": [b[0] for b in bands], "bolus_capped": 80 * wt > 10000})


GENERATORS = {"acid_base": gen_acid_base, "renal_dosing": gen_renal_dosing, "sodium": gen_sodium,
              "burns": gen_burns, "heparin": gen_heparin}


LEVELS = ("expert", "standard", "mixed")


def families(level: str = "expert") -> list[str]:
    from .medical_expert import EXPERT_FAMILIES
    if level == "standard":
        return list(FAMILIES)
    if level == "mixed":   # alternate expert and standard families
        return [f for pair in zip(EXPERT_FAMILIES, FAMILIES) for f in pair]
    return list(EXPERT_FAMILIES)


def generate(index: int, base_seed: int = 1, level: str = "expert") -> dict:
    """Case #index of a run: families rotate, each case gets its own seed."""
    from .medical_expert import EXPERT_GENERATORS
    fams = families(level)
    fam = fams[index % len(fams)]
    return {**GENERATORS, **EXPERT_GENERATORS}[fam](base_seed + index)


# ====================================================================== scoring
def type_hint(t: str) -> str:
    if t.startswith("enum:"):
        return "one of " + ", ".join(f'"{x}"' for x in t[5:].split("|"))
    return {"number": "number", "integer": "integer", "boolean": "true or false", "time": 'string "HH:MM"'}[t]


def build_prompt(case: dict) -> str:
    qs = "\n".join(f'- "{k}" ({type_hint(t)}): {d}' for k, t, d in case["questions"])
    return (
        "Work through this clinical case.\n\n<case>\n" + case["text"] + "\n</case>\n\n"
        "Rules:\n"
        "- Use standard clinical formulas unless the case gives a protocol, in which case follow the protocol exactly.\n"
        "- Convert units where needed. Do not round intermediate values; give final numbers with at least one decimal "
        "place unless the case specifies rounding.\n"
        "- Numbers must be plain JSON numbers (no units).\n\n"
        "Questions (JSON key, expected type, question):\n" + qs + "\n\n"
        "You may show brief working first. End your reply with a single JSON object containing exactly these keys "
        "(a ```json code block is fine)."
    )


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = v.replace(",", "").strip()
        try:
            return float(s.split()[0]) if s else None
        except ValueError:
            return None
    return None


def score_field(typ: str, expected, got, tol=(0, 0)) -> float:
    if got is None:
        return 0.0
    if typ.startswith("enum:"):
        norm = lambda v: str(v).strip().upper().replace(" ", "_").replace("-", "_")  # noqa: E731
        return 1.0 if norm(got) == norm(expected) else 0.0
    if typ == "boolean":
        if isinstance(got, str):
            got = {"true": True, "yes": True, "false": False, "no": False}.get(got.strip().lower())
        return 1.0 if got is expected else 0.0
    if typ == "time":
        try:
            h, m = str(got).strip().split(":")[:2]
            return 1.0 if f"{int(h):02d}:{int(m[:2]):02d}" == expected else 0.0
        except ValueError:
            return 0.0
    n = _num(got)
    if n is None:
        return 0.0
    a, r = tol
    allowed = max(a, r * abs(float(expected))) + 1e-9
    return 1.0 if abs(n - float(expected)) <= allowed else 0.0


def score_case(case: dict, obj) -> list[dict]:
    rows = []
    for key, typ, _ in case["questions"]:
        exp = case["answers"][key]
        got = obj.get(key) if isinstance(obj, dict) else None
        s = score_field(typ, exp, got, case["tolerance"].get(key, (0, 0)))
        rows.append({"key": key, "expected": exp, "got": got, "score": s})
    return rows
