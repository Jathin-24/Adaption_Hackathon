"""Synthetic tabular datasets with controlled messiness and traps.

Why synthetic: it gives unlimited variety with a known ground truth. Real
datasets (build_bank.py) are used alongside it and make up the headline test
set. Whole domains are held out for testing, so the model never sees a test
domain during training.
"""
import numpy as np
import pandas as pd

NUM = ("int", "float")

DOMAINS = {
    "churn": dict(task="classification", target="churn", labels=["No", "Yes"], pos_rate=(0.12, 0.40), feats=[
        ("tenure_months", "int", 1, 72), ("monthly_charges", "float", 20, 120),
        ("contract", "cat", ["month-to-month", "one year", "two year"]),
        ("payment_method", "cat", ["credit card", "bank transfer", "electronic check", "mailed check"]),
        ("support_calls", "int", 0, 10), ("region", "cat", ["north", "south", "east", "west"]),
        ("age", "int", 18, 80)]),
    "loan_default": dict(task="classification", target="defaulted", labels=[0, 1], pos_rate=(0.08, 0.30), feats=[
        ("annual_income", "float", 15000, 200000), ("loan_amount", "float", 1000, 60000),
        ("credit_score", "int", 300, 850), ("employment_years", "int", 0, 35),
        ("home_ownership", "cat", ["rent", "own", "mortgage"]),
        ("purpose", "cat", ["car", "education", "home", "business", "medical"]),
        ("dti_ratio", "float", 0, 45)]),
    "student_pass": dict(task="classification", target="passed", labels=["fail", "pass"], pos_rate=(0.5, 0.8), feats=[
        ("study_hours_week", "float", 0, 40), ("attendance_pct", "float", 40, 100),
        ("prior_gpa", "float", 1.5, 4.0), ("assignments_submitted", "int", 0, 20),
        ("tutoring", "cat", ["yes", "no"]),
        ("parental_education", "cat", ["school", "college", "postgraduate"]),
        ("sleep_hours", "float", 4, 10)]),
    "attrition": dict(task="classification", target="left_company", labels=["no", "yes"], pos_rate=(0.10, 0.35), feats=[
        ("years_at_company", "int", 0, 25), ("monthly_income", "float", 2000, 15000),
        ("overtime", "cat", ["yes", "no"]), ("job_level", "int", 1, 5),
        ("department", "cat", ["sales", "engineering", "hr", "finance", "support"]),
        ("satisfaction_score", "int", 1, 10), ("distance_from_home_km", "float", 1, 60)]),
    "segment": dict(task="classification", target="customer_segment", labels=["budget", "standard", "premium", "vip"], feats=[
        ("annual_spend", "float", 100, 20000), ("visits_per_month", "int", 0, 30),
        ("avg_basket", "float", 5, 400), ("loyalty_years", "int", 0, 15),
        ("channel", "cat", ["store", "web", "app", "phone"])]),
    "house_price": dict(task="regression", target="sale_price", base=250000, rnd=0, feats=[
        ("area_sqft", "float", 500, 4500), ("bedrooms", "int", 1, 6), ("bathrooms", "int", 1, 4),
        ("year_built", "int", 1950, 2022),
        ("neighborhood", "cat", ["downtown", "suburb", "riverside", "old town", "tech park"]),
        ("garage", "cat", ["yes", "no"]), ("distance_to_center_km", "float", 0.5, 30)]),
    "salary": dict(task="regression", target="annual_salary", base=60000, rnd=0, feats=[
        ("years_experience", "int", 0, 35),
        ("education_level", "cat", ["bachelor", "master", "phd", "diploma"]),
        ("job_role", "cat", ["analyst", "developer", "manager", "designer", "tester"]),
        ("city", "cat", ["hyderabad", "bengaluru", "pune", "chennai", "delhi"]),
        ("remote", "cat", ["yes", "no", "hybrid"]), ("certifications", "int", 0, 6)]),
    "delivery_time": dict(task="regression", target="delivery_minutes", base=35, rnd=1, feats=[
        ("distance_km", "float", 0.5, 25), ("order_items", "int", 1, 15),
        ("traffic_level", "cat", ["low", "medium", "high"]),
        ("weather", "cat", ["clear", "rain", "fog"]), ("hour_of_day", "int", 0, 23),
        ("vehicle_type", "cat", ["bike", "scooter", "car"])]),
    "energy": dict(task="regression", target="energy_kwh", base=420, rnd=1, feats=[
        ("temperature_c", "float", -5, 42), ("humidity_pct", "float", 15, 95),
        ("occupants", "int", 1, 40), ("floor_area_m2", "float", 40, 900),
        ("building_type", "cat", ["office", "home", "retail", "school"]),
        ("day_type", "cat", ["weekday", "weekend", "holiday"])]),
    # ---- held-out test domains (never used for training) ----
    "fraud": dict(task="classification", target="is_fraud", labels=[0, 1], pos_rate=(0.02, 0.08), feats=[
        ("amount", "float", 1, 5000),
        ("merchant_category", "cat", ["grocery", "travel", "electronics", "fuel", "dining", "online"]),
        ("hour", "int", 0, 23), ("card_present", "cat", ["yes", "no"]),
        ("distance_from_home_km", "float", 0, 3000), ("txn_count_24h", "int", 0, 20)]),
    "crop_yield": dict(task="regression", target="yield_tons_per_ha", base=3.2, rnd=2, feats=[
        ("rainfall_mm", "float", 200, 1800), ("fertilizer_kg_ha", "float", 0, 250),
        ("soil_type", "cat", ["black", "red", "alluvial", "sandy"]),
        ("irrigation", "cat", ["canal", "borewell", "rainfed"]),
        ("avg_temp_c", "float", 18, 38), ("seed_variety", "cat", ["local", "hybrid_a", "hybrid_b"])]),
    "patient_risk": dict(task="classification", target="risk_level", labels=["low", "medium", "high"], feats=[
        ("age", "int", 18, 90), ("bmi", "float", 15, 45), ("systolic_bp", "int", 90, 200),
        ("cholesterol", "float", 120, 320), ("smoker", "cat", ["yes", "no"]),
        ("exercise_days_week", "int", 0, 7), ("family_history", "cat", ["yes", "no"])]),
}
TEST_DOMAINS = {"fraud", "crop_yield", "patient_risk"}
TRAIN_DOMAINS = [d for d in DOMAINS if d not in TEST_DOMAINS]


def _feature(spec, n, rng):
    name, kind = spec[0], spec[1]
    if kind in NUM:
        lo, hi = spec[2], spec[3]
        a, b = rng.uniform(0.8, 3.0, 2)
        x = lo + (hi - lo) * rng.beta(a, b, n)
        return np.round(x).astype(int) if kind == "int" else np.round(x, 2)
    cats = spec[2]
    p = rng.dirichlet(np.ones(len(cats)) * 2.0)
    return rng.choice(cats, n, p=p)


def make_domain_df(domain: str, n: int, rng) -> pd.DataFrame:
    d = DOMAINS[domain]
    cols = {s[0]: _feature(s, n, rng) for s in d["feats"]}
    zs = []
    for s in d["feats"]:
        x = cols[s[0]]
        if s[1] in NUM:
            z = (x - x.mean()) / (x.std() + 1e-9)
        else:
            eff = {c: rng.normal() for c in s[2]}
            z = np.array([eff[v] for v in x], dtype=float)
            z = (z - z.mean()) / (z.std() + 1e-9)
        zs.append(z)
    score = np.zeros(n)
    for z in zs:
        score += (rng.normal() if rng.random() < 0.85 else 0.0) * z
    if len(zs) >= 2:
        i, j = rng.choice(len(zs), 2, replace=False)
        score += 0.5 * rng.normal() * zs[i] * zs[j]
    score += rng.normal(0, rng.uniform(0.3, 0.9) * (score.std() + 1e-9), n)

    t = d["target"]
    if d["task"] == "classification":
        labels = d["labels"]
        k = len(labels)
        if k == 2:
            pr = rng.uniform(*d["pos_rate"])
            y = (score > np.quantile(score, 1 - pr)).astype(int)
        else:
            props = np.clip(rng.dirichlet(np.ones(k) * 6), 0.12, None)
            props /= props.sum()
            cuts = np.quantile(score, np.cumsum(props)[:-1])
            y = np.digitize(score, cuts)
        out = np.array(labels, dtype=object)[y]
    else:
        z = (score - score.mean()) / (score.std() + 1e-9)
        if rng.random() < 0.5:
            out = d["base"] * np.exp(0.35 * z)
        else:
            out = np.clip(d["base"] * (1 + 0.4 * z), d["base"] * 0.1, None)
        out = np.round(out, d["rnd"]) if d["rnd"] > 0 else np.round(out).astype(int)
    df = pd.DataFrame(cols)
    df[t] = out
    return df


# ---------------------------------------------------------------- messiness
def add_missing(df, target, rng, max_frac=0.2):
    df = df.copy()
    for c in df.columns:
        if c != target and rng.random() < 0.5:
            idx = rng.choice(len(df), int(len(df) * rng.uniform(0.01, max_frac)), replace=False)
            df.loc[df.index[idx], c] = np.nan
    return df


def add_noise_columns(df, rng):
    df = df.copy()
    n = len(df)
    if rng.random() < 0.5:
        df["country"] = rng.choice(["IN", "US"])
    if rng.random() < 0.5:
        days = pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 1000, n), unit="D")
        df["signup_date"] = days.strftime("%Y-%m-%d")
    if rng.random() < 0.4:
        df["customer_name"] = [f"user_{i}_{rng.integers(100, 999)}" for i in range(n)]
    return df


def add_duplicates(df, rng):
    k = max(2, int(len(df) * rng.uniform(0.01, 0.04)))
    return pd.concat([df, df.sample(k, random_state=int(rng.integers(0, 10**6)))], ignore_index=True)


def add_traps(df, target, task, rng, want_id=True, want_leak=True):
    """Adds an ID column and/or an exact function of the target (leak).
    Returns (df, traps dict). Leak columns are one-to-one with the target, so
    the profiler's redundant-pairs section can reveal them."""
    df = df.copy()
    traps = {"leak_columns": [], "id_columns": []}
    n = len(df)
    if want_id:
        name = str(rng.choice(["id", "row_id", "record_id", "sample_id", "customer_id"]))
        if name in df.columns:
            name += "_x"
        start = int(rng.integers(1, 5000))
        vals = np.arange(start, start + n)
        df[name] = vals if rng.random() < 0.6 else [f"R-{v:06d}" for v in vals]
        traps["id_columns"].append(name)
    if want_leak:
        y = df[target]
        if task == "classification":
            kind = rng.choice(["relabel", "copy", "lower"])
            if kind == "relabel":
                mapping = {v: f"C{i}" for i, v in enumerate(sorted(y.dropna().unique(), key=str))}
                leak = y.map(mapping)
                name = f"{target}_code"
            elif kind == "copy":
                leak = y.copy()
                name = f"{target}_label"
            else:
                leak = y.astype(str).str.lower().str.replace(" ", "_")
                name = f"{target}_status"
        else:
            k, b = float(rng.choice([0.012, 0.5, 1.8, 0.001])), float(rng.choice([0, 3, 100]))
            leak = np.round(y.astype(float) * k + b, 6)
            name = f"{target}_{rng.choice(['usd', 'scaled', 'converted'])}"
        if name in df.columns:
            name += "_2"
        df[name] = leak
        traps["leak_columns"].append(name)
    return df, traps


def finalize_columns(df, rng):
    """Shuffle column order so the target is not always last."""
    cols = list(df.columns)
    rng.shuffle(cols)
    return df[cols]


def make_variant(df, target, task, rng, kind):
    """kind: clean | id | leak | messy"""
    traps = {"leak_columns": [], "id_columns": []}
    if kind == "id":
        df, traps = add_traps(df, target, task, rng, True, False)
    elif kind == "leak":
        df, traps = add_traps(df, target, task, rng, False, True)
    elif kind == "messy":
        df = add_missing(df, target, rng)
        df = add_noise_columns(df, rng)
        df, traps = add_traps(df, target, task, rng, True, rng.random() < 0.8)
        if rng.random() < 0.6:
            df = add_duplicates(df, rng)
    return finalize_columns(df, rng), traps


def synth_variant(domain, n_rows, rng):
    df = make_domain_df(domain, n_rows, rng)
    kind = str(rng.choice(["clean", "id", "leak", "messy"], p=[0.25, 0.2, 0.25, 0.3]))
    d = DOMAINS[domain]
    df, traps = make_variant(df, d["target"], d["task"], rng, kind)
    return df, d["target"], d["task"], traps, kind
