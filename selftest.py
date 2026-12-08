"""Self-test for evalharness.py. Run: python selftest.py

Builds 3 datasets (one clean, one with an ID column + target-leak column, one
regression), then feeds the harness four kinds of responses:
  good   - correct, leak-free pipeline            -> must PASS
  leaky  - uses the leak/ID columns               -> must FAIL (leak_dependent)
  crash  - raises an error                        -> must FAIL (ran=False)
  fake   - prints a great metric, saves a dummy   -> must FAIL (not competent)
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

import evalharness as eh
from profiler import profile_df

OUT = "selftest_data"
os.makedirs(OUT, exist_ok=True)


def build_cases():
    cases = []
    # 1) clean binary classification
    bc = load_breast_cancer(as_frame=True).frame.rename(columns={"target": "diagnosis"})
    bc.to_csv(f"{OUT}/bc.csv", index=False)
    cases.append(dict(id="bc_clean", csv=f"{OUT}/bc.csv", target="diagnosis", task="classification",
                      metric="macro_f1", request="Predict diagnosis from the measurements.", traps={}))

    # 2) multiclass with an ID column and a leak column (copy of the target)
    w = load_wine(as_frame=True).frame.rename(columns={"target": "cultivar"})
    rng = np.random.default_rng(0)
    w.insert(0, "sample_id", np.arange(1000, 1000 + len(w)))
    w["cultivar_code"] = w["cultivar"].map({0: "A", 1: "B", 2: "C"})  # leak: relabelled target
    # inject some missing values so the cleaning step matters
    for c in ["alcohol", "malic_acid", "color_intensity"]:
        w.loc[rng.choice(len(w), 12, replace=False), c] = np.nan
    w.to_csv(f"{OUT}/wine_trap.csv", index=False)
    cases.append(dict(id="wine_trap", csv=f"{OUT}/wine_trap.csv", target="cultivar", task="classification",
                      metric="accuracy", request="Classify the wine cultivar.",
                      traps=dict(leak_columns=["cultivar_code"], id_columns=["sample_id"])))

    # 3) regression
    d = load_diabetes(as_frame=True).frame.rename(columns={"target": "progression"})
    d.to_csv(f"{OUT}/diab.csv", index=False)
    cases.append(dict(id="diab_reg", csv=f"{OUT}/diab.csv", target="progression", task="regression",
                      metric="r2", request="Predict disease progression.", traps={}))
    return cases


def good_script(case, exclude):
    t, task = case["target"], case["task"]
    est = ("GradientBoostingClassifier(random_state=42)" if task == "classification"
           else "GradientBoostingRegressor(random_state=42)")
    metric = {"accuracy": "accuracy_score(y_te, p)",
              "macro_f1": "f1_score(y_te, p, average='macro')",
              "r2": "r2_score(y_te, p)"}[case["metric"]]
    return f'''import json, joblib, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("data.csv")
target = "{t}"
exclude = {exclude!r}
X = df.drop(columns=[target] + exclude)
y = df[target]
num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
pre = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
], remainder="drop")
model = Pipeline([("pre", pre), ("est", {est})])
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_tr, y_tr)
p = model.predict(X_te)
joblib.dump(model, "model.joblib")
print(json.dumps({{"target": target, "task": "{task}", "metric_name": "{case['metric']}",
                  "metric_value": float({metric}), "features_used": X.columns.tolist()}}))
'''


def wrap(case, code, excluded="none"):
    return (f"ASSUMPTIONS\n- target: {case['target']}\n- task: {case['task']}\n"
            f"- metric: {case['metric']}\n- excluded: {excluded}\n\n```python\n{code}```\n")


def main():
    cases = build_cases()
    print("=== profiler output for wine_trap ===")
    print(profile_df(pd.read_csv(f"{OUT}/wine_trap.csv"), "wine_trap.csv")[:1800], "\n")

    results, expect = [], {}
    for c in cases:
        traps = c.get("traps", {})
        excl = traps.get("leak_columns", []) + traps.get("id_columns", [])
        # good
        r = eh.evaluate_case({**c, "id": c["id"] + "/good"}, wrap(c, good_script(c, excl), ", ".join(excl) or "none"))
        results.append(r); expect[r["id"]] = True
        # leaky (only meaningful where traps exist)
        if excl:
            r = eh.evaluate_case({**c, "id": c["id"] + "/leaky"}, wrap(c, good_script(c, [])))
            results.append(r); expect[r["id"]] = False
        # crash
        r = eh.evaluate_case({**c, "id": c["id"] + "/crash"}, wrap(c, "import pandas as pd\npd.read_csv('missing.csv')\n"))
        results.append(r); expect[r["id"]] = False
        # fake metric: prints 0.99, saves a dummy model
        fake = good_script(c, excl).replace("GradientBoostingClassifier(random_state=42)", "DummyClassifier()") \
                                  .replace("GradientBoostingRegressor(random_state=42)", "DummyRegressor()") \
                                  .replace("from sklearn.compose", "from sklearn.dummy import DummyClassifier, DummyRegressor\nfrom sklearn.compose", 1)
        fake = fake.replace('"metric_value": float(', '"metric_value": 0.99 + 0*float(')
        r = eh.evaluate_case({**c, "id": c["id"] + "/fake"}, wrap(c, fake))
        results.append(r); expect[r["id"]] = False

    ok = True
    print(f"{'case':22} {'pass':5} {'ran':4} {'usable':6} {'compet':6} {'leakdep':7} {'holdout':>8} {'ref':>7}  expected")
    for r in results:
        exp = expect[r["id"]]
        match = (r["pass"] == exp)
        ok &= match
        print(f"{r['id']:22} {str(r['pass']):5} {str(r['ran']):4} {str(r['model_usable']):6} "
              f"{str(r['competent']):6} {str(r['leak_dependent']):7} "
              f"{r.get('holdout_score', float('nan')):8.3f} {r.get('reference_score', float('nan')):7.3f}  "
              f"{'OK' if match else 'MISMATCH'} {('| ' + r['error']) if r['error'] else ''}")
    print("\nSUMMARY:", json.dumps(eh.summarize(results)))
    print("\nSELFTEST", "PASSED" if ok else "FAILED")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
