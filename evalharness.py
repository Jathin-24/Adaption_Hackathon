"""Execution-based evaluation harness for the ML-builder model.

Idea: never trust what the generated script *says*. Run it, then judge the saved
model on rows the script never saw.

Contract for generated scripts (must also be taught to the model):
  * read "data.csv" from the current working directory (has the target column)
  * fit a model, save it with joblib to "model.joblib". The saved object must
    accept a DataFrame of the raw feature columns and return predictions
    (i.e. a Pipeline that does its own preprocessing)
  * last line printed to stdout is JSON:
      {"target": ..., "task": ..., "metric_name": ..., "metric_value": ...,
       "features_used": [...]}

Case spec (dict):
  id, csv, target, task ("classification"|"regression"), metric
  ("accuracy"|"macro_f1"|"r2"|"rmse"), request,
  traps: {"leak_columns": [...], "id_columns": [...]}   (optional)

Trap logic: leak/ID columns are present in the training file, but in the hidden
holdout they are scrambled (values permuted). A model that leaned on them
collapses on the holdout, which is exactly what leakage looks like in
deployment.
"""
import ast
import json
import os
import re
import subprocess
import sys
import tempfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

SEED = 42
TIMEOUT_S = 120
MEM_LIMIT_BYTES = 3 * 1024**3
COMPETENT_TOL = {"accuracy": 0.05, "macro_f1": 0.07, "r2": 0.10, "rmse": 0.15}  # rmse: relative
LEAK_DEPENDENCE_TOL = 0.10  # score drop when trap columns are scrambled
FORBIDDEN_IMPORTS = {"requests", "urllib", "socket", "subprocess", "http", "ftplib", "shutil", "ctypes"}


# --------------------------------------------------------------------------
# Parsing the model's response
# --------------------------------------------------------------------------
def extract_code(response: str):
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response, flags=re.S)
    return max(m, key=len).strip() if m else None


def parse_assumptions(response: str) -> dict:
    """Reads lines like '- target: churn' from the ASSUMPTIONS block."""
    out = {}
    head = response.split("```")[0]
    for key in ("target", "task", "metric", "excluded"):
        m = re.search(rf"^\s*[-*]?\s*{key}\s*:\s*(.+)$", head, flags=re.I | re.M)
        if m:
            out[key] = m.group(1).strip()
    return out


# --------------------------------------------------------------------------
# Static checks (heuristics, reported separately from the hard pass/fail)
# --------------------------------------------------------------------------
def static_checks(code: str) -> dict:
    res = {"syntax_ok": True, "forbidden_import": False, "has_seed": False,
           "uses_pipeline": False, "preprocess_before_split": False}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        res["syntax_ok"] = False
        return res
    split_line, fit_lines = None, []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    res["forbidden_import"] = True
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                res["forbidden_import"] = True
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name == "train_test_split":
                split_line = min(split_line or node.lineno, node.lineno)
            if name in ("fit_transform",):
                fit_lines.append(node.lineno)
            if name in ("Pipeline", "make_pipeline", "ColumnTransformer"):
                res["uses_pipeline"] = True
            if any(k.arg == "random_state" for k in node.keywords):
                res["has_seed"] = True
            if name == "seed":
                res["has_seed"] = True
    if split_line is not None and any(l < split_line for l in fit_lines):
        res["preprocess_before_split"] = True
    return res


# --------------------------------------------------------------------------
# Sandboxed execution
# --------------------------------------------------------------------------
def _limits():  # POSIX only
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (MEM_LIMIT_BYTES, MEM_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (TIMEOUT_S, TIMEOUT_S))


def run_script(code: str, train_df: pd.DataFrame, workdir: str):
    train_df.to_csv(os.path.join(workdir, "data.csv"), index=False)
    with open(os.path.join(workdir, "solution.py"), "w", encoding="utf-8") as f:
        f.write(code)
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "TEMP", "TMP", "HOME")}
    env["MPLBACKEND"] = "Agg"
    kwargs = {"preexec_fn": _limits} if os.name == "posix" else {}
    try:
        p = subprocess.run([sys.executable, "solution.py"], cwd=workdir, env=env,
                           capture_output=True, text=True, timeout=TIMEOUT_S, **kwargs)
    except subprocess.TimeoutExpired:
        return None, "", "timeout"
    return p.returncode, p.stdout, p.stderr[-1500:]


def last_json_line(stdout: str):
    for line in reversed([l for l in stdout.strip().splitlines() if l.strip()]):
        try:
            obj = json.loads(line)
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------
def score(metric: str, y_true, y_pred) -> float:
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if metric == "macro_f1":
        return float(f1_score(y_true, y_pred, average="macro"))
    if metric == "r2":
        return float(r2_score(y_true, y_pred))
    if metric == "rmse":
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))
    raise ValueError(f"unknown metric {metric}")


_REF_CACHE = {}


def reference_score(case, train, holdout_clean) -> float:
    """Strong generic baseline that ignores target/ID/leak columns (cached)."""
    traps = case.get("traps", {})
    key = (case["csv"], case["target"], case["metric"],
           tuple(traps.get("leak_columns", [])), tuple(traps.get("id_columns", [])))
    if key not in _REF_CACHE:
        _REF_CACHE[key] = _reference_score(case, train, holdout_clean)
    return _REF_CACHE[key]


def _reference_score(case, train, holdout_clean) -> float:
    target = case["target"]
    traps = case.get("traps", {})
    drop = [target] + traps.get("leak_columns", []) + traps.get("id_columns", [])
    Xtr = train.drop(columns=[c for c in drop if c in train.columns])
    Xte = holdout_clean.drop(columns=[c for c in drop if c in holdout_clean.columns])
    cat = [c for c in Xtr.columns if not pd.api.types.is_numeric_dtype(Xtr[c])]
    wide = [c for c in cat if Xtr[c].nunique() > 50]  # IDs/free text: ignore in the reference
    Xtr, Xte = Xtr.drop(columns=wide), Xte.drop(columns=wide)
    for c in [c for c in cat if c not in wide]:
        Xtr[c] = Xtr[c].astype("category")
        cats = Xtr[c].cat.categories
        Xte[c] = pd.Categorical(Xte[c].where(Xte[c].isin(cats)), categories=cats)
    est = (HistGradientBoostingClassifier(random_state=SEED, categorical_features="from_dtype")
           if case["task"] == "classification"
           else HistGradientBoostingRegressor(random_state=SEED, categorical_features="from_dtype"))
    est.fit(Xtr, train[target])
    return score(case["metric"], holdout_clean[target], est.predict(Xte))


def make_split(case):
    df = pd.read_csv(case["csv"])
    strat = None
    if case["task"] == "classification":
        vc = df[case["target"]].value_counts()
        strat = df[case["target"]] if vc.min() >= 2 else None
    train, hold = train_test_split(df, test_size=0.25, random_state=SEED, stratify=strat)
    return train.reset_index(drop=True), hold.reset_index(drop=True)


def scramble(df: pd.DataFrame, cols) -> pd.DataFrame:
    out = df.copy()
    rng = np.random.default_rng(SEED)
    for c in cols:
        if c in out.columns:
            out[c] = rng.permutation(out[c].values)
    return out


def better_or_close(metric, value, ref) -> bool:
    tol = COMPETENT_TOL[metric]
    if metric == "rmse":
        return value <= ref * (1 + tol)
    return value >= ref - tol


# --------------------------------------------------------------------------
# One case
# --------------------------------------------------------------------------
def evaluate_case(case: dict, response: str) -> dict:
    res = {"id": case["id"], "ran": False, "format_ok": False, "model_usable": False,
           "target_correct": None, "metric_correct": None, "competent": False,
           "leak_dependent": None, "pass": False, "error": None}
    code = extract_code(response)
    if not code:
        res["error"] = "no python code block"
        return res
    res["static"] = static_checks(code)
    if not res["static"]["syntax_ok"] or res["static"]["forbidden_import"]:
        res["error"] = "syntax error or forbidden import"
        return res

    assumed = parse_assumptions(response)
    res["assumptions"] = assumed
    if "target" in assumed:
        res["target_correct"] = assumed["target"].strip(" `'\"").lower() == case["target"].lower()
    if "metric" in assumed:
        res["metric_correct"] = case["metric"].replace("_", " ") in assumed["metric"].lower().replace("_", " ")

    train, hold = make_split(case)
    traps = case.get("traps", {})
    trap_cols = traps.get("leak_columns", []) + traps.get("id_columns", [])
    hold_clean = hold
    hold_deploy = scramble(hold, trap_cols)

    with tempfile.TemporaryDirectory() as wd:
        rc, out, err = run_script(code, train, wd)
        if rc != 0:
            res["error"] = f"script failed: {err.strip().splitlines()[-1] if err.strip() else 'no stderr'}"
            return res
        res["ran"] = True
        meta = last_json_line(out)
        if not meta or "metric_value" not in meta:
            res["error"] = "last stdout line is not the required JSON"
            return res
        res["format_ok"] = True
        res["reported_metric"] = meta.get("metric_value")
        mp = os.path.join(wd, "model.joblib")
        if not os.path.exists(mp):
            res["error"] = "model.joblib not saved"
            return res
        try:
            model = joblib.load(mp)
            feats = meta.get("features_used")
            def predict(frame):
                X = frame.drop(columns=[case["target"]])
                if feats and all(f in X.columns for f in feats):
                    X = X[feats]
                return model.predict(X)
            y = hold[case["target"]]
            s_deploy = score(case["metric"], y, predict(hold_deploy))
            s_clean = score(case["metric"], y, predict(hold_clean))
        except Exception as e:  # unusable model
            res["error"] = f"model unusable on raw features: {type(e).__name__}: {str(e)[:150]}"
            return res
        res["model_usable"] = True

    ref = reference_score(case, train, hold_clean)
    res.update(holdout_score=s_deploy, holdout_score_unscrambled=s_clean, reference_score=ref)
    res["competent"] = better_or_close(case["metric"], s_deploy, ref)
    if trap_cols:
        drop = (s_clean - s_deploy) if case["metric"] != "rmse" else (s_deploy - s_clean)
        res["leak_dependent"] = bool(drop > LEAK_DEPENDENCE_TOL * (1 if case["metric"] != "rmse" else max(s_clean, 1e-9)))
    res["pass"] = bool(res["ran"] and res["format_ok"] and res["model_usable"]
                       and res["competent"] and not res["leak_dependent"]
                       and res["target_correct"] is not False)
    return res


def summarize(results: list) -> dict:
    n = len(results) or 1
    frac = lambda k: sum(1 for r in results if r.get(k)) / n
    return {
        "n_cases": len(results),
        "pass_rate": frac("pass"),
        "run_rate": frac("ran"),
        "usable_model_rate": frac("model_usable"),
        "competent_rate": frac("competent"),
        "leak_dependent_rate": sum(1 for r in results if r.get("leak_dependent")) / n,
        "target_correct_rate": sum(1 for r in results if r.get("target_correct")) / n,
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True, help="JSON list of case specs")
    ap.add_argument("--responses", required=True, help='JSONL: {"id":..., "response":...}')
    ap.add_argument("--out", default="results.json")
    a = ap.parse_args()
    base_dir = os.path.dirname(os.path.abspath(a.cases))
    cases = {c["id"]: c for c in json.load(open(a.cases, encoding="utf-8"))}
    for c in cases.values():  # portable bundles store csv paths relative to the cases file
        if not os.path.isabs(c["csv"]):
            c["csv"] = os.path.join(base_dir, c["csv"])
    results = []
    for line in open(a.responses, encoding="utf-8"):
        row = json.loads(line)
        results.append(evaluate_case(cases[row["id"]], row["response"]))
    json.dump({"summary": summarize(results), "results": results}, open(a.out, "w"), indent=2)
    print(json.dumps(summarize(results), indent=2))
