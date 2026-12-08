"""Builds the real-dataset bank: bank_real/*.csv + bank_real/manifest.json

  python build_bank.py --out bank_real            # builtins + OpenML (needs internet)
  python build_bank.py --out bank_real --offline  # sklearn built-ins only

OpenML datasets that fail to download are skipped and reported. Check each
dataset's license on OpenML before releasing a derived dataset publicly.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from profiler import MAX_COLS_LISTED, infer_task

MAX_ROWS = 4000

# (openml name, version, declared task). Unknown/unavailable ones are skipped.
OPENML = [
    ("credit-g", 1, "classification"), ("diabetes", 1, "classification"),
    ("blood-transfusion-service-center", 1, "classification"),
    ("banknote-authentication", 1, "classification"), ("phoneme", 1, "classification"),
    ("kc1", 1, "classification"), ("ilpd", 1, "classification"), ("vehicle", 1, "classification"),
    ("segment", 1, "classification"), ("wdbc", 1, "classification"),
    ("tic-tac-toe", 1, "classification"), ("car", 3, "classification"),
    ("balance-scale", 1, "classification"), ("ecoli", 1, "classification"),
    ("glass", 1, "classification"), ("cmc", 1, "classification"),
    ("steel-plates-fault", 1, "classification"), ("spambase", 1, "classification"),
    ("page-blocks", 1, "classification"), ("pc1", 1, "classification"),
    ("qsar-biodeg", 1, "classification"), ("vote", 1, "classification"),
    ("bank-marketing", 1, "classification"), ("Australian", 4, "classification"),
    ("climate-model-simulation-crashes", 4, "classification"),
    ("autoMpg", 1, "regression"), ("liver-disorders", 1, "regression"),
    ("Moneyball", 2, "regression"), ("wine_quality", 1, "regression"),
    ("kin8nm", 1, "regression"), ("diamonds", 1, "regression"),
    ("cpu_act", 1, "regression"), ("boston", 1, "regression"),
]


def normalize(df: pd.DataFrame, target: str, task: str):
    """Returns a cleaned frame or (None, reason)."""
    df = df.copy()
    for c in df.columns:
        if str(df[c].dtype) == "category":
            df[c] = df[c].astype(object)
    df = df.dropna(axis=1, how="all")
    df = df.dropna(subset=[target])
    if df.shape[1] > MAX_COLS_LISTED:
        return None, f"too many columns ({df.shape[1]})"
    if task == "classification":
        y = df[target]
        if pd.api.types.is_numeric_dtype(y) and (y.dropna() % 1 == 0).all():
            df[target] = y.astype(int)
        vc = df[target].value_counts()
        keep = vc[vc >= 6].index
        df = df[df[target].isin(keep)]
        if df[target].nunique() < 2 or df[target].nunique() > 15:
            return None, "class count outside 2..15"
    else:
        df[target] = pd.to_numeric(df[target], errors="coerce")
        df = df.dropna(subset=[target])
    if len(df) < 100:
        return None, "fewer than 100 rows"
    if len(df) > MAX_ROWS:
        df = df.sample(MAX_ROWS, random_state=0)
    df = df.reset_index(drop=True)
    if infer_task(df[target]) != task:
        return None, f"declared {task} but profile rule says {infer_task(df[target])}"
    return df, None


def builtins():
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine
    out = []
    for name, loader, tgt, task in [
        ("sk_iris", load_iris, "species", "classification"),
        ("sk_wine", load_wine, "cultivar", "classification"),
        ("sk_breast_cancer", load_breast_cancer, "diagnosis", "classification"),
        ("sk_diabetes", load_diabetes, "progression", "regression"),
    ]:
        frame = loader(as_frame=True).frame.rename(columns={"target": tgt})
        out.append((name, frame, tgt, task))
    return out


def openml_sets():
    from sklearn.datasets import fetch_openml
    for name, version, task in OPENML:
        try:
            b = fetch_openml(name=name, version=version, as_frame=True, parser="liac-arff")
            frame = b.frame
            tgt = b.target_names[0] if getattr(b, "target_names", None) else None
            if tgt is None or tgt not in frame.columns:
                print(f"  skip {name}: no target")
                continue
            yield f"oml_{name}", frame, tgt, task
        except Exception as e:  # network, missing name/version, parser issues
            print(f"  skip {name}: {type(e).__name__}: {str(e)[:80]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="bank_real")
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sources = list(builtins())
    if not a.offline:
        print("fetching OpenML datasets ...")
        sources += list(openml_sets())
    manifest = []
    for name, frame, tgt, task in sources:
        clean, why = normalize(frame, tgt, task)
        if clean is None:
            print(f"  drop {name}: {why}")
            continue
        path = os.path.abspath(os.path.join(a.out, f"{name}.csv"))
        clean.to_csv(path, index=False)
        manifest.append(dict(name=name, csv=path, target=tgt, task=task, rows=len(clean), cols=clean.shape[1]))
        print(f"  ok   {name}: {len(clean)} rows x {clean.shape[1]} cols ({task}, target={tgt})")
    json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=2)
    print(f"\n{len(manifest)} datasets in the bank -> {a.out}/manifest.json")


if __name__ == "__main__":
    main()
