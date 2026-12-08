"""Deterministic CSV profiler (v2).

The text produced by profile_df() is the *input format* the model is trained
on. analyze() is shared with the teacher so that the teacher's decisions are
always derivable from what the model can see in the profile.

Usage:  python profiler.py data.csv
"""
import sys

import pandas as pd

MAX_COLS_LISTED = 60
N_SAMPLE_VALUES = 3
HIGH_MISSING = 0.40
ID_UNIQUE_RATIO = 0.95
HIGH_CARD = 50
CLASS_MAX_UNIQUE = 15  # numeric target with <= this many unique values is treated as classification


def _dtype_label(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_numeric_dtype(s):
        return "int" if pd.api.types.is_integer_dtype(s) else "float"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "text"


def infer_task(s: pd.Series) -> str:
    """Rule the model learns: numeric with many unique values -> regression."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) \
            and s.nunique(dropna=True) > CLASS_MAX_UNIQUE:
        return "regression"
    return "classification"


def _looks_datetime(s: pd.Series) -> bool:
    if _dtype_label(s) != "text":
        return False
    sample = s.dropna().astype(str).head(20)
    if sample.empty:
        return False
    try:
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    except Exception:
        return False
    return parsed.notna().mean() > 0.9 and sample.str.contains(r"[-/:]").mean() > 0.9


def _fmt_val(v) -> str:
    s = str(v)
    return s if len(s) <= 24 else s[:21] + "..."


def _redundant_pairs(df: pd.DataFrame, nuniq: dict, max_pairs: int = 8):
    """Column pairs where each fully determines the other (one-to-one)."""
    pairs = []
    cols = [c for c in df.columns if nuniq[c] > 1]
    if len(df) > 20000:
        df = df.sample(20000, random_state=0)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if nuniq[a] != nuniq[b] or nuniq[a] >= len(df) * ID_UNIQUE_RATIO:
                continue  # cheap prefilter: one-to-one needs equal cardinality
            sub = df[[a, b]].dropna()
            if sub.empty:
                continue
            if sub.groupby(a)[b].nunique().max() == 1 and sub.groupby(b)[a].nunique().max() == 1:
                pairs.append((a, b))
                if len(pairs) >= max_pairs:
                    return pairs
    return pairs


def analyze(df: pd.DataFrame):
    """Returns (info, pairs). info: {col: dict(dtype, miss, nuniq, flags, examples, dist)}."""
    n = len(df)
    info = {}
    for col in list(df.columns)[:MAX_COLS_LISTED]:
        s = df[col]
        dt = _dtype_label(s)
        nuniq = int(s.nunique(dropna=True))
        flags = []
        miss = float(s.isna().mean())
        if nuniq <= 1:
            flags.append("constant")
        if miss >= HIGH_MISSING:
            flags.append("high-missing")
        if n > 0 and nuniq / max(n, 1) >= ID_UNIQUE_RATIO and dt in ("int", "text"):
            flags.append("id-like")
        if dt == "text" and nuniq > HIGH_CARD and "id-like" not in flags:
            flags.append("high-cardinality")
        if _looks_datetime(s):
            flags.append("datetime-like")
        dist = ""
        if dt in ("int", "text", "bool") and 2 <= nuniq <= 20:
            flags.append("low-cardinality")
            vc = s.value_counts(normalize=True, dropna=True).head(4)
            dist = ", ".join(f"{_fmt_val(k)} {v * 100:.0f}%" for k, v in vc.items())
        ex = [_fmt_val(v) for v in s.dropna().unique()[:N_SAMPLE_VALUES]]
        info[col] = dict(dtype=dt, miss=miss, nuniq=nuniq, flags=flags, examples=ex, dist=dist)
    nuniq = {c: v["nuniq"] for c, v in info.items()}
    pairs = _redundant_pairs(df[list(info)], nuniq)
    return info, pairs


def profile_df(df: pd.DataFrame, name: str = "data.csv") -> str:
    n, m = df.shape
    info, pairs = analyze(df)
    lines = [
        "### DATASET PROFILE",
        f"file: {name}",
        f"rows: {n}",
        f"columns: {m}",
        f"duplicate_rows: {int(df.duplicated().sum())}",
        "",
        "### COLUMNS (name | type | missing% | unique | examples | flags | distribution)",
    ]
    for col, v in info.items():
        lines.append(
            f"- {col} | {v['dtype']} | {v['miss'] * 100:.1f} | {v['nuniq']} | "
            f"{', '.join(v['examples'])} | {', '.join(v['flags']) or '-'} | {v['dist'] or '-'}"
        )
    if m > MAX_COLS_LISTED:
        lines.append(f"... {m - MAX_COLS_LISTED} more columns not shown")
    lines += ["", "### REDUNDANT COLUMN PAIRS (one-to-one, possible leak or duplicate)"]
    lines.extend([f"- {a} <-> {b}" for a, b in pairs] or ["- none"])
    lines += ["", "### SAMPLE ROWS (first 3)", df.head(3).to_csv(index=False).strip()]
    return "\n".join(lines)


def profile_csv(path: str) -> str:
    df = pd.read_csv(path)
    return profile_df(df, name=path.replace("\\", "/").split("/")[-1])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python profiler.py data.csv")
    print(profile_csv(sys.argv[1]))
