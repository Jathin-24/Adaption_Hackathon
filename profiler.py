"""Deterministic CSV profiler.

Turns a CSV into a compact text profile. This text is the *input format* the
model is trained on, so keep it stable: changing it means regenerating data.

Usage:  python profiler.py data.csv
"""
import sys
import numpy as np
import pandas as pd

MAX_COLS_LISTED = 60      # cap so the prompt stays short on wide tables
N_SAMPLE_VALUES = 3
HIGH_MISSING = 0.40
ID_UNIQUE_RATIO = 0.95
HIGH_CARD = 50


def _dtype_label(s: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_numeric_dtype(s):
        return "int" if pd.api.types.is_integer_dtype(s) else "float"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    return "text"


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


def _redundant_pairs(df: pd.DataFrame, max_pairs: int = 8):
    """Pairs of columns where one fully determines the other (1-to-1 or n-to-1
    with identical value structure). Strong hint of a leaky/duplicate column."""
    pairs = []
    cols = [c for c in df.columns if df[c].nunique(dropna=True) > 1]
    if len(df) > 20000:
        df = df.sample(20000, random_state=0)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            sub = df[[a, b]].dropna()
            if sub.empty:
                continue
            na, nb = sub[a].nunique(), sub[b].nunique()
            # b is a function of a AND a is a function of b -> one-to-one
            if sub.groupby(a)[b].nunique().max() == 1 and sub.groupby(b)[a].nunique().max() == 1:
                if na == nb and na < len(sub) * ID_UNIQUE_RATIO:
                    pairs.append((a, b))
            if len(pairs) >= max_pairs:
                return pairs
    return pairs


def _fmt_val(v) -> str:
    s = str(v)
    return s if len(s) <= 24 else s[:21] + "..."


def profile_df(df: pd.DataFrame, name: str = "data.csv") -> str:
    n, m = df.shape
    lines = [
        "### DATASET PROFILE",
        f"file: {name}",
        f"rows: {n}",
        f"columns: {m}",
        f"duplicate_rows: {int(df.duplicated().sum())}",
        "",
        "### COLUMNS (name | type | missing% | unique | examples | flags)",
    ]
    for col in list(df.columns)[:MAX_COLS_LISTED]:
        s = df[col]
        dt = _dtype_label(s)
        miss = s.isna().mean()
        nuniq = int(s.nunique(dropna=True))
        flags = []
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
        if dt in ("int", "text", "bool") and 2 <= nuniq <= 20:
            flags.append("low-cardinality")
        ex = [_fmt_val(v) for v in s.dropna().unique()[:N_SAMPLE_VALUES]]
        lines.append(
            f"- {col} | {dt} | {miss*100:.1f} | {nuniq} | {', '.join(ex)} | {', '.join(flags) or '-'}"
        )
    if m > MAX_COLS_LISTED:
        lines.append(f"... {m - MAX_COLS_LISTED} more columns not shown")

    pairs = _redundant_pairs(df[list(df.columns)[:MAX_COLS_LISTED]])
    lines.append("")
    lines.append("### REDUNDANT COLUMN PAIRS (one-to-one, possible leak or duplicate)")
    lines.extend([f"- {a} <-> {b}" for a, b in pairs] or ["- none"])

    lines.append("")
    lines.append("### SAMPLE ROWS (first 3)")
    lines.append(df.head(3).to_csv(index=False).strip())
    return "\n".join(lines)


def profile_csv(path: str) -> str:
    df = pd.read_csv(path)
    return profile_df(df, name=path.replace("\\", "/").split("/")[-1])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python profiler.py data.csv")
    print(profile_csv(sys.argv[1]))
