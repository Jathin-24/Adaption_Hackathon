"""Summarise evaluation results: overall and by language / dataset kind / source family.

  python report.py --cases build/test_cases.json --results res_armA.json [--results res_base4b.json ...]
Each --results file is the output of evalharness.py. Prints a comparison table.
"""
import argparse
import json
from collections import defaultdict


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def rate(rows, key):
    return sum(1 for r in rows if r.get(key)) / max(len(rows), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--results", required=True, nargs="+")
    a = ap.parse_args()
    cases = {c["id"]: c for c in load(a.cases)}
    groups = {
        "overall": lambda c: "all",
        "language": lambda c: c.get("lang", "?"),
        "dataset kind": lambda c: c.get("kind", "?"),
        "source": lambda c: c.get("source", "?").split(":")[0],
        "task": lambda c: c.get("task", "?"),
    }
    names = [p.split("/")[-1].replace(".json", "") for p in a.results]
    data = [load(p)["results"] for p in a.results]
    print(f"{'pass rate':34}" + "".join(f"{n:>16}" for n in names))
    for gname, fn in groups.items():
        keys = sorted({fn(cases[r["id"]]) for r in data[0] if r["id"] in cases})
        for k in keys:
            row = f"{gname + ': ' + str(k):34}"
            for res in data:
                sub = [r for r in res if r["id"] in cases and fn(cases[r["id"]]) == k]
                row += f"{rate(sub, 'pass') * 100:15.1f}% "
            n = sum(1 for r in data[0] if r["id"] in cases and fn(cases[r["id"]]) == k)
            print(row + f" (n={n})")
    print()
    for label, key in [("ran without error", "ran"), ("saved usable model", "model_usable"),
                       ("competent vs reference", "competent"), ("target identified", "target_correct"),
                       ("leak-dependent (lower is better)", "leak_dependent")]:
        row = f"{label:34}"
        for res in data:
            row += f"{rate(res, key) * 100:15.1f}% "
        print(row)


if __name__ == "__main__":
    main()
