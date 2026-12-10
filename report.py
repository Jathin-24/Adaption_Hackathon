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
    ap.add_argument("--common", action="store_true",
                    help="compare only on prompt ids present in ALL results files (fair comparison)")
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
    if a.common:
        shared = set.intersection(*[{r["id"] for r in d} for d in data])
        data = [[r for r in d if r["id"] in shared] for d in data]
        print(f"(--common: comparing on the {len(shared)} prompts present in every file)\n")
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
