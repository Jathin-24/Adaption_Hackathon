
"""Where does the model fail? CPU only, no model needed.

  python analyze_failures.py --cases build/test_cases.json --responses resp_armA.jsonl --results res_armA.json

Reports: pass rate by the sklearn estimator the script chose, by metric, by task;
the list of failed cases with holdout vs reference score; and how often the
ASSUMPTIONS block named the injected ID/leak columns in its excluded line.
"""
import argparse
import json
import re
from collections import defaultdict

MODEL_RE = re.compile(r"\b(RandomForest|HistGradientBoosting|GradientBoosting|LogisticRegression|Ridge)"
                      r"(Classifier|Regressor)?\(")


def load_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def which_model(resp):
    m = MODEL_RE.search(resp)
    return m.group(1) if m else "other/none"


def excluded_line(resp):
    m = re.search(r"^\s*[-*]?\s*excluded\s*:\s*(.+)$", resp.split("```")[0], flags=re.I | re.M)
    return m.group(1) if m else ""


def pct(n, d):
    return f"{100 * n / d:5.1f}%" if d else "  n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--responses", required=True)
    ap.add_argument("--results", required=True)
    a = ap.parse_args()
    cases = {c["id"]: c for c in load_json(a.cases)}
    with open(a.responses, encoding="utf-8") as f:
        resp = {json.loads(l)["id"]: json.loads(l)["response"] for l in f}
    results = [r for r in load_json(a.results)["results"] if r["id"] in cases and r["id"] in resp]
    print(f"{len(results)} evaluated cases, {sum(r['pass'] for r in results)} passed\n")

    def table(title, keyfn):
        g = defaultdict(lambda: [0, 0])
        for r in results:
            k = keyfn(r)
            g[k][1] += 1
            g[k][0] += int(bool(r["pass"]))
        print(f"-- pass rate by {title}")
        for k, (ok, n) in sorted(g.items(), key=lambda kv: -kv[1][1]):
            print(f"   {str(k):28} {pct(ok, n)}  ({ok}/{n})")
        print()

    table("estimator the script chose", lambda r: which_model(resp[r["id"]]))
    table("metric", lambda r: cases[r["id"]]["metric"])
    table("task + metric", lambda r: f"{cases[r['id']]['task']} / {cases[r['id']]['metric']}")
    table("dataset domain/source", lambda r: cases[r["id"]]["source"])

    # did it name the traps?
    named = total = 0
    for r in results:
        c = cases[r["id"]]
        traps = c.get("traps", {}).get("leak_columns", []) + c.get("traps", {}).get("id_columns", [])
        if not traps:
            continue
        line = excluded_line(resp[r["id"]]).lower()
        for t in traps:
            total += 1
            named += int(t.lower() in line)
    print(f"-- injected ID/leak columns named in the 'excluded' line: {named}/{total} ({pct(named, total)})\n")

    fails = [r for r in results if not r["pass"]]
    print(f"-- {len(fails)} failed cases (id | metric | holdout vs reference | estimator | why)")
    for r in sorted(fails, key=lambda r: r["id"]):
        c = cases[r["id"]]
        hs, rs = r.get("holdout_score"), r.get("reference_score")
        sc = f"{hs:.3f} vs {rs:.3f}" if hs is not None and rs is not None else "-"
        why = r.get("error") or ("leak-dependent" if r.get("leak_dependent") else
                                 "below reference" if not r.get("competent") else "target mismatch")
        print(f"   {r['id'][:46]:46} {c['metric']:9} {sc:18} {which_model(resp[r['id']]):22} {why}")


if __name__ == "__main__":
    main()
