"""Builds the verified training set (Arm A) and the held-out test set.

  python make_dataset.py --out build --real-dir bank_real --synth-per-domain 30 --workers 4

Outputs in --out:
  train.csv / train.jsonl   prompt,completion   (upload train.csv to Adaption, raw mode)
  prompts_only.csv          prompt column only   (input for Arm B: Adaption writes the completions)
  test_cases.json           case specs for evalharness.py
  test_prompts.jsonl        {"id","prompt"} to run the trained model on
  stats.json                yield, rejection reasons, teacher ceiling on the test set
"""
import argparse
import json
import os
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import evalharness as eh
import synth
import teacher
from profiler import infer_task, profile_df, MAX_COLS_LISTED


def seed_of(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def build_variants(a):
    """Returns list of dict(id, csv, target, task, traps, source, split, kind)."""
    os.makedirs(os.path.join(a.out, "data"), exist_ok=True)
    out = []

    os.makedirs(os.path.join(a.out, "test_data"), exist_ok=True)

    def save(vid, df, split):
        folder = "test_data" if split == "test" else "data"
        path = os.path.abspath(os.path.join(a.out, folder, f"{vid}.csv"))
        df.to_csv(path, index=False)
        return path

    # synthetic
    for dom in synth.DOMAINS:
        split = "test" if dom in synth.TEST_DOMAINS else "train"
        n_var = a.synth_test_per_domain if split == "test" else a.synth_per_domain
        for k in range(n_var):
            rng = np.random.default_rng(seed_of(a.seed, dom, k))
            n_rows = int(rng.choice([300, 600, 1000, 2000, 4000]))
            df, tgt, task, traps, kind = synth.synth_variant(dom, n_rows, rng)
            if df.shape[1] > MAX_COLS_LISTED or infer_task(df[tgt]) != task:
                continue
            vid = f"syn_{dom}_{k:03d}"
            out.append(dict(id=vid, csv=save(vid, df, split), target=tgt, task=task, traps=traps,
                            source=f"synthetic:{dom}", split=split, kind=kind))

    # real
    man_path = os.path.join(a.real_dir, "manifest.json")
    if os.path.exists(man_path):
        with open(man_path) as f:
            manifest = sorted(json.load(f), key=lambda m: m["name"])
        # exclude duplicates of the same underlying dataset (would leak train -> test)
        manifest = [m for m in manifest if m["name"] not in a.skip]
        for i, m in enumerate(manifest):
            split = "test" if i % 3 == 2 else "train"  # ~1/3 of real datasets held out
            base = pd.read_csv(m["csv"])
            for vk, kind in enumerate(["clean", "id", "leak", "messy"][: a.real_variants]):
                rng = np.random.default_rng(seed_of(a.seed, m["name"], kind))
                df, traps = synth.make_variant(base, m["target"], m["task"], rng, kind)
                if df.shape[1] > MAX_COLS_LISTED:
                    continue
                vid = f"{m['name']}_{kind}"
                out.append(dict(id=vid, csv=save(vid, df, split), target=m["target"], task=m["task"], traps=traps,
                                source=f"real:{m['name']}", split=split, kind=kind))
    else:
        print(f"(no manifest at {man_path}; run build_bank.py for real datasets)")
    return out


def build_items(variants, a):
    items = []
    for v in variants:
        df = pd.read_csv(v["csv"])
        profile = profile_df(df, "data.csv")
        n_req = a.requests_train if v["split"] == "train" else a.requests_test
        for r in range(n_req):
            rng = np.random.default_rng(seed_of(a.seed, v["id"], r))
            if v["split"] == "train":
                lang = "te" if rng.random() < a.telugu_frac else "en"
            else:
                lang = "te" if r % 2 == 1 else "en"
            req, metric = teacher.make_request(rng, df, v["target"], v["task"], lang)
            completion, dec = teacher.solve(df, v["target"], v["task"], metric, rng, lang)
            case = dict(id=f"{v['id']}__r{r}", csv=v["csv"], target=v["target"], task=v["task"],
                        metric=metric, request=req, traps=v["traps"], lang=lang,
                        source=v["source"], split=v["split"], kind=v["kind"])
            items.append(dict(case=case, prompt=f"{profile}\n\n### REQUEST\n{req}", completion=completion))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="build")
    ap.add_argument("--real-dir", default="bank_real")
    ap.add_argument("--synth-per-domain", type=int, default=40)
    ap.add_argument("--skip", nargs="*", default=["sk_breast_cancer"],
                    help="bank datasets to exclude (sk_breast_cancer duplicates oml_wdbc)")
    ap.add_argument("--synth-test-per-domain", type=int, default=10)
    ap.add_argument("--real-variants", type=int, default=4)
    ap.add_argument("--requests-train", type=int, default=3)
    ap.add_argument("--requests-test", type=int, default=2)
    ap.add_argument("--telugu-frac", type=float, default=0.25)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    variants = build_variants(a)
    print(f"{len(variants)} dataset variants "
          f"({sum(v['split'] == 'train' for v in variants)} train / {sum(v['split'] == 'test' for v in variants)} test)")
    items = build_items(variants, a)
    print(f"{len(items)} (prompt, completion) candidates; verifying by execution ...")

    def verify(it):
        try:
            return eh.evaluate_case(it["case"], it["completion"])
        except Exception as e:  # never let one case kill the run
            return dict(id=it["case"]["id"], **{"pass": False}, error=f"harness error: {type(e).__name__}: {e}")

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        results = list(ex.map(verify, items))

    train_rows, test_cases, test_prompts = [], [], []
    rejects = Counter()
    ceiling = {"n": 0, "pass": 0}
    seen = set()
    for it, res in zip(items, results):
        c = it["case"]
        if c["split"] == "train":
            ok = res["pass"] and res.get("target_correct") and res.get("metric_correct") is not False
            if ok and it["prompt"] not in seen:
                seen.add(it["prompt"])
                train_rows.append(dict(prompt=it["prompt"], completion=it["completion"],
                                       source=c["source"], lang=c["lang"], kind=c["kind"], id=c["id"]))
            elif not ok:
                rejects[(res.get("error") or ("not competent" if not res.get("competent") else
                          "leak dependent" if res.get("leak_dependent") else "other"))[:70]] += 1
        else:
            test_cases.append(c)
            test_prompts.append(dict(id=c["id"], prompt=it["prompt"]))
            ceiling["n"] += 1
            ceiling["pass"] += int(bool(res["pass"]))

    pd.DataFrame(train_rows)[["prompt", "completion"]].to_csv(os.path.join(a.out, "train.csv"), index=False)
    pd.DataFrame(train_rows)[["prompt"]].drop_duplicates().to_csv(os.path.join(a.out, "prompts_only.csv"), index=False)
    with open(os.path.join(a.out, "train.jsonl"), "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "test_cases.json"), "w", encoding="utf-8") as f:
        portable = [dict(c, csv=os.path.relpath(c["csv"], a.out).replace("\\", "/")) for c in test_cases]
        json.dump(portable, f, indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, "test_prompts.jsonl"), "w", encoding="utf-8") as f:
        for r in test_prompts:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_train_cand = sum(1 for it in items if it["case"]["split"] == "train")
    stats = dict(
        train_candidates=n_train_cand, train_verified=len(train_rows),
        verified_yield=round(len(train_rows) / max(n_train_cand, 1), 3),
        telugu_rows=sum(r["lang"] == "te" for r in train_rows),
        by_kind=dict(Counter(r["kind"] for r in train_rows)),
        by_source_family=dict(Counter(r["source"].split(":")[0] for r in train_rows)),
        test_cases=len(test_cases),
        teacher_ceiling_on_test=round(ceiling["pass"] / max(ceiling["n"], 1), 3),
        top_rejection_reasons=rejects.most_common(8),
    )
    with open(os.path.join(a.out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
    if len(train_rows) < 1000:
        print(f"\nNOTE: {len(train_rows)} verified rows; Adaption SFT needs >= 1000. "
              "Raise --synth-per-domain or add real datasets.")


if __name__ == "__main__":
    main()
