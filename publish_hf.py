"""Publish the trained LoRA adapter (and optionally the dataset) to Hugging Face.

Needs NO GPU and NO model download. Defaults to PRIVATE repos: flip to public
(--public, or in the repo settings) once the evaluation numbers exist.

  # token needs WRITE access. In Colab:  os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
  python publish_hf.py --repo-id YOUR_USER/ml-builder-qwen3.5-4b-lora --adapter best-checkpoint \
      --run-id 047157e3-447e-436b-af0c-10c4ea4819ea --dry-run          # writes the card, uploads nothing
  python publish_hf.py ... (same, without --dry-run)                    # uploads, private
  python publish_hf.py ... --results res_armA.json --baseline res_base4b.json --public

  # dataset (train.jsonl + test bundle):
  python publish_hf.py --repo-id X --adapter best-checkpoint --dataset-repo YOUR_USER/ml-builder-data --dataset-dir build

The model card states what was and was not measured. If you pass no --results,
it says the evaluation is pending: it never invents numbers.
"""
import argparse
import json
import os
import shutil
import tempfile

BASE_DEFAULT = "Qwen/Qwen3.5-4B"


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def train_log(adapter_dir):
    st = load_json(os.path.join(adapter_dir, "trainer_state.json"))
    if not st or "log_history" not in st:
        return None
    losses = [(h.get("step"), h["loss"]) for h in st["log_history"] if "loss" in h]
    if not losses:
        return None
    return dict(steps=st.get("global_step"), epochs=st.get("epoch"),
                first_loss=round(losses[0][1], 4), last_loss=round(losses[-1][1], 4))


def eval_table(results_path, baseline_path):
    res = load_json(results_path) if results_path else None
    if not res:
        return ("**Evaluation: pending.** No held-out scores are reported for this checkpoint yet. "
                "Do not assume it works until evaluation results are added here.\n")
    base = load_json(baseline_path) if baseline_path else None
    keys = [("pass_rate", "Passes all checks"), ("run_rate", "Script runs"),
            ("usable_model_rate", "Saves a usable model"), ("competent_rate", "Competent vs reference baseline"),
            ("leak_dependent_rate", "Depends on leak/ID columns (lower is better)"),
            ("target_correct_rate", "Target column identified")]
    head = "| Metric | This adapter |" + (" Untuned base + system prompt |" if base else "") + "\n"
    head += "|---|---|" + ("---|" if base else "") + "\n"
    rows = ""
    for k, label in keys:
        rows += f"| {label} | {res['summary'][k] * 100:.1f}% |"
        if base:
            rows += f" {base['summary'][k] * 100:.1f}% |"
        rows += "\n"
    return (f"Held-out test: {res['summary']['n_cases']} prompts from dataset domains never seen in training. "
            "Scores come from executing each generated script and scoring the saved model on hidden rows.\n\n"
            + head + rows)


def model_card(a, stats, tlog, cfg):
    fam = (stats or {}).get("by_source_family", {})
    total = sum(fam.values()) or None
    syn = f"{fam.get('synthetic', 0) / total * 100:.0f}%" if total else "most"
    ceiling = (stats or {}).get("teacher_ceiling_on_test")
    trained_on = (cfg or {}).get("base_model_name_or_path")
    base_note = (f"\n\nThe adapter config lists `{trained_on}` as its training base; this card uses `{a.base}`."
                 if trained_on and trained_on != a.base else "")
    r = (cfg or {}).get("r", "?")
    alpha = (cfg or {}).get("lora_alpha", "?")
    log = (f"Training log: {tlog['steps']} steps, {tlog['epochs']} epochs, loss {tlog['first_loss']} -> {tlog['last_loss']}.\n"
           if tlog else "")
    return f"""---
base_model: {a.base}
library_name: peft
tags: [lora, peft, machine-learning, code-generation, tabular, telugu]
language: [en, te]
---

# ML-builder LoRA adapter for {a.base}

Given a **dataset profile** (column types, missing values, ID-like columns, one-to-one column pairs, 3 sample rows) and a plain-language request in **English or Telugu**, the model is trained to answer with (1) an ASSUMPTIONS block (target, task, metric, excluded columns) and (2) one complete scikit-learn script that avoids ID and target-leak columns, fits a Pipeline, saves `model.joblib` and prints a final JSON line.

Built for the Adaption *Adaptive Intelligence Challenge*. Trained with Adaption AutoScientist{f' (run `{a.run_id}`)' if a.run_id else ''}.

## Evaluation
{eval_table(a.results, a.baseline)}
{f"Reference ceiling: a rule-based teacher passes {ceiling * 100:.1f}% of the same test prompts." if (ceiling and a.results) else ""}

## Training data
- {total if total else '~1,200'} execution-verified (prompt, completion) pairs. Each completion was run on its dataset and kept only if it passed the checks.
- About {syn} of the rows come from synthetic datasets; the rest from public OpenML/scikit-learn datasets. Whole domains and about a third of the real datasets are held out for testing.
- About a quarter of the requests are Telugu. The Telugu phrasings were drafted by an AI assistant and have had limited native-speaker review.
- Adapter: LoRA r={r}, alpha={alpha}. {log}
## Usage
```python
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("{a.repo_id}")   # training-time chat template
base = AutoModelForImageTextToText.from_pretrained("{a.base}", device_map="auto")
model = PeftModel.from_pretrained(base, "{a.repo_id}")
```
The prompt must follow the profile format produced by `profiler.py` in the project repo{f' ({a.code_url})' if a.code_url else ''}.
**Important:** the adapter's weight names contain `language_model`, so the base must be loaded as the multimodal class (`AutoModelForImageTextToText`). Loading it with `AutoModelForCausalLM` can silently leave the adapter inactive. Verify that outputs start with `ASSUMPTIONS`.{base_note}

## Limitations
- Tabular classification/regression from a single CSV only. Not a general coding model.
- Generated code must be run in a sandbox; review it before using it on real data.
- Most training data is synthetic; behaviour on unusual real-world schemas is unproven.
- License: follows the base model's license (see {a.base}); check it before commercial use.
"""


def dataset_card(a, stats):
    s = json.dumps(stats, indent=1) if stats else "(stats.json not found)"
    return f"""---
language: [en, te]
tags: [machine-learning, code-generation, tabular, telugu]
---
# ML-builder verified training data

Rows are `prompt` (dataset profile + English/Telugu request) and `completion` (assumptions + script). Every completion was executed on its dataset and kept only if it passed leakage and competence checks. The test bundle (`test_cases.json`, `test_prompts.jsonl`, `test_data/`) covers domains never used for training.

Sources: synthetic datasets plus public OpenML / scikit-learn datasets (prompts embed profiles and 3 sample rows). **Check the original dataset licenses before reuse.**

Build statistics:
```json
{s}
```
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--adapter", required=True, help="folder containing adapter_config.json")
    ap.add_argument("--base", default=BASE_DEFAULT)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--results", default=None)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--stats", default="build/stats.json")
    ap.add_argument("--code-url", default=None)
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dataset-repo", default=None)
    ap.add_argument("--dataset-dir", default="build")
    a = ap.parse_args()

    if not os.path.exists(os.path.join(a.adapter, "adapter_config.json")):
        raise SystemExit(f"{a.adapter} has no adapter_config.json")
    stats = load_json(a.stats)
    card = model_card(a, stats, train_log(a.adapter), load_json(os.path.join(a.adapter, "adapter_config.json")))

    stage = tempfile.mkdtemp()
    for name in os.listdir(a.adapter):
        src = os.path.join(a.adapter, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(stage, name))
    with open(os.path.join(stage, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)

    ds_files = []
    if a.dataset_repo:
        for name in ("train.jsonl", "stats.json", "test_cases.json", "test_prompts.jsonl"):
            p = os.path.join(a.dataset_dir, name)
            if os.path.exists(p):
                ds_files.append((p, name))
        td = os.path.join(a.dataset_dir, "test_data")
        if os.path.isdir(td):
            ds_files += [(os.path.join(td, n), f"test_data/{n}") for n in sorted(os.listdir(td))]

    print("MODEL repo:", a.repo_id, "| visibility:", "PUBLIC" if a.public else "private")
    for n in sorted(os.listdir(stage)):
        print(f"   {n:32} {os.path.getsize(os.path.join(stage, n)) / 1e6:8.2f} MB")
    if a.dataset_repo:
        print("DATASET repo:", a.dataset_repo, f"({len(ds_files)} files)")
    if a.dry_run:
        print("\n--- model card preview ---\n" + card)
        print("(dry run: nothing uploaded)")
        return

    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN (a token with WRITE access) first.")
    api = HfApi(token=token)
    api.create_repo(a.repo_id, repo_type="model", private=not a.public, exist_ok=True)
    api.upload_folder(folder_path=stage, repo_id=a.repo_id, repo_type="model", commit_message="LoRA adapter + card")
    print("model:", f"https://huggingface.co/{a.repo_id}")
    if a.dataset_repo:
        api.create_repo(a.dataset_repo, repo_type="dataset", private=not a.public, exist_ok=True)
        with open(os.path.join(stage, "DATASET_README.md"), "w", encoding="utf-8") as f:
            f.write(dataset_card(a, stats))
        api.upload_file(path_or_fileobj=os.path.join(stage, "DATASET_README.md"), path_in_repo="README.md",
                        repo_id=a.dataset_repo, repo_type="dataset")
        for src, dest in ds_files:
            api.upload_file(path_or_fileobj=src, path_in_repo=dest, repo_id=a.dataset_repo, repo_type="dataset")
        print("dataset:", f"https://huggingface.co/datasets/{a.dataset_repo}")
    if not a.public:
        print("Repos are PRIVATE. After the evaluation passes, rerun with --public (or change it in the repo settings).")


if __name__ == "__main__":
    main()
