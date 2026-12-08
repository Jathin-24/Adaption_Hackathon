# ML-builder: data + evaluation pipeline

Run order (Windows: `py` instead of `python3`; heavy steps are faster on Colab):

    pip install pandas scikit-learn joblib numpy
    python selftest.py                       # harness sanity check (expect SELFTEST PASSED)
    python build_bank.py --out bank_real     # real datasets (needs internet); add --offline for built-ins only
    python make_dataset.py --out build --real-dir bank_real --synth-per-domain 30 --workers 4

Outputs in `build/`:
- `train.csv`        prompt,completion  -> Arm A (raw upload to Adaption)
- `prompts_only.csv` prompt column      -> Arm B (Adaption writes the completions)
- `test_cases.json`, `test_prompts.jsonl` -> held-out evaluation (never uploaded)
- `stats.json`       verified yield, rejection reasons, teacher ceiling on the test set

Model output format and the script contract are documented in evalharness.py.
Telugu phrasings in teacher.py were written by Claude: have a Telugu reader review them.
