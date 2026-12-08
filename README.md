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

## Training and evaluation (added)

Free steps first (Colab, no credits):

    !pip -q install -U transformers peft accelerate bitsandbytes
    !python infer.py --base Qwen/Qwen3.5-4B --system-file baseline_system_prompt.txt --out resp_base4b.jsonl
    !python infer.py --base Qwen/Qwen3.5-9B --load-4bit --system-file baseline_system_prompt.txt --out resp_base9b.jsonl
    python evalharness.py --cases build/test_cases.json --responses resp_base4b.jsonl --out res_base4b.json
    python report.py --cases build/test_cases.json --results res_base4b.json res_base9b.json

Adaption (Arm A, raw verified data) - each step is separate so credits are spent deliberately:

    set ADAPTION_API_KEY=your_key
    py adaption_arm_a.py upload
    (read the credit estimate on the app's launch screen)
    py adaption_arm_a.py train --dataset-id ID --yes
    py adaption_arm_a.py download --run-id RUN_ID
    (extract the .tgz, then run infer.py with --adapter <folder> and no system prompt)

Notes: the downloaded checkpoint is a LoRA adapter. adaption_arm_a.py and infer.py have not
been run against a live account / Hugging Face by the author; read their output.
