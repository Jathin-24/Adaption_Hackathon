"""Diagnose a downloaded LoRA adapter. Costs no credits.

  !python check_adapter.py --base Qwen/Qwen3.5-4B --adapter best-checkpoint
  !python check_adapter.py --base Qwen/Qwen3.5-4B --adapter best-checkpoint --vlm   # multimodal class
  python check_adapter.py --base Qwen/Qwen3.5-4B --adapter best-checkpoint --load-4bit   # 6 GB GPU

NOT TESTED by the author (needs torch + the model). Each stage is wrapped so a
failure in one prints its error and the remaining stages still run.
Send the full output back.
"""
import argparse
import json
import os
import traceback

import torch


def stage(title):
    print("\n" + "=" * 8, title, "=" * 8, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--vlm", action="store_true", help="load with AutoModelForImageTextToText")
    ap.add_argument("--tokenizer", default=None, help="tokenizer source (e.g. the adapter folder)")
    ap.add_argument("--load-4bit", action="store_true", help="4-bit base model (for GPUs with ~6 GB)")
    ap.add_argument("--prompts", default="build/test_prompts.jsonl")
    ap.add_argument("--n-tokens", type=int, default=120)
    ap.add_argument("--file-only", action="store_true",
                    help="CPU only, no model download: just inspect the adapter file (about 10 seconds)")
    a = ap.parse_args()

    # 1) what is in the adapter file itself
    file_b = None
    stage("1. adapter files")
    try:
        cfg = json.load(open(os.path.join(a.adapter, "adapter_config.json"), encoding="utf-8"))
        keep = ("base_model_name_or_path", "peft_type", "r", "lora_alpha", "target_modules",
                "modules_to_save", "use_rslora", "use_dora")
        print("adapter_config:", {k: cfg.get(k) for k in keep})
        from safetensors import safe_open
        f = safe_open(os.path.join(a.adapter, "adapter_model.safetensors"), "pt")
        keys = list(f.keys())
        print(len(keys), "tensors. first keys:")
        for k in keys[:3]:
            print("   ", k)
        file_b = sum(float(f.get_tensor(k).float().abs().sum()) for k in keys if "lora_B" in k)
        n_b = sum(1 for k in keys if "lora_B" in k)
        print(f"sum|lora_B| in FILE = {file_b:.4f} over {n_b} tensors (0 would mean nothing was learned)")
    except Exception:
        traceback.print_exc()

    if file_b is not None:
        if file_b == 0:
            print("FILE VERDICT: lora_B is all zeros, so training changed nothing. Retraining/rethinking is needed.")
        else:
            print("FILE VERDICT: the adapter contains real learned weights. Training did change the model; "
                  "a 0% score would then be a loading/prompt-format problem, NOT a training problem.")
    if a.file_only:
        return

    # 2) load base + adapter, compare
    stage("2. load base model + adapter")
    model = pm = tok = None
    try:
        from peft import PeftModel
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer or a.base, padding_side="left")
        if a.vlm:
            from transformers import AutoModelForImageTextToText as Cls
        else:
            from transformers import AutoModelForCausalLM as Cls
        if a.load_4bit:
            from transformers import BitsAndBytesConfig
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
            model = Cls.from_pretrained(a.base, quantization_config=q, device_map="auto")
        else:
            try:
                model = Cls.from_pretrained(a.base, dtype=torch.float16, device_map="auto")
            except TypeError:
                model = Cls.from_pretrained(a.base, torch_dtype=torch.float16, device_map="auto")
        print("model class:", type(model).__name__)
        qs = [n for n, _ in model.named_modules() if n.endswith("q_proj")]
        print("example q_proj module names in the model:", qs[:2])
        pm = PeftModel.from_pretrained(model, a.adapter)
        model_b = sum(float(p.detach().float().abs().sum()) for n, p in pm.named_parameters() if "lora_B" in n)
        print(f"sum|lora_B| in MODEL after load = {model_b:.4f}")
        if file_b is not None:
            if file_b > 0 and model_b == 0:
                print("VERDICT: the adapter has learned weights but they did NOT load (key mismatch). "
                      "Try --vlm, or tell the author the printed names above.")
            elif file_b == 0:
                print("VERDICT: the adapter file itself has all-zero lora_B: training produced no change.")
            elif abs(file_b - model_b) / max(file_b, 1e-9) < 0.01:
                print("VERDICT: adapter loaded correctly. If outputs still look untrained, see stage 3.")
            else:
                print("VERDICT: partial load. File vs model sums differ; send this output.")
    except Exception:
        traceback.print_exc()

    # 3) does it change generation?
    stage("3. generation with adapter OFF vs ON (same prompt, greedy)")
    try:
        row = json.loads(open(a.prompts, encoding="utf-8").readline())
        msgs = [{"role": "user", "content": row["prompt"]}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok([text], return_tensors="pt").to(pm.device)

        def gen():
            with torch.no_grad():
                out = pm.generate(**enc, max_new_tokens=a.n_tokens, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

        with pm.disable_adapter():
            off = gen()
        on = gen()
        print("--- adapter OFF ---\n", off[:500])
        print("--- adapter ON ---\n", on[:500])
        print("\nIDENTICAL" if off == on else "\nDIFFERENT (the adapter changes the output)")
        print("starts with ASSUMPTIONS:", on.lstrip().startswith("ASSUMPTIONS"))
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    main()
