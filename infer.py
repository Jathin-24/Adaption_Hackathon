"""Generate responses for build/test_prompts.jsonl with a base model, optionally
plus a LoRA adapter downloaded from Adaption.

NOT TESTED by the author (no Hugging Face access in the authoring sandbox).
Run on Colab (T4 GPU). If the session dies, rerun the SAME command: finished prompts are skipped.

  !pip -q install -U transformers peft accelerate bitsandbytes
  # baseline (untuned model, format instructions given as a system prompt):
  !python infer.py --base Qwen/Qwen3.5-4B --system-file baseline_system_prompt.txt --out resp_base4b.jsonl
  # bigger sibling as a second baseline (4-bit to fit a T4):
  !python infer.py --base Qwen/Qwen3.5-9B --load-4bit --system-file baseline_system_prompt.txt --out resp_base9b.jsonl
  # your adapted model (NO system prompt: it learned the format):
  !python infer.py --base Qwen/Qwen3.5-4B --adapter best-checkpoint --out resp_armA.jsonl

Then score:  python evalharness.py --cases build/test_cases.json --responses resp_armA.jsonl --out res_armA.json
"""
import argparse
import json
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.split("</think>")[-1].strip()  # also handles a dangling closing tag


def done_ids(path: str) -> set:
    """ids already written to the output file (so a restarted run skips them)."""
    import os
    ids = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                try:
                    ids.add(json.loads(line)["id"])
                except Exception:
                    pass  # a half-written last line is simply redone
    return ids


def pick_rows(rows, limit=None, sample=None, seed=0):
    """--sample N: seeded random sample (covers every source/domain); --limit N: first N rows."""
    import random
    if sample:
        rows = random.Random(seed).sample(rows, min(sample, len(rows)))
    if limit:
        rows = rows[:limit]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None, help="directory with adapter_model.safetensors")
    ap.add_argument("--tokenizer", default=None,
                    help="tokenizer/chat-template source; pass the adapter folder to use the exact training-time template")
    ap.add_argument("--prompts", default="build/test_prompts.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--system-file", default=None)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--vlm", action="store_true",
                    help="load with AutoModelForImageTextToText (use if the adapter was trained on the multimodal class)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=1400)
    ap.add_argument("--limit", type=int, default=None, help="first N prompts (NOTE: file order is not random)")
    ap.add_argument("--sample", type=int, default=None, help="seeded random sample of N prompts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--default-template", action="store_true",
                    help="do not pass enable_thinking=False to the chat template (try if outputs look malformed)")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.base, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(device_map="auto")
    if a.load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    else:
        kw["torch_dtype"] = torch.float16  # T4 has no bfloat16
    if a.vlm:
        from transformers import AutoModelForImageTextToText as ModelCls
    else:
        ModelCls = AutoModelForCausalLM
    model = ModelCls.from_pretrained(a.base, **kw)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
        active = sum(float(p.detach().float().abs().sum()) for n, p in model.named_parameters() if "lora_B" in n)
        print(f"adapter check: sum|lora_B| = {active:.4f}", flush=True)
        if active == 0:
            raise SystemExit("ADAPTER NOT ACTIVE: lora_B is all zeros after loading (weights did not load). "
                             "Run check_adapter.py, and try --vlm. Refusing to generate untrained output.")
    model.eval()

    system = open(a.system_file, encoding="utf-8").read().strip() if a.system_file else None
    rows = [json.loads(l) for l in open(a.prompts, encoding="utf-8")]
    rows = pick_rows(rows, a.limit, a.sample, a.seed)

    def render(prompt):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        if a.default_template:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        try:  # some templates (Qwen3.x) accept enable_thinking
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    already = done_ids(a.out)
    rows = [r for r in rows if r["id"] not in already]
    print(f"{len(already)} already done, {len(rows)} to generate", flush=True)
    texts = [render(r["prompt"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))  # similar lengths per batch
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as f:
        for s0 in range(0, len(order), a.batch_size):
            idx = order[s0: s0 + a.batch_size]
            enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            for j, i in enumerate(idx):
                gen = out[j][enc["input_ids"].shape[1]:]
                resp = strip_thinking(tok.decode(gen, skip_special_tokens=True))
                f.write(json.dumps({"id": rows[i]["id"], "response": resp}, ensure_ascii=False) + "\n")
            f.flush()  # every finished batch is saved immediately
            n_done = min(s0 + a.batch_size, len(order))
            el = time.time() - t0
            eta = el / n_done * (len(order) - n_done)
            print(f"{n_done}/{len(order)} done | {el / 60:.1f} min elapsed | ~{eta / 60:.0f} min left", flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
