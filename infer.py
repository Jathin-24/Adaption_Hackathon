"""Generate responses for build/test_prompts.jsonl with a base model, optionally
plus a LoRA adapter downloaded from Adaption.

NOT TESTED by the author (no Hugging Face access in the authoring sandbox).
Run on Colab (T4 GPU):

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

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def strip_thinking(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    return text.split("</think>")[-1].strip()  # also handles a dangling closing tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None, help="directory with adapter_model.safetensors")
    ap.add_argument("--prompts", default="build/test_prompts.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--system-file", default=None)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=1400)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.base, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(device_map="auto")
    if a.load_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
    else:
        kw["torch_dtype"] = torch.float16  # T4 has no bfloat16
    model = AutoModelForCausalLM.from_pretrained(a.base, **kw)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()

    system = open(a.system_file, encoding="utf-8").read().strip() if a.system_file else None
    rows = [json.loads(l) for l in open(a.prompts, encoding="utf-8")]
    if a.limit:
        rows = rows[: a.limit]

    def render(prompt):
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        try:  # some templates (Qwen3.x) accept enable_thinking
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    texts = [render(r["prompt"]) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))  # similar lengths per batch
    results = {}
    for s in range(0, len(order), a.batch_size):
        idx = order[s: s + a.batch_size]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        for j, i in enumerate(idx):
            gen = out[j][enc["input_ids"].shape[1]:]
            results[i] = strip_thinking(tok.decode(gen, skip_special_tokens=True))
        print(f"{min(s + a.batch_size, len(order))}/{len(order)} done", flush=True)

    with open(a.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            f.write(json.dumps({"id": r["id"], "response": results[i]}, ensure_ascii=False) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
