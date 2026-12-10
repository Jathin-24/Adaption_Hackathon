"""Arm A driver: upload execution-verified data in raw mode, train, download.

Signatures checked against adaption==0.21.0. Nothing here has been run against
a live account (the author had no API access), so read the printed output.

Steps (each is a separate command so credits are only spent deliberately):

  set ADAPTION_API_KEY=...               (Windows cmd:  set ADAPTION_API_KEY=your_key)
  py adaption_arm_a.py upload            # uploads build/train.jsonl in RAW mode, prints dataset_id
                                         # + recommended hyperparameters. Does NOT start training.
  py adaption_arm_a.py train --dataset-id ID --yes     # starts the AutoScientist run (spends credits)
  py adaption_arm_a.py status --run-id RUN_ID
  py adaption_arm_a.py download --run-id RUN_ID        # saves best-checkpoint.tgz (a LoRA adapter)

Always read the credit estimate on the app's launch screen before `train`.
"""
import argparse
import json
import os
import sys

from adaption import Adaption

DEFAULT_MODEL = "Qwen/Qwen3.5-4B"


def prepare_jsonl(src: str, dst: str):
    """Keep only prompt/completion so the platform sees exactly two columns."""
    n = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
        for line in f:
            r = json.loads(line)
            g.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}, ensure_ascii=False) + "\n")
            n += 1
    return n


def extract_archive(path: str, out_dir: str) -> str:
    """Extract a checkpoint archive that may be gzip, zstd or plain tar (sniffed from
    the file header, not the extension). Returns the folder holding adapter_config.json."""
    import tarfile
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "rb") as f:
        magic = f.read(4)
    if magic[:2] == b"\x1f\x8b":
        with tarfile.open(path, "r:gz") as t:
            t.extractall(out_dir)
    elif magic == b"\x28\xb5\x2f\xfd":
        import zstandard  # pip install zstandard
        with open(path, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as t:
                t.extractall(out_dir)
    else:
        with tarfile.open(path, "r:*") as t:
            t.extractall(out_dir)
    for root, _dirs, files in os.walk(out_dir):
        if "adapter_config.json" in files:
            return root
    raise SystemExit(f"extracted to {out_dir} but found no adapter_config.json; inspect the folder")


def cmd_upload(client, a):
    src = os.path.join(a.build, "train.jsonl")
    dst = os.path.join(a.build, "train_upload.jsonl")
    n = prepare_jsonl(src, dst)
    print(f"prepared {n} rows -> {dst}")
    if n < 1000:
        sys.exit("SFT needs >= 1000 effective rows; build more data first.")
    ds = client.datasets.upload_file(
        dst, name=a.name, processing_mode="raw",
        column_mapping={"prompt": "prompt", "completion": "completion"},
    )
    print("dataset_id:", ds.dataset_id)
    status = client.datasets.wait_for_completion(ds.dataset_id)
    print("processing status:", status)
    try:
        rec = client.autoscientist.recommend_hyperparams(dataset_id=ds.dataset_id, model=a.model)
        print("\nrecommended hyperparameters (nothing launched):")
        print(rec)
    except Exception as e:
        print("recommend_hyperparams failed:", type(e).__name__, e)
    print("\nNEXT: open the app, find this dataset, read the training credit estimate,"
          " then run:  py adaption_arm_a.py train --dataset-id", ds.dataset_id, "--yes")


def cmd_train(client, a):
    if not a.yes:
        sys.exit("Refusing to start training without --yes (this spends credits).")
    run = client.autoscientist.create(
        dataset_id=a.dataset_id,
        model=a.model,
        training_method="instruction",
        max_iterations=a.max_iterations,
        idempotency_key=f"{a.tag}-{a.dataset_id}-{a.model}-{a.max_iterations}",
        # no augmentation rows: they would add unverified data to the verified arm
    )
    print("run id:", run.id, "| status:", run.status, "| method:", getattr(run, "training_method", "?"))
    print("Waiting (this can take a long time; Ctrl+C is safe, the run continues server-side)...")
    run = client.autoscientist.wait_for_completion(run.id)
    print("final status:", run.status, "| iterations:", run.iterations_completed, "/", run.max_iterations,
          "| best_win_rate:", run.best_win_rate)
    if run.status == "failed":
        sys.exit(f"failed: {run.error}")


def cmd_status(client, a):
    run = client.autoscientist.get(a.run_id)
    print(run)


def cmd_download(client, a):
    run = client.autoscientist.get(a.run_id)
    if run.status != "succeeded" or not run.download_available:
        sys.exit(f"not downloadable: status={run.status} download_available={run.download_available}")
    out = a.out
    with client.autoscientist.with_streaming_response.download(run.id) as resp:
        resp.stream_to_file(out)
    print("saved", out)
    adapter_dir = extract_archive(out, a.extract_to)
    print("adapter folder (use as --adapter):", adapter_dir)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("upload")
    u.add_argument("--build", default="build")
    u.add_argument("--name", default="mlbuilder-armA-verified")
    u.add_argument("--model", default=DEFAULT_MODEL)
    t = sub.add_parser("train")
    t.add_argument("--dataset-id", required=True)
    t.add_argument("--model", default=DEFAULT_MODEL)
    t.add_argument("--max-iterations", type=int, default=2)
    t.add_argument("--tag", default="armA", help="label used in the idempotency key (use armB for Arm B)")
    t.add_argument("--yes", action="store_true")
    s = sub.add_parser("status")
    s.add_argument("--run-id", required=True)
    d = sub.add_parser("download")
    d.add_argument("--run-id", required=True)
    d.add_argument("--out", default="best-checkpoint.tgz")
    d.add_argument("--extract-to", default="best-checkpoint")
    x = sub.add_parser("extract", help="extract an already-downloaded archive")
    x.add_argument("--file", default="best-checkpoint.tgz")
    x.add_argument("--extract-to", default="best-checkpoint")
    a = ap.parse_args()
    if a.cmd != "extract" and not os.environ.get("ADAPTION_API_KEY"):
        sys.exit("Set ADAPTION_API_KEY first.")
    if a.cmd == "extract":  # no API needed
        print("adapter folder (use as --adapter):", extract_archive(a.file, a.extract_to))
        return
    client = Adaption()
    {"upload": cmd_upload, "train": cmd_train, "status": cmd_status, "download": cmd_download}[a.cmd](client, a)


if __name__ == "__main__":
    main()
