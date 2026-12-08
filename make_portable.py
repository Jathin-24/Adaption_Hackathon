"""Make an existing build/ folder portable (e.g. built on Windows, used in Colab).

Copies every test CSV into build/test_data/ and rewrites build/test_cases.json to
use relative paths. Keeps a backup as test_cases.json.bak. Safe to run twice.

  py make_portable.py --build build
"""
import argparse
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="build")
    a = ap.parse_args()
    path = os.path.join(a.build, "test_cases.json")
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    dest = os.path.join(a.build, "test_data")
    os.makedirs(dest, exist_ok=True)
    moved = 0
    for c in cases:
        src = c["csv"]
        if not os.path.isabs(src) and not (len(src) > 1 and src[1] == ":"):
            continue  # already relative
        name = os.path.basename(src.replace("\\", "/"))
        target = os.path.join(dest, name)
        if os.path.exists(src):
            shutil.copy2(src, target)
        elif not os.path.exists(target):
            raise SystemExit(f"missing test CSV: {src}")
        c["csv"] = f"test_data/{name}"
        moved += 1
    if moved:
        shutil.copy2(path, path + ".bak")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(cases, f, indent=1, ensure_ascii=False)
    total = sum(os.path.getsize(os.path.join(dest, n)) for n in os.listdir(dest))
    print(f"{moved} paths made relative; test_data/ = {len(os.listdir(dest))} files, {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
