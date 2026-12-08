"""Bonus S1: sinh completion trên dev cho model train bằng verifier yếu.

Chạy bằng môi trường GPU, sau khi train xong variant weak:
  .venv-gpu/Scripts/python.exe submission/stretch/generate_weak_dev.py
Dùng đúng tham số sinh của DECODING như `python -m gpu.run --action generate`
(4 mẫu temperature 0,8 + 1 greedy, seed 2222) nhưng chỉ với checkpoint "weak",
vì các checkpoint base/grpo/dapo đã có ở results/own/dev.jsonl. Ghi
results/extra-weak/dev.jsonl và cập nhật manifest của run để có nguồn số liệu.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # gốc repo, để import gpu, rlvr
from gpu.generation import batches, load_model
from gpu.preflight import inspect
from rlvr.evidence import json_line, read_jsonl, sha256
from rlvr.prompting import DECODING


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="results/extra-weak")
    parser.add_argument("--adapter-dir", default=".work/adapters-weak")
    parser.add_argument("--data-dir", default="results/data")
    parser.add_argument("--split", choices=("dev", "heldout"), default="dev")
    parser.add_argument("--precision", choices=("auto", "fp16", "bf16"), default="auto")
    parser.add_argument("--batch-size", type=int, default=12)
    args = parser.parse_args()
    if args.split == "heldout":
        raise SystemExit("S1 không chấm held-out: protocol đã khóa cho checkpoint grpo/dapo.")

    import torch
    from transformers import set_seed

    hardware = inspect(args.precision)
    torch.cuda.reset_peak_memory_stats()
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    data_file = Path(args.data_dir) / f"{args.split}.jsonl"
    tasks = read_jsonl(data_file)
    started = time.monotonic()
    set_seed(DECODING["seed"])
    model, tokenizer = load_model(args.precision, Path(args.adapter_dir) / "weak")
    path = run_dir / f"{args.split}.jsonl"
    staged = path.with_suffix(".tmp")
    with staged.open("w", encoding="utf-8", newline="\n") as stream:
        for row in batches(model, tokenizer, tasks, samples=DECODING["n"],
                           temperature=DECODING["temperature"],
                           max_new_tokens=DECODING["max_new_tokens"], batch_size=args.batch_size,
                           checkpoint="weak", source="own", greedy=True):
            stream.write(json_line(row))
    del model, tokenizer
    torch.cuda.empty_cache()
    staged.replace(path)

    # Cùng cơ chế manifest như gpu.run.generate để dòng dữ liệu có nguồn kiểm được.
    from gpu.run import update_manifest

    update_manifest(run_dir, [path], generate_entry=(args.split, {
        "hardware": hardware, "data_sha256": sha256(data_file),
        "per_checkpoint_seconds": {"weak": time.monotonic() - started},
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "batch_size": args.batch_size,
    }))
    print(f"Hoàn tất sinh dev cho weak: {len(tasks)} bài, {time.monotonic() - started:.1f} s.")


if __name__ == "__main__":
    main()
