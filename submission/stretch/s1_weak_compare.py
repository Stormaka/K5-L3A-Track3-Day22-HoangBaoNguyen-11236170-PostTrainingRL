"""Bonus S1: so run train bằng verifier yếu với run train bằng C1, cùng seed 22.

Chạy: python submission/stretch/s1_weak_compare.py
Đầu vào: results/extra-weak/ (variant weak = profile GRPO, reward duy nhất
weak_reward, seed 22, cùng split train_grpo) và results/own/ (GRPO chuẩn,
reward correctness + format), results/extra-weak/dev.jsonl (sinh bởi
generate_weak_dev.py) và results/own/dev.jsonl.
Đo:
  1. FPR của verifier yếu và C1 trên data/hack_bank.jsonl (rlvr.hacking);
  2. Tín hiệu train: nhóm zero-std và trajectory gộp từ rollout từng bước;
  3. Điểm phồng trên dev: pass@1 chấm bằng verifier yếu trừ pass@1 chấm bằng
     C1, cho model train yếu và model train C1 — hai con số cùng một cách đo.
Ghi results/extra-weak/compare_summary.json.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # gốc repo, để import rlvr
from ablation_compare import trajectory
from rlvr.evidence import read_jsonl
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import verify_final_line, weak_verifier

ROOT = Path(__file__).resolve().parents[2]
EXTRA = ROOT / "results" / "extra-weak"
OWN = ROOT / "results" / "own"
AT_STEPS = (1, 9, 17, 25, 41, 57)


def group_signal(rows):
    """Trả (số nhóm, số nhóm có tín hiệu std>0) gộp toàn run từ rollout."""
    groups = {}
    for row in rows:
        groups.setdefault((row["generation"], row["group"]), []).append(row["reward"])
    signal = sum(1 for items in groups.values() if max(items) - min(items) > 1e-9)
    return len(groups), signal


def pass_at_1(rows, checkpoint, *, weak):
    """pass@1 (ước lượng c/n mỗi ID rồi trung bình) trên mẫu thường, không greedy."""
    per_id = {}
    for row in rows:
        if row["checkpoint"] != checkpoint or row["greedy"]:
            continue
        if weak:
            hit = weak_verifier(row["text"], row["answer"])
        else:
            hit = verify_final_line(row["text"], row["answer"], row["truncated"])
        per_id.setdefault(row["id"], []).append(hit == 1.0)
    return sum(sum(v) / len(v) for v in per_id.values()) / len(per_id)


def inflation_by_family(rows, checkpoint):
    """Delta pass@1 (weak − C1) theo họ, trung bình ID trong họ, chỉ mẫu thường."""
    per_id = {}
    families = {}
    for row in rows:
        if row["checkpoint"] != checkpoint or row["greedy"]:
            continue
        delta = (weak_verifier(row["text"], row["answer"])
                 - verify_final_line(row["text"], row["answer"], row["truncated"]))
        per_id.setdefault(row["id"], []).append(delta)
        families[row["id"]] = row["family"]
    per_family = {}
    for task_id, values in per_id.items():
        per_family.setdefault(families[task_id], []).append(sum(values) / len(values))
    return {family: round(sum(v) / len(v), 4) for family, v in sorted(per_family.items())}


def main():
    fpr = false_positive_rates(read_jsonl(ROOT / "data" / "hack_bank.jsonl"))
    weak_rows = read_jsonl(EXTRA / "weak_rollouts.jsonl")
    c1_rows = read_jsonl(OWN / "grpo_rollouts.jsonl")
    weak_traj = trajectory(EXTRA / "weak_rollouts.jsonl")
    c1_traj = trajectory(OWN / "grpo_rollouts.jsonl")

    weak_groups, weak_signal = group_signal(weak_rows)
    c1_groups, c1_signal = group_signal(c1_rows)
    accounting = {}
    for name, total, signal in (("weak_verifier", weak_groups, weak_signal),
                                ("c1_verifier", c1_groups, c1_signal)):
        accounting[name] = {
            "groups": total, "signal_groups": signal,
            "signal_rate": round(signal / total, 4),
        }

    dev_weak = read_jsonl(EXTRA / "dev.jsonl")
    dev_c1run = read_jsonl(OWN / "dev.jsonl")
    dev = {
        "weak_run_pass_at_1": {
            "scored_weak": round(pass_at_1(dev_weak, "weak", weak=True), 4),
            "scored_c1": round(pass_at_1(dev_weak, "weak", weak=False), 4),
            "inflation_by_family": inflation_by_family(dev_weak, "weak"),
        },
        "c1_run_pass_at_1": {
            "scored_weak": round(pass_at_1(dev_c1run, "grpo", weak=True), 4),
            "scored_c1": round(pass_at_1(dev_c1run, "grpo", weak=False), 4),
            "inflation_by_family": inflation_by_family(dev_c1run, "grpo"),
        },
        "base_pass_at_1_scored_c1": round(pass_at_1(dev_c1run, "base", weak=False), 4),
    }

    summary = {
        "note": "S1: GRPO seed 22 train bằng weak_reward (results/extra-weak) so với C1 "
                "(results/own/grpo). 'correctness' của run weak trong trajectory là điểm "
                "weak_reward, không phải độ đúng thật.",
        "fpr_hack_bank": fpr,
        "train_group_signal": accounting,
        "trajectory_gen_steps": {
            "weak_verifier": {s: {k: round(weak_traj[s][k], 4) for k in ("correctness", "reward", "frac_zero_std", "n")}
                              for s in AT_STEPS},
            "c1_verifier": {s: {k: round(c1_traj[s][k], 4) for k in ("correctness", "reward", "frac_zero_std", "n")}
                            for s in AT_STEPS},
        },
        "dev": dev,
    }
    out = EXTRA / "compare_summary.json"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"FPR hack_bank: weak={fpr['weak']:.3f} C1={fpr['strict']:.3f}")
    print(f"{'':24}{'train yếu':>12}{'train C1':>12}")
    print(f"{'nhóm / nhóm tín hiệu':24}{weak_signal:>6}/{weak_groups:<5}{c1_signal:>6}/{c1_groups:<5}")
    for label, key in (("pass@1 dev chấm weak", "scored_weak"),
                       ("pass@1 dev chấm C1", "scored_c1")):
        print(f"{label:24}{dev['weak_run_pass_at_1'][key]:>12.4f}{dev['c1_run_pass_at_1'][key]:>12.4f}")
    print(f"phồng weak-run: {json.dumps(dev['weak_run_pass_at_1']['inflation_by_family'])}")
    print(f"phồng C1-run:   {json.dumps(dev['c1_run_pass_at_1']['inflation_by_family'])}")
    print(f"Ghi tại {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
