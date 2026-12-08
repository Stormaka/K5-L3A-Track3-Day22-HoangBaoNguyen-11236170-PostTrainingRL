"""Bonus S2: so ablation GRPO + Dynamic Sampling với GRPO gốc, cùng seed 22.

Chạy: python submission/stretch/ablation_compare.py
Đầu vào: results/abl_online_sampling/ (GRPO bật dynamic_sampling qua
configs/ablation/online_sampling.yaml) và results/own/ (GRPO gốc, không DS).
Cùng seed 22, cùng data_sha256, cùng decoding; khác nhau duy nhất ở Dynamic
Sampling (manifest hai run xác nhận). Ghi kết quả vào
results/abl_online_sampling/compare_summary.json và in bảng tóm tắt.

Định nghĩa đếm nhóm (một "bước sinh" = 30 bước sinh rollout, bỏ 30 bước
dùng lại rollout vì num_iterations=2; mỗi bước dùng 4 nhóm):
  - sinh (generated): số nhóm đã sinh ra trong bước (có thể > 4 do thêm vòng);
  - có tín hiệu (kept): nhóm enter batch, std reward > 0, cho gradient;
  - được bù (filled): nhóm zero-std được bù vào batch khi hết vòng;
  - bị bỏ (dropped): generated - kept - filled, nhóm zero-std bị sampler vứt.
GRPO gốc không có Dynamic Sampling: mọi nhóm sinh ra đều enter batch, kể cả
zero-std (đóng góp gradient bằng 0), nên dropped = 0 và không có filled.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ABL = ROOT / "results" / "abl_online_sampling"
OWN = ROOT / "results" / "own"
GROUPS_PER_STEP = 4  # 32 completion / num_generations 8


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def gen_steps(log):
    """Chỉ bước sinh rollout (bỏ bước dùng lại rollout của num_iterations=2)."""
    return [row for row in log if not row.get("rollout_reused", False)]


def sustained_from(flags):
    """Bước đầu mà điều kiện giữ đúng cho tới cuối cùng, hoặc None."""
    hit = None
    for i, ok in enumerate(flags):
        if ok:
            hit = i if hit is None else hit
        else:
            hit = None
    return hit


def summarize_base(log):
    """GRPO gốc: đếm nhóm zero-std ở các bước sinh (chúng ở lại batch)."""
    steps = gen_steps(log)
    zero_std = [round(row["frac_reward_zero_std"] * GROUPS_PER_STEP) for row in steps]
    generated = GROUPS_PER_STEP * len(steps)
    kept = generated - sum(zero_std)
    return {
        "gen_steps": len(steps),
        "groups_generated": generated,
        "groups_signal": kept,
        "groups_zero_std_in_batch": sum(zero_std),
        "groups_dropped": 0,       # không có sampler, nhóm zero-std vẫn ở lại
        "groups_filled_zero_std": sum(zero_std),  # zero-std vẫn góp mặt trong batch
        "steps_all_zero_std": sum(GROUPS_PER_STEP == z for z in zero_std),
        "first_all_zero_std_step": next((i + 1 for i, z in enumerate(zero_std)
                                         if z == GROUPS_PER_STEP), None),
        "saturation_from_step": sustained_from([GROUPS_PER_STEP == z for z in zero_std]),
        "signal_rate_mean": kept / generated,
    }


def summarize_abl(manifest, log):
    """GRPO + DS: đếm từ bản ghi dynamic_sampling từng bước sinh."""
    records = manifest["train"]["grpo"]["dynamic_sampling"]
    steps = gen_steps(log)
    assert len(records) == len(steps), "bản ghi DS phải khớp số bước sinh"
    generated = sum(r["groups_generated"] for r in records)
    kept = sum(len(r["kept"]) for r in records)
    filled = sum(len(r["filled"]) for r in records)
    dropped = generated - kept - filled
    return {
        "gen_steps": len(records),
        "groups_generated": generated,
        "groups_signal": kept,
        "groups_zero_std_in_batch": filled,
        "groups_dropped": dropped,
        "groups_filled_zero_std": filled,
        "steps_all_zero_std": sum(not r["kept"] for r in records),
        "first_all_zero_std_step": next((i + 1 for i, r in enumerate(records)
                                         if not r["kept"]), None),
        "steps_extra_rounds": sum(r["rounds"] > 1 for r in records),
        "rounds_mean": sum(r["rounds"] for r in records) / len(records),
        "saturation_from_step": sustained_from([not r["kept"] for r in records]),
        "signal_rate_mean": sum(r["signal_rate"] for r in records) / len(records),
    }


def trajectory(rollouts_path):
    """Thống kê gộp theo bước train từ rollout thật: mọi completion đã sinh.

    Cần tách khỏi log train vì ở run bật Dynamic Sampling, `correctness`/`reward`
    trong log chỉ tính vòng sinh cuối cùng, còn các khóa TRL là trung bình các
    vòng; gộp lại từ rollout cho số so sánh được giữa hai run.
    Trả dict theo bước train (bước lẻ) -> correctness, reward, frac_zero_std
    (tỷ lệ completion thuộc nhóm zero-std, khớp định nghĩa `frac_reward_zero_std`
    của TRL) và số completion đã sinh.
    """
    rows = read_jsonl(rollouts_path)
    per_step = {}
    for row in rows:
        per_step.setdefault(row["step"], []).append(row)
    result = {}
    for step in sorted(per_step):
        step_rows = per_step[step]
        groups = {}
        for row in step_rows:
            groups.setdefault((row["generation"], row["group"]), []).append(row["reward"])
        zero = sum(len(items) for items in groups.values()
                   if max(items) - min(items) <= 1e-9)
        # Run weak chỉ có thành phần weak_reward (không có correctness_reward):
        # khi đó điểm verifier yếu làm thay "độ đúng" để so hai run.
        result[step] = {
            "n": len(step_rows),
            "correctness": sum(next(iter(r["rewards"].values())) if "correctness_reward" not in r["rewards"]
                               else r["rewards"]["correctness_reward"] for r in step_rows) / len(step_rows),
            "reward": sum(r["reward"] for r in step_rows) / len(step_rows),
            "frac_zero_std": zero / len(step_rows),
        }
    return result


def crosscheck_base(log, traj):
    """Log `frac_reward_zero_std` của run gốc phải khớp rollout cùng bước."""
    steps = gen_steps(log)
    worst = 0.0
    for row in steps:
        worst = max(worst, abs(row["frac_reward_zero_std"] - traj[row["step"]]["frac_zero_std"]))
    return worst


def main():
    abl_manifest = json.loads((ABL / "manifest.json").read_text(encoding="utf-8"))
    own_manifest = json.loads((OWN / "manifest.json").read_text(encoding="utf-8"))
    assert own_manifest["train"]["grpo"]["config"]["seed"] == \
        abl_manifest["train"]["grpo"]["config"]["seed"] == 22, "phải cùng seed 22"
    assert own_manifest["train"]["grpo"]["data_sha256"] == \
        abl_manifest["train"]["grpo"]["data_sha256"], "phải cùng split train"
    assert abl_manifest["train"]["grpo"]["config"]["epsilon_high"] == 0.2, \
        "ablation phải giữ nguyên clip GRPO, chỉ bật Dynamic Sampling"

    base_log = read_jsonl(OWN / "grpo_log.jsonl")
    abl_log = read_jsonl(ABL / "grpo_log.jsonl")
    base = summarize_base(base_log)
    abl = summarize_abl(abl_manifest, abl_log)

    base_traj = trajectory(OWN / "grpo_rollouts.jsonl")
    abl_traj = trajectory(ABL / "grpo_rollouts.jsonl")
    check = crosscheck_base(base_log, base_traj)
    assert check < 5e-3, f"rollout và log lệch nhau {check:.4f}"

    keys = ("correctness", "reward", "frac_zero_std", "n")
    at = (1, 9, 17, 25, 41, 57)
    summary = {
        "note": "GRPO seed 22: gốc không DS (results/own) vs bật DS (results/abl_online_sampling). "
                "Trajectory gộp từ rollout, mọi completion đã sinh ở mỗi bước train.",
        "group_accounting": {"base_grpo": base, "abl_online_sampling": abl},
        "trajectory_gen_steps": {"base_grpo": {s: {k: round(base_traj[s][k], 4) for k in keys} for s in at},
                                 "abl_online_sampling": {s: {k: round(abl_traj[s][k], 4) for k in keys} for s in at}},
        "crosscheck_base_frac_zero_std_max_diff": round(check, 6),
    }
    out = ABL / "compare_summary.json"
    out.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{'':32}{'GRPO gốc':>14}{'GRPO + DS':>14}")
    for label, key in (("bước sinh rollout", "gen_steps"),
                       ("nhóm đã sinh", "groups_generated"),
                       ("nhóm có tín hiệu", "groups_signal"),
                       ("nhóm zero-std bị bỏ", "groups_dropped"),
                       ("nhóm zero-std trong batch", "groups_zero_std_in_batch"),
                       ("bước toàn zero-std", "steps_all_zero_std"),
                       ("bước toàn zero-std đầu tiên", "first_all_zero_std_step"),
                       ("bước cần vòng thêm", "steps_extra_rounds"),
                       ("bão hòa từ bước sinh", "saturation_from_step")):
        print(f"{label:32}{str(base.get(key)):>14}{str(abl.get(key)):>14}")
    print(f"\nGhi tại {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
