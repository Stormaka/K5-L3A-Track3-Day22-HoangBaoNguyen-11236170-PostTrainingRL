"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value)


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


_SUMMARY_SCHEMA = {
    "checkpoint": _nonempty_str, "family": _nonempty_str, "id": _nonempty_str,
    "sample_idx": lambda v: _is_int(v) and v >= 0,
    "greedy": lambda v: isinstance(v, bool), "formatted": lambda v: isinstance(v, bool),
    "truncated": lambda v: isinstance(v, bool),
    "correct": lambda v: _is_int(v) and v in (0, 1),
    "length": lambda v: _is_int(v) and v >= 0,
}


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    for data in (a, b, families):
        if not isinstance(data, dict):
            raise ValueError("a, b, families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("Ba dict phải có cùng tập ID và ít nhất một ID.")
    if not all(_nonempty_str(task_id) for task_id in ids):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_number(a[i]) and _is_number(b[i]) for i in ids):
        raise ValueError("Giá trị a, b phải là số hữu hạn.")
    if not all(_nonempty_str(families[i]) for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters <= 0:
        raise ValueError("iters phải là int dương.")
    if not _is_int(seed):
        raise ValueError("seed phải là int.")

    strata: dict[str, list[float]] = {}
    for task_id in sorted(ids, key=lambda i: (families[i], i)):
        strata.setdefault(families[task_id], []).append(a[task_id] - b[task_id])
    ordered = [strata[family] for family in sorted(strata)]
    total = sum(len(deltas) for deltas in ordered)
    point = sum(delta for deltas in ordered for delta in deltas) / total

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = 0.0
        for deltas in ordered:
            m = len(deltas)
            for _ in range(m):
                drawn += deltas[rng.randrange(m)]
        means.append(drawn / total)
    means.sort()
    # Chỉ số nearest-rank ceil(p * iters) - 1, tính bằng số nguyên để tránh sai số float.
    lo_index = (25 * iters + 999) // 1000 - 1
    hi_index = (975 * iters + 999) // 1000 - 1
    return point, means[lo_index], means[hi_index]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows phải là list.")
    if isinstance(k_list, (str, bytes)) or not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list phải là dãy int dương.")
    k_values = list(k_list)
    if not k_values or not all(_is_int(k) and k > 0 for k in k_values) or len(set(k_values)) != len(k_values):
        raise ValueError("k_list phải gồm int dương không trùng.")
    if not rows:
        return {}

    pairs: dict[tuple[str, str], dict] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for key, valid in _SUMMARY_SCHEMA.items():
            if key not in row or not valid(row[key]):
                raise ValueError(f"Trường {key} sai hoặc thiếu.")
        pair = pairs.setdefault((row["checkpoint"], row["id"]),
                                {"family": row["family"], "indices": set(), "sampled": [], "greedy": []})
        if pair["family"] != row["family"]:
            raise ValueError(f"ID {row['id']} thuộc nhiều họ.")
        if row["sample_idx"] in pair["indices"]:
            raise ValueError(f"Trùng sample_idx cho {row['id']}.")
        pair["indices"].add(row["sample_idx"])
        pair["greedy" if row["greedy"] else "sampled"].append(row)
    for (_, task_id), pair in pairs.items():
        if not pair["sampled"] or len(pair["greedy"]) != 1:
            raise ValueError(f"{task_id} cần ít nhất một mẫu thường và đúng một greedy.")
        if max(k_values) > len(pair["sampled"]):
            raise ValueError(f"k lớn hơn số mẫu thường của {task_id}.")

    def block(selected: list[dict]) -> dict:
        all_rows = [row for pair in selected for row in pair["sampled"] + pair["greedy"]]
        stats = {}
        for k in k_values:
            stats[f"pass_at_{k}"] = _mean(
                pass_at_k(len(pair["sampled"]), sum(r["correct"] for r in pair["sampled"]), k)
                for pair in selected)
        stats["greedy_accuracy"] = _mean(pair["greedy"][0]["correct"] for pair in selected)
        stats["format_rate"] = _mean(float(row["formatted"]) for row in all_rows)
        stats["truncation_rate"] = _mean(float(row["truncated"]) for row in all_rows)
        stats["mean_length"] = _mean(row["length"] for row in all_rows)
        return stats

    summary = {}
    for checkpoint in sorted({key[0] for key in pairs}):
        selected = [pairs[key] for key in sorted(pairs) if key[0] == checkpoint]
        result = block(selected)
        result["by_family"] = {
            family: block([pair for pair in selected if pair["family"] == family])
            for family in sorted({pair["family"] for pair in selected})
        }
        summary[checkpoint] = result
    return summary
