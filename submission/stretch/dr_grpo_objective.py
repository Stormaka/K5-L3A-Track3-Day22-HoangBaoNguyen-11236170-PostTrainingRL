"""Bonus S4: biến thể objective kiểu Dr. GRPO, có ví dụ tính tay kèm test.

Hai thay đổi so với GRPO của CP2 (rlvr/objectives.py):
1. Advantage không chia std (scale="none"): A_i = r_i - mean(r). GRPO chia cho std nhóm nên
   nhóm gần như đồng điểm (std nhỏ, bài quá dễ hoặc quá khó) bị khuếch đại.
2. Gộp loss chia cho hằng số (số completion x max_len) thay vì độ dài từng completion, nên
   không còn thiên lệch theo độ dài: GRPO cho mỗi token của completion ngắn trọng số lớn hơn,
   nên khi advantage âm, model được "khuyến khích" kéo dài câu trả lời sai.

Ví dụ tính tay (G = 4, eps = 1e-4):
  rewards [1, 0, 0, 0]: mean 0.25, std mẫu = sqrt(0.75/3) = 0.5
    GRPO:    A = [0.75, -0.25, -0.25, -0.25] / 0.5001 ≈ [1.49970, -0.49990, -0.49990, -0.49990]
    Dr.GRPO: A = [0.75, -0.25, -0.25, -0.25]
  rewards [1, 1, 0, 0]: mean 0.5, std mẫu = sqrt(1/3) ≈ 0.57735
    GRPO:    A ≈ ±0.86588 ; Dr.GRPO: A = ±0.5
  -> tỷ lệ |A| của completion đúng giữa nhóm (1,0,0,0) và (1,1,0,0):
     GRPO 1.49970/0.86588 ≈ 1.732 ; Dr.GRPO 0.75/0.5 = 1.5.

  Token loss [[-1], [1, 1, 1]], mask toàn 1, max_len = 4:
    GRPO    = mean(-1/1, 3/3)        = 0.0
    DAPO    = (-1 + 3) / 4 token     = 0.5
    Dr.GRPO = (-1 + 3) / (2 x 4)     = 0.25
  Completion sai dài [[1]*4] so với ngắn [[1]] (advantage âm -> token loss dương):
    GRPO cho cả hai loss 1.0 (độ dài không đổi gì); Dr.GRPO cho 1.0 và 0.25, tức completion
    sai dài bị phạt tổng nhiều hơn, khử thiên lệch "càng sai càng dài".

Chạy: python -m pytest submission/stretch -q
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if isinstance(max_len, bool) or not isinstance(max_len, int) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    # Tận dụng kiểm tra hình dạng/mask của aggregate_loss.
    aggregate_loss(per_token, mask, "dapo")
    if any(sum(row) > max_len for row in mask):
        raise ValueError("Số token giữ lại vượt max_len.")
    if not per_token:
        return 0.0
    total = sum(value for row, flags in zip(per_token, mask)
                for value, flag in zip(row, flags) if flag == 1)
    return total / (len(per_token) * max_len)


# ----------------------------------------------------------------------------- tests
import pytest  # noqa: E402


def test_hand_advantages():
    assert dr_grpo_advantages([1, 0, 0, 0], 4) == pytest.approx([0.75, -0.25, -0.25, -0.25])
    assert dr_grpo_advantages([1, 1, 0, 0], 4) == pytest.approx([0.5, 0.5, -0.5, -0.5])
    grpo, _ = group_advantages([1, 0, 0, 0], 4)
    assert grpo == pytest.approx([0.75 / 0.5001, -0.25 / 0.5001, -0.25 / 0.5001, -0.25 / 0.5001])


def test_std_bias_ratio():
    grpo_a = group_advantages([1, 0, 0, 0], 4)[0][0]
    grpo_b = group_advantages([1, 1, 0, 0], 4)[0][0]
    assert grpo_a / grpo_b == pytest.approx(math.sqrt(3), rel=1e-3)
    assert dr_grpo_advantages([1, 0, 0, 0], 4)[0] / dr_grpo_advantages([1, 1, 0, 0], 4)[0] == 1.5


def test_hand_loss_vs_grpo_dapo():
    tokens, mask = [[-1], [1, 1, 1]], [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5
    assert dr_grpo_loss(tokens, mask, 4) == 0.25


def test_length_bias_removed():
    long_wrong, short_wrong = ([[1.0] * 4], [[1] * 4]), ([[1.0]], [[1]])
    assert aggregate_loss(*long_wrong, "grpo") == aggregate_loss(*short_wrong, "grpo") == 1.0
    assert dr_grpo_loss(*long_wrong, 4) == 1.0
    assert dr_grpo_loss(*short_wrong, 4) == 0.25


def test_masked_and_invalid():
    assert dr_grpo_loss([[3, 5]], [[1, 0]], 4) == 0.75
    assert dr_grpo_loss([], [], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [[1]], 0)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1, 1]], [[1, 1]], 1)
