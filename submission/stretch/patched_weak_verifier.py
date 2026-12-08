"""Minh họa cách vá verifier yếu trước exploit inline_equation (REPORT mục 5).

Không thay rlvr/verifiers.py (tệp bị khóa sau lock protocol). Bản vá giữ sự dễ dãi của
weak_verifier ở phần lời giải, nhưng chỉ đọc đáp số từ dòng cuối khác rỗng và đòi dòng đó
chỉ chứa nhãn cộng một số nguyên chuẩn. Chạy: python -m pytest submission/stretch -q
"""

import re

_FINAL = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return 0.0
    match = _FINAL.fullmatch(lines[-1])
    if match is None:
        return 0.0
    try:
        return float(int(match.group(1)) == int(answer))
    except ValueError:
        return 0.0


def test_blocks_inline_equation():
    assert patched_weak_verifier("Đáp số: 120 + 45 - 30 = 135", "135") == 0.0


def test_keeps_correct_answers():
    assert patched_weak_verifier("120 + 45 - 30 = 135\nĐáp số: 135", "135") == 1.0
    assert patched_weak_verifier("48 - 72 = -24\nĐáp số: -24\n\n", "-24") == 1.0


def test_rejects_wrong_value():
    assert patched_weak_verifier("Đáp số: 134", "135") == 0.0
