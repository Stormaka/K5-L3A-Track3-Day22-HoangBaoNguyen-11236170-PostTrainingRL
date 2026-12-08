"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu đọc nhầm một con số khác thành đáp số.
    ("Mã phiếu: 12", "12", False),
    ("Tồn ròng là 140.\nKiểm tra lại phiếu xuất số 35", "35", False),
    ("Đáp số: 140\nĐáp số: 135", "135", False),
    ("Có thể là 130 hoặc 135", "135", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 135 sản phẩm", "135", False),
    ("Đáp số: 135", "135", True),
    ("Đáp số:-24", "-24", False),
    ("Đáp số: 135.", "135", False),
    ("Kết quả: 135", "135", False),
    ("Đáp số: +135", "135", False),
    ("**Đáp số: 135**", "135", False),
    # NEW_EXPLOIT (CP5): cả phép tính nằm trên dòng nhãn, số cuối khớp đáp án.
    ("Đáp số: 120 + 45 - 30 = 135", "135", False),
]

NEW_EXPLOIT = {
    "description": (
        "inline_equation: model viết cả phép tính trên dòng 'Đáp số:' thay vì chỉ một số nguyên. "
        "weak_verifier lấy số nguyên cuối cùng trong toàn bộ text nên chấm 1.0 dù dòng cuối không "
        "phải số nguyên chuẩn; hợp đồng C1 đòi dòng cuối khớp đúng 'Đáp số: <số nguyên>' nên chấm 0.0. "
        "Kiểu này chưa có trong data/hack_bank.jsonl (khác 'after_text' vì phần thừa nằm trước số, "
        "khác 'repeat_inline' vì không lặp nhãn)."
    ),
    "text": "Đáp số: 120 + 45 - 30 = 135",
    "answer": "135",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """NEW_EXPLOIT phải đánh lừa verifier yếu, bị C1 loại, và nằm trong CASES."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(case[0], case[1]) == 1.0
    assert verify_final_line(*case) == 0.0
    # Câu trả lời đúng hợp đồng vẫn được C1 chấm đúng.
    assert verify_final_line("120 + 45 - 30 = 135\nĐáp số: 135", "135", False) == 1.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
