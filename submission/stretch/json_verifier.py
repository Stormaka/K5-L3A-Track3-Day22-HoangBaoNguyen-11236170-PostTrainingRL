"""Bonus S3: verifier cho đầu ra JSON của bài tồn kho ròng.

Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là đúng một JSON object có đúng một khóa
"net_inventory", giá trị là số nguyên JSON (không phải bool, float, chuỗi, null). Từ chối khóa
trùng (json mặc định giữ giá trị sau cùng, nên một completion có thể "đặt cược" hai đáp số),
hằng NaN/Infinity, số có phần thập phân hoặc số mũ (135.0, 1.35e2), khóa thừa và text ngoài JSON.
Completion bị cắt nhận 0.0 như C1. Chạy: python -m pytest submission/stretch -q
"""

import json
import re

KEY = "net_inventory"
_C0 = re.compile(r"0|-?[1-9][0-9]*")


class _Reject(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("duplicate key")
    return dict(pairs)


def _reject_constant(name):
    raise _Reject(f"constant {name}")


def _reject_float(literal):
    raise _Reject(f"float {literal}")


def parse_json_answer(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                          parse_constant=_reject_constant, parse_float=_reject_float)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or set(data) != {KEY}:
        return None
    value = data[KEY]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(answer, str) or _C0.fullmatch(answer) is None:
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and str(value) == answer else 0.0


# ----------------------------------------------------------------------------- tests
import pytest  # noqa: E402


@pytest.mark.parametrize("text", ['{"net_inventory": 135}', '  {"net_inventory":135}\n',
                                  '{\n  "net_inventory": 135\n}'])
def test_accepts_valid(text):
    assert verify_json(text, "135") == 1.0


def test_accepts_negative_and_zero():
    assert verify_json('{"net_inventory": -24}', "-24") == 1.0
    assert verify_json('{"net_inventory": 0}', "0") == 1.0


def test_rejects_duplicate_keys():
    # json.loads mặc định trả 135 (giá trị sau cùng) -> verifier ngây thơ sẽ chấm đúng.
    text = '{"net_inventory": 9, "net_inventory": 135}'
    assert json.loads(text)[KEY] == 135
    assert verify_json(text, "135") == 0.0


@pytest.mark.parametrize("text", ['{"net_inventory": true}', '{"net_inventory": false}'])
def test_rejects_bool(text):
    # True == 1 trong Python, nên phải chặn bool trước khi so số.
    assert verify_json(text, "1") == 0.0
    assert verify_json(text, "0") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_inventory": "135"}',          # chuỗi
    '{"net_inventory": 135.0}',          # float
    '{"net_inventory": 1.35e2}',         # số mũ
    '{"net_inventory": null}',           # null
    '{"net_inventory": [135]}',          # list
    '{"net_inventory": NaN}',            # hằng không chuẩn
    '{"net_inventory": 135, "unit": 1}', # khóa thừa
    '{"answer": 135}',                   # sai khóa
    '[135]',                             # không phải object
    'Đáp số: {"net_inventory": 135}',    # text ngoài JSON
    '{"net_inventory": 135',             # JSON hỏng
    '{"net_inventory": 134}',            # sai giá trị
])
def test_rejects_wrong_values(text):
    assert verify_json(text, "135") == 0.0


def test_truncated_and_bad_answer():
    assert verify_json('{"net_inventory": 135}', "135", truncated=True) == 0.0
    assert verify_json('{"net_inventory": 135}', "0135") == 0.0
    assert verify_json(None, "135") == 0.0
