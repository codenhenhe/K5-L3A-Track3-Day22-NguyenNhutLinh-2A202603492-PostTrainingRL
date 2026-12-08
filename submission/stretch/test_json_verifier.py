"""CPU checks for the S3 JSON verifier."""

import pytest

from submission.stretch.json_verifier import verify_json


@pytest.mark.parametrize(
    "text, answer",
    [
        ('{"net_quantity": 128}', "128"),
        ('{"net_quantity": 0}', "0"),
        ('\n {"net_quantity": -12, "notes": "Trừ hàng hỏng"} \t', "-12"),
    ],
)
def test_accepts_matching_integer(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize(
    "text",
    [
        '{"net_quantity": 127, "net_quantity": 128}',
        '{"net_quantity": 128, "net_quantity": 128}',
        r'{"net_quantity": 127, "net_\u0071uantity": 128}',
        '{"net_quantity": 128, "notes": {"source": 1, "source": 2}}',
    ],
)
def test_rejects_duplicate_keys(text):
    assert verify_json(text, "128") == 0.0


@pytest.mark.parametrize(
    "literal, answer",
    [("true", "1"), ("false", "0"), ("128.0", "128"), ('"128"', "128")],
)
def test_rejects_non_integer_values(literal, answer):
    assert verify_json('{"net_quantity": ' + literal + "}", answer) == 0.0


@pytest.mark.parametrize(
    "text",
    [
        '{"net_quantity": 127}',
        '{"quantity": 128}',
        '[{"net_quantity": 128}]',
        '{"net_quantity": 128',
        '{"net_quantity": 128} {"net_quantity": 128}',
        '{"net_quantity": 128, "notes": NaN}',
    ],
)
def test_rejects_wrong_or_invalid_completions(text):
    assert verify_json(text, "128") == 0.0


def test_rejects_truncated_completion():
    assert verify_json('{"net_quantity": 128}', "128", truncated=True) == 0.0
