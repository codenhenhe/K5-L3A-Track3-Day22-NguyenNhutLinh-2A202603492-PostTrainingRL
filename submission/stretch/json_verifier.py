"""S3 verifier for a JSON completion containing an integer net quantity."""

import json

from rlvr.verifiers import verify_integer


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    """Score a complete JSON object with a matching integer net_quantity.

    Additional fields are allowed. Every object must have unique keys.
    The reference answer uses the same canonical integer format as C0.
    """
    if not isinstance(text, str) or truncated is not False:
        return 0.0
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except (ValueError, RecursionError):
        return 0.0
    if not isinstance(payload, dict):
        return 0.0
    quantity = payload.get("net_quantity")
    if type(quantity) is not int:
        return 0.0
    return verify_integer(str(quantity), answer)
