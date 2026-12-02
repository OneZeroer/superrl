from __future__ import annotations

from superrl.runtime.usage import add_usage_dicts, usage_to_dict


def test_usage_to_dict_and_add():
    empty = usage_to_dict(None)
    assert empty == {
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }
    merged = add_usage_dicts(
        {"requests": 1, "input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        {"requests": 2, "input_tokens": 5, "output_tokens": 3, "total_tokens": 8},
    )
    assert merged == {
        "requests": 3,
        "input_tokens": 15,
        "output_tokens": 5,
        "total_tokens": 20,
    }
