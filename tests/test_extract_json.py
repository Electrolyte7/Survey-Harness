from __future__ import annotations

import pytest

from src.harness.agents.planner import extract_json


def test_plain_json():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_json_fence():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_bare_fence():
    assert extract_json('```\n{"a": 1}\n```') == {"a": 1}


def test_json_embedded_in_prose():
    assert extract_json('Sure:\n{"a": 1, "b": [2, 3]}\nDone') == {"a": 1, "b": [2, 3]}


def test_fence_with_surrounding_prose():
    assert extract_json('Here you go:\n\n```json\n{"a": 1}\n```\n\nHope it helps!') == {"a": 1}


def test_nested_object_recovered():
    assert extract_json('prefix {"a": {"b": 1}} suffix') == {"a": {"b": 1}}


@pytest.mark.parametrize("bad", ["", "   \n ", "no json here", None, 123])
def test_bad_input_raises_valueerror(bad):
    with pytest.raises(ValueError):
        extract_json(bad)


def test_malformed_json_raises():
    with pytest.raises(ValueError):
        extract_json("{not valid}")
