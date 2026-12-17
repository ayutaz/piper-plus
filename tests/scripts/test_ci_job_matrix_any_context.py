"""``_Any`` stands in for ``needs`` / ``vars`` / ``secrets`` while the
workflow expressions are evaluated. As a ``dict`` subclass without its own
``__eq__``, two of them compared equal whatever their ``_value`` (CodeQL
py/missing-equals).
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("ci_job_matrix_any", ROOT / "scripts" / "ci_job_matrix.py")
assert _SPEC and _SPEC.loader
ci_job_matrix = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ci_job_matrix
_SPEC.loader.exec_module(ci_job_matrix)
_Any = ci_job_matrix._Any


def test_any_contexts_with_different_values_differ():
    assert _Any("true") != _Any("")
    assert not (_Any("true") == _Any(""))


def test_any_contexts_with_the_same_value_are_equal():
    assert _Any("true") == _Any("true")


def test_any_context_is_not_equal_to_a_plain_dict():
    assert _Any("") != {}


def test_any_context_still_reads_every_key_as_its_value():
    ctx = _Any("x")
    assert ctx.get("anything") == "x"
    assert isinstance(ctx, dict)
