"""``PIPER_PLUS_INTRA_THREADS`` parsing against the shared fixture (issue #1081).

``tests/fixtures/ort_session/env_parse_cases.json`` is read by the Python,
Rust, C#, C++ and Go tests, so every runtime reads the variable the same way
(``[env_vars.parsing]`` of ``docs/spec/ort-session-contract.toml``). Python is
the canonical implementation.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from piper_train.ort_utils import _get_env_intra_thread_limit, create_session_options


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = REPO_ROOT / "tests/fixtures/ort_session/env_parse_cases.json"

_FIXTURE = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
_INTRA = _FIXTURE["intra_threads"]


def _expected(expected: int | str) -> int:
    if expected == "auto":
        return _INTRA["auto_detected"]
    if expected == "max":
        return _get_env_intra_thread_limit()
    return int(expected)


@pytest.mark.unit
def test_fixture_schema() -> None:
    assert _FIXTURE["schema_version"] == 1
    assert _INTRA["env_var"] == "PIPER_PLUS_INTRA_THREADS"
    assert _INTRA["cases"]


@pytest.mark.unit
@pytest.mark.parametrize("case", _INTRA["cases"], ids=lambda c: c["name"])
def test_intra_threads_env_parse(case: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    if case["value"] is None:
        monkeypatch.delenv(_INTRA["env_var"], raising=False)
    else:
        monkeypatch.setenv(_INTRA["env_var"], case["value"])

    # min(cores // 2, 4) with 2 * auto_detected cores is auto_detected.
    with patch(
        "piper_train.ort_utils._get_logical_core_count",
        return_value=2 * _INTRA["auto_detected"],
    ):
        opts = create_session_options()

    assert opts.intra_op_num_threads == _expected(case["expected"])
