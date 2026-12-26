"""--speaker-embedding .npy files read as every runtime reads them (Issue #1422).

``tests/fixtures/speaker_embedding/cases.json`` (made by
``scripts/regenerate_speaker_embedding_fixture.py`` from ``np.load``) lists
small .npy files and either the float32 values they give or the reason they
are an error (``dtype``, ``fortran_order``, ``truncated``). The Rust, Go, C#
and C++ CLIs read the same cases; here the files go through
``InferenceConfig.from_args``, which the CLI's ``--speaker-embedding`` uses.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from piper_plus.inference_config import InferenceConfig


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "speaker_embedding"
CASES = json.loads((FIXTURE_DIR / "cases.json").read_text(encoding="utf-8"))["cases"]


def _args(path: Path) -> MagicMock:
    args = MagicMock()
    args.model = "/tmp/model.onnx"
    args.config = None
    args.speaker = None
    args.noise_scale = None
    args.length_scale = None
    args.noise_w = None
    args.volume = 1.0
    args.sentence_silence = 0.0
    args.output_raw = False
    args.output_file = None
    args.output_dir = None
    args.auto_play = False
    args.cuda = False
    args.input_file = []
    args.text = None
    args.speaker_embedding = str(path)
    return args


@pytest.mark.unit
@pytest.mark.parametrize("case", CASES, ids=[c["file"] for c in CASES])
def test_npy_case(case: dict) -> None:
    path = FIXTURE_DIR / case["file"]
    if "error" in case:
        with pytest.raises(ValueError, match=case["error"]):
            InferenceConfig.from_args(_args(path))
        return
    config = InferenceConfig.from_args(_args(path))
    got = np.asarray(config.speaker_embedding, dtype=np.float32)
    expected = np.asarray(case["values"], dtype=np.float64).astype(np.float32)
    assert got.shape == expected.shape
    assert np.array_equal(got, expected), (got, expected)


@pytest.mark.unit
def test_fixture_is_current() -> None:
    """The files are what the generator writes (regenerate after changing it)."""
    import importlib.util

    script = REPO_ROOT / "scripts" / "regenerate_speaker_embedding_fixture.py"
    spec = importlib.util.spec_from_file_location("_regen_spk_fixture", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    files, cases = module.build()
    assert (FIXTURE_DIR / "cases.json").read_text(encoding="utf-8") == module.render(
        cases
    )
    for name, data in files.items():
        assert (FIXTURE_DIR / name).read_bytes() == data, name
