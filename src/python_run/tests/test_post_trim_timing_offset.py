"""Phoneme timing of a trimmed inference points into the delivered audio.

``docs/spec/phoneme-timing-contract.toml`` ``[calculation.post_trim_offset]``
(Issue #1447): the walk runs over the ids the model was fed (Strategy A
padding included) and every entry is shifted by ``(unit_offset_samples -
front_trim_samples)``. Cases: ``tests/fixtures/phoneme_timing/
post_trim_offset_cases.json`` (``scripts/regenerate_post_trim_timing_fixture.py``).

Entry: ``PiperVoice.synthesize_with_timing`` with a fake ORT session that
returns the case's durations and model audio of the case's length.
"""

from __future__ import annotations

import io
import json
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).parent.parent))

from piper_plus.config import PhonemeType, PiperConfig  # noqa: E402
from piper_plus.voice import PiperVoice  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE = REPO_ROOT / "tests/fixtures/phoneme_timing/post_trim_offset_cases.json"
DOC = json.loads(FIXTURE.read_text(encoding="utf-8"))
CASES = DOC["cases"]
TOL_MS = DOC["tolerance_ms"]
SAMPLE_RATE = 22050
HOP = 256
STRATEGY_C_PAD = 6615  # int(22050 * 300 / 1000)

# A text the Strategy C check reads as short / long (one sentence each).
SHORT_TEXT = "はい"
LONG_TEXT = "これはとても長い一つの文です"
# A sentence before the case's sentence: unpadded, EOS duration 0 (no trim).
LEAD_IDS = [1, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 8, 0, 2]


def _id_map() -> dict[str, list[int]]:
    ids = {i for c in CASES for i in c["expected"]["phoneme_ids_fed"]} | set(LEAD_IDS)
    id_map = {"_": [0], "^": [1], "$": [2]}
    for i in sorted(ids - {0, 1, 2}):
        id_map[f"p{i}"] = [i]
    return id_map


def _session(outputs: list[tuple[int, list[float]]]) -> MagicMock:
    """ORT session returning ``(audio_samples, durations)`` per run, in order."""
    session = MagicMock()
    inputs = []
    for name in ("input", "input_lengths", "scales"):
        inp = MagicMock()
        inp.name = name
        inputs.append(inp)
    session.get_inputs.return_value = inputs
    out_audio, out_dur = MagicMock(), MagicMock()
    out_audio.name, out_dur.name = "output", "durations"
    session.get_outputs.return_value = [out_audio, out_dur]
    session.get_providers.return_value = ["CPUExecutionProvider"]
    queue = list(outputs)
    fed: list[list[int]] = []

    def _run(_names, feeds):
        fed.append(np.asarray(feeds["input"]).reshape(-1).tolist())
        n, durations = queue.pop(0)
        # Distinct non-zero samples, so the kept slice can be told apart.
        audio = (np.arange(n, dtype=np.float32) % 997 + 1) / 997.0
        return [
            audio.reshape(1, 1, -1),
            np.asarray(durations, dtype=np.float32).reshape(1, -1),
        ]

    session.run.side_effect = _run
    session.fed = fed
    return session


def _voice(session: MagicMock, unit_ids: list[list[int]]) -> PiperVoice:
    config = PiperConfig(
        num_symbols=200,
        num_speakers=1,
        sample_rate=SAMPLE_RATE,
        hop_size=HOP,
        length_scale=1.0,
        noise_scale=0.4,
        noise_w=0.5,
        phoneme_id_map=_id_map(),
        phoneme_type=PhonemeType.MULTILINGUAL,
    )
    voice = PiperVoice(session=session, config=config)
    sentences = [[f"s{i}"] for i in range(len(unit_ids))]
    voice.phonemize = lambda *_a, **_k: sentences
    by_key = {f"s{i}": ids for i, ids in enumerate(unit_ids)}
    voice._phonemes_to_ids_and_prosody = lambda ph: (list(by_key[ph[0]]), None)
    return voice


def _setup(case: dict):
    """(voice, text, entries to skip, samples before the case's unit)."""
    exp = case["expected"]
    offset = case["inputs"]["unit_offset_samples"]
    unit = (exp["model_audio_samples"], case["inputs"]["durations"])
    if offset == 0:
        session = _session([unit])
        return _voice(session, [case["inputs"]["phoneme_ids"]]), LONG_TEXT, 0, 0
    if offset == STRATEGY_C_PAD:
        session = _session([unit])
        return _voice(session, [case["inputs"]["phoneme_ids"]]), SHORT_TEXT, 0, 0
    lead = (offset, [1.0] * (len(LEAD_IDS) - 1) + [0.0])
    session = _session([lead, unit])
    voice = _voice(session, [LEAD_IDS, case["inputs"]["phoneme_ids"]])
    skip = sum(1 for i in LEAD_IDS if i not in (0, 1, 2))
    return voice, LONG_TEXT, skip, offset


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_timing_points_into_the_delivered_audio(case):
    exp = case["expected"]
    voice, text, skip, lead_samples = _setup(case)
    wav_bytes, timing = voice.synthesize_with_timing(text, sentence_silence=0.0)

    # The model was fed the padded ids.
    assert voice.session.fed[-1] == exp["phoneme_ids_fed"]

    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        n = wav.getnframes()
    pad_c = STRATEGY_C_PAD if text == SHORT_TEXT else 0
    assert n == lead_samples + 2 * pad_c + exp["unit_audio_samples"]
    assert timing is not None
    assert timing.total_duration_ms == pytest.approx(
        n / SAMPLE_RATE * 1000.0, abs=TOL_MS
    )

    got = timing.phonemes[skip:]
    want = exp["entries"]
    assert [p.phoneme for p in got] == [f"p{e['phoneme_id']}" for e in want]
    for p, e in zip(got, want, strict=True):
        assert p.start_ms == pytest.approx(e["start_ms"], abs=TOL_MS), (p, e)
        assert p.end_ms == pytest.approx(e["end_ms"], abs=TOL_MS), (p, e)
        assert p.duration_ms == pytest.approx(e["duration_ms"], abs=TOL_MS), (p, e)
        # Inside the unit's delivered audio.
        assert exp["unit_start_ms"] - TOL_MS <= p.start_ms
        assert p.end_ms <= exp["unit_end_ms"] + TOL_MS
