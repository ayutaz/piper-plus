"""Tests for ``piper_train.tools.eval_zs_secs`` (issue #1443).

Cross-utterance speaker similarity, normalized as on the research branch
``feat/zero-shot-speaker-identity``::

    normalized_transfer = (cross - floor) / (ceiling - floor)

``cross`` is the mean cosine of every synthesized clip with every real
utterance of the speaker, after the utterances used to condition the
synthesis are removed by path and by sha256. ``ceiling`` is the mean over the
upper triangle of the real utterances with each other, and ``floor`` the mean
of the real utterances with the other speakers' utterances.
"""

from __future__ import annotations

import json
import pathlib
import shutil

import numpy as np
import onnx
import pytest
import soundfile as sf
from onnx import TensorProto, helper, numpy_helper

from piper_train.tools import eval_zs_secs as secs


pytestmark = pytest.mark.unit


SR = 22050


def _write(path: pathlib.Path, audio: np.ndarray, sr: int = SR) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio.astype(np.float32), sr, subtype="FLOAT")
    return path


def _noise(seed: int, seconds: float = 0.5, sr: int = SR) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(int(sr * seconds)) * 0.1


def _alternating(
    seed: int, shape: str = "tilt", seconds: float = 0.5, sr: int = SR
) -> np.ndarray:
    """Noise whose colour flips every 50 ms.

    The front end subtracts each fbank bin's mean over time, so a steady
    colour disappears; a colour that changes over time leaves a per-bin
    spread. ``tilt`` (bright / dark) spreads the low and high bins, ``band``
    (mid-band boost / cut) the middle ones, so the two sit far apart
    whatever the platform's rounding.
    """
    rng = np.random.default_rng(seed)
    seg = int(sr * 0.05)
    freqs = np.fft.rfftfreq(seg, 1.0 / sr) / (sr / 2)
    out = []
    for k in range(int(sr * seconds) // seg):
        spectrum = np.fft.rfft(rng.standard_normal(seg))
        sign = 1.0 if k % 2 == 0 else -1.0
        if shape == "tilt":
            gain = np.exp(sign * 3.0 * (freqs - 0.5))
        else:
            gain = np.exp(sign * 3.0 * np.exp(-(((freqs - 0.4) / 0.1) ** 2)))
        out.append(np.fft.irfft(spectrum * gain, n=seg))
    audio = np.concatenate(out)
    return audio / np.abs(audio).max() * 0.3


# --- the report from embeddings (hand computed) --------------------------


def test_report_matches_a_hand_computed_case():
    speaker = np.array([[1.0, 0.0], [0.6, 0.8]])  # ceiling = 0.6
    floor = np.array([[0.0, 1.0]])  # floor = (0.0 + 0.8) / 2 = 0.4
    synth = np.array([[0.8, 0.6]])  # cross = (0.8 + 0.96) / 2 = 0.88
    r = secs.compute_secs_report(synth, speaker, floor)
    assert r["ceiling"] == pytest.approx(0.6)
    assert r["floor"] == pytest.approx(0.4)
    assert r["cross_utt_secs"] == pytest.approx(0.88)
    assert r["normalized_transfer"] == pytest.approx((0.88 - 0.4) / (0.6 - 0.4))
    assert r["above_ceiling_flag"] is True
    assert (r["n_synth"], r["n_speaker"], r["n_floor"]) == (1, 2, 1)


def test_a_clip_below_the_ceiling_is_not_flagged():
    speaker = np.array([[1.0, 0.0], [0.8, 0.6]])  # ceiling 0.8
    floor = np.array([[0.0, 1.0]])  # floor (0 + 0.6) / 2 = 0.3
    synth = np.array([[0.0, 1.0]])  # cross (0 + 0.6) / 2 = 0.3
    r = secs.compute_secs_report(synth, speaker, floor)
    assert r["normalized_transfer"] == pytest.approx(0.0)
    assert r["above_ceiling_flag"] is False


def test_embeddings_are_l2_normalized_first():
    speaker = np.array([[1.0, 0.0], [0.6, 0.8]])
    floor = np.array([[0.0, 1.0]])
    synth = np.array([[0.8, 0.6]])
    a = secs.compute_secs_report(synth, speaker, floor)
    b = secs.compute_secs_report(synth * 3.0, speaker * 5.0, floor * 0.1)
    assert b["normalized_transfer"] == pytest.approx(a["normalized_transfer"])


def test_ceiling_is_the_upper_triangle_without_the_diagonal():
    angles = np.radians([0.0, 30.0, 90.0])
    speaker = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    pairs = [np.cos(np.radians(d)) for d in (30.0, 90.0, 60.0)]
    r = secs.compute_secs_report(speaker[:1], speaker, np.array([[-1.0, 0.0]]))
    assert r["ceiling"] == pytest.approx(np.mean(pairs))


def test_ceiling_not_above_floor_gives_no_normalized_value():
    speaker = np.array([[1.0, 0.0], [0.0, 1.0]])  # ceiling 0
    floor = np.array([[0.70710678, 0.70710678]])  # floor 0.707
    r = secs.compute_secs_report(np.array([[1.0, 0.0]]), speaker, floor)
    assert r["normalized_transfer"] is None
    assert r["above_ceiling_flag"] is True


@pytest.mark.parametrize(
    ("n_synth", "n_speaker", "n_floor", "match"),
    [(0, 2, 1, "synthesized"), (1, 1, 1, "2 real"), (1, 2, 0, "floor")],
)
def test_too_few_embeddings_are_an_error(n_synth, n_speaker, n_floor, match):
    def rows(n):
        return np.ones((n, 2)) if n else np.zeros((0, 2))

    with pytest.raises(ValueError, match=match):
        secs.compute_secs_report(rows(n_synth), rows(n_speaker), rows(n_floor))


# --- the cross set ---------------------------------------------------------


def test_references_are_removed_by_path_and_by_content(tmp_path):
    files = [_write(tmp_path / "spk" / f"u{i}.wav", _noise(i)) for i in range(4)]
    copy = tmp_path / "elsewhere" / "ref_copy.wav"
    copy.parent.mkdir()
    shutil.copyfile(files[1], copy)
    cross, excluded = secs.split_cross_set(files, [files[0], copy])
    assert cross == [files[2], files[3]]
    assert excluded == [files[0], files[1]]


def test_fewer_than_two_utterances_after_exclusion_is_an_error(tmp_path):
    files = [_write(tmp_path / f"u{i}.wav", _noise(i)) for i in range(3)]
    with pytest.raises(ValueError, match="at least 2"):
        secs.split_cross_set(files, files[:2])


def test_a_synthesized_file_identical_to_a_real_one_is_an_error(tmp_path):
    real = _write(tmp_path / "spk" / "u0.wav", _noise(0))
    synth = tmp_path / "synth" / "s0.wav"
    synth.parent.mkdir()
    shutil.copyfile(real, synth)
    with pytest.raises(ValueError, match="byte-identical"):
        secs.check_synth_not_real([synth], [real])


# --- the speaker-encoder front end ------------------------------------------


def test_the_kaiser_best_front_end_matches_preprocess_audio(tmp_path):
    from piper_train.extract_speaker_embedding import preprocess_audio

    path = _write(tmp_path / "a.wav", _noise(7, seconds=1.0))
    ours = secs.speaker_fbank(path, resampler="torchaudio-kaiser-best")
    np.testing.assert_allclose(ours, preprocess_audio(path), atol=1e-5)


def test_the_soxr_front_end_matches_the_research_definition(tmp_path):
    import soxr
    import torch
    import torchaudio

    audio = _noise(8, seconds=1.0).astype(np.float32)
    path = _write(tmp_path / "a.wav", audio)
    data, sr = sf.read(str(path), dtype="float32")
    wave = soxr.resample(data, sr, 16000, quality="HQ")
    fb = torchaudio.compliance.kaldi.fbank(
        torch.from_numpy(np.ascontiguousarray(wave)).unsqueeze(0),
        num_mel_bins=80,
        frame_length=25.0,
        frame_shift=10.0,
        sample_frequency=16000,
    )
    expected = (fb - fb.mean(dim=0, keepdim=True)).numpy()
    np.testing.assert_allclose(
        secs.speaker_fbank(path, resampler="soxr-hq"), expected, atol=1e-6
    )


def test_an_unknown_resampler_is_an_error(tmp_path):
    path = _write(tmp_path / "a.wav", _noise(7))
    with pytest.raises(ValueError, match="resampler"):
        secs.speaker_fbank(path, resampler="nearest")


# --- a group with injected encoders -------------------------------------------


def _fake_encoder(vectors: dict[str, list[float]]):
    def embed(path):
        return np.asarray(vectors[pathlib.Path(path).name], dtype=np.float64)

    return embed


def test_evaluate_group_drops_references_before_every_term(tmp_path):
    vec = {
        "ref.wav": [0.0, 1.0],  # would raise the ceiling if kept
        "c0.wav": [1.0, 0.0],
        "c1.wav": [0.6, 0.8],
        "f0.wav": [0.0, 1.0],
        "s0.wav": [0.8, 0.6],
    }
    speaker = [
        _write(tmp_path / "spk" / n, _noise(i))
        for i, n in enumerate(["ref.wav", "c0.wav", "c1.wav"])
    ]
    floor = [_write(tmp_path / "floor" / "f0.wav", _noise(9))]
    synth = [_write(tmp_path / "synth" / "s0.wav", _noise(10))]
    out = secs.evaluate_group(
        synth, speaker, [speaker[0]], floor, {"fake": _fake_encoder(vec)}
    )
    block = out["encoders"]["fake"]
    assert block["ceiling"] == pytest.approx(0.6)
    assert block["normalized_transfer"] == pytest.approx(2.4)
    assert out["above_ceiling_flag"] is True
    assert [e["file"] for e in out["files"]["excluded_references"]] == ["ref.wav"]


# --- CLI with a real (tiny) ONNX encoder -----------------------------------


def _tiny_encoder(path: pathlib.Path, seed: int) -> pathlib.Path:
    """[1, T, 80] fbank -> L2 over time -> fixed projection to 8 dims.

    Not the mean over time: the front end has already subtracted each bin's
    mean, so that would be zero up to rounding and the embedding's direction
    would depend on the platform (it did: ceiling <= floor on Linux CI).
    """
    weight = np.random.default_rng(seed).standard_normal((80, 8))
    # Zero-mean over the bins, so a level common to every bin drops out and
    # only the profile's shape sets the direction.
    weight = (weight - weight.mean(axis=0, keepdims=True)).astype(np.float32)
    graph = helper.make_graph(
        [
            helper.make_node("ReduceL2", ["fbank"], ["pooled"], axes=[1], keepdims=0),
            helper.make_node("MatMul", ["pooled", "w"], ["embedding"]),
        ],
        "tiny",
        [helper.make_tensor_value_info("fbank", TensorProto.FLOAT, [1, None, 80])],
        [helper.make_tensor_value_info("embedding", TensorProto.FLOAT, [1, 8])],
        [numpy_helper.from_array(weight, "w")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def _make_set(root: pathlib.Path):
    set_dir = root / "set"
    synth = root / "synth"
    groups = {}
    for gi, group in enumerate(("ja_a", "ja_b")):
        base = set_dir / "groups" / group
        # The speaker (and the synthesis) flip their tilt, the floor speakers
        # a mid band, so ceiling > floor by a wide margin.
        for i in range(4):
            _write(base / "speaker" / f"u{i}.wav", _alternating(100 * gi + i))
        for i in range(2):
            _write(
                base / "floor" / f"f{i}.wav", _alternating(100 * gi + 50 + i, "band")
            )
        for i in range(3):
            _write(synth / group / f"s{i}.wav", _alternating(100 * gi + 80 + i))
        groups[group] = {"references": ["u0.wav", "u1.wav"]}
    (set_dir / "set.json").write_text(json.dumps({"groups": groups}))
    return set_dir, synth


def test_cli_set_mode_records_the_front_end_and_both_encoders(tmp_path):
    set_dir, synth = _make_set(tmp_path)
    enc1 = _tiny_encoder(tmp_path / "campplus.onnx", 1)
    enc2 = _tiny_encoder(tmp_path / "ecapa.onnx", 2)
    out = tmp_path / "report.json"
    code = secs.main(
        [
            "--set-dir", str(set_dir),
            "--synth-root", str(synth),
            "--encoder", str(enc1),
            "--encoder2", str(enc2),
            "--json-out", str(out),
        ]
    )  # fmt: skip
    assert code == 0
    report = json.loads(out.read_text())
    assert report["schema"] == secs.SCHEMA
    assert report["frontend"]["resampler"] == "soxr-hq"
    assert report["frontend"]["sample_rate"] == 16000
    assert set(report["encoders"]) == {"campplus", "ecapa"}
    assert report["encoders"]["campplus"]["sha256"]
    group = report["groups"]["ja_a"]
    assert group["encoders"]["campplus"]["n_speaker"] == 2  # u2, u3
    assert sorted(e["file"] for e in group["files"]["excluded_references"]) == [
        "u0.wav",
        "u1.wav",
    ]
    for name in ("campplus", "ecapa"):
        for g in report["groups"].values():
            stats = g["encoders"][name]
            assert stats["ceiling"] - stats["floor"] > 0.5, stats
    mean = report["mean"]["campplus"]["normalized_transfer"]
    values = [
        g["encoders"]["campplus"]["normalized_transfer"]
        for g in report["groups"].values()
    ]
    assert None not in values
    assert mean == pytest.approx(np.mean(values))


def test_cli_single_group_mode_and_resampler_choice(tmp_path):
    set_dir, synth = _make_set(tmp_path)
    base = set_dir / "groups" / "ja_a"
    enc = _tiny_encoder(tmp_path / "campplus.onnx", 1)
    out = tmp_path / "one.json"
    secs.main(
        [
            "--synth-dir", str(synth / "ja_a"),
            "--speaker-utts", str(base / "speaker"),
            "--exclude-ref", str(base / "speaker" / "u0.wav"),
            "--exclude-ref", str(base / "speaker" / "u1.wav"),
            "--floor-refs", str(base / "floor"),
            "--encoder", str(enc),
            "--resampler", "torchaudio-kaiser-best",
            "--json-out", str(out),
        ]
    )  # fmt: skip
    report = json.loads(out.read_text())
    assert report["frontend"]["resampler"] == "torchaudio-kaiser-best"
    assert report["encoders"]["campplus"]["n_speaker"] == 2
    assert "groups" not in report


def test_cli_empty_synth_directory_is_an_error(tmp_path):
    set_dir, _ = _make_set(tmp_path)
    base = set_dir / "groups" / "ja_a"
    (tmp_path / "empty").mkdir()
    enc = _tiny_encoder(tmp_path / "campplus.onnx", 1)
    with pytest.raises(SystemExit, match="no wav"):
        secs.main(
            [
                "--synth-dir", str(tmp_path / "empty"),
                "--speaker-utts", str(base / "speaker"),
                "--floor-refs", str(base / "floor"),
                "--encoder", str(enc),
            ]
        )  # fmt: skip
