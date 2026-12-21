"""
Runtime tests for piper voice synthesis
Tests actual implementation without excessive mocking
"""

import json
import logging
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime
import pytest

from piper_plus.util import audio_float_to_int16
from piper_plus.voice import (
    _get_env_intra_thread_limit,
    _load_session_inline,
    _resolve_g2p_parallelism,
)


class TestAudioUtils:
    """Test audio utility functions"""

    @pytest.mark.unit
    def test_audio_float_to_int16_conversion(self):
        """Test float to int16 audio conversion"""
        # Test normal range
        float_audio = np.array([0.0, 0.5, -0.5, 1.0, -1.0], dtype=np.float32)
        int16_audio = audio_float_to_int16(float_audio)

        assert int16_audio.dtype == np.int16
        assert int16_audio[0] == 0
        assert int16_audio[1] > 0  # 0.5 -> positive
        assert int16_audio[2] < 0  # -0.5 -> negative
        assert int16_audio[3] == 32767  # 1.0 -> max
        assert int16_audio[4] == -32767  # -1.0 -> min (normalized)

    @pytest.mark.unit
    def test_audio_clipping(self):
        """Test clipping of out-of-range values"""
        float_audio = np.array([2.0, -2.0], dtype=np.float32)
        int16_audio = audio_float_to_int16(float_audio)

        assert int16_audio[0] == 32767  # Clipped to max
        assert int16_audio[1] == -32767  # Clipped to min (normalized)


class TestPiperConfig:
    """Test PiperConfig.from_dict() actually parses production config shape."""

    @pytest.mark.unit
    def test_config_from_dict_canonical_shape(self):
        """from_dict() builds a PiperConfig with the expected attribute values.

        Pin the canonical config shape used by `PiperVoice.load()` so that a
        future refactor of `PiperConfig.from_dict()` cannot silently rename
        keys, drop fields, or change defaults without an explicit test
        update.  This replaces the previous tautology that only inspected
        the input dict without ever calling production code.
        """
        from piper_plus.config import PhonemeType, PiperConfig

        config_dict = {
            "audio": {"sample_rate": 22050, "hop_size": 256},
            "num_symbols": 100,
            "num_speakers": 1,
            "phoneme_type": "multilingual",
            "phoneme_id_map": {"_": [0], "a": [10]},
            "inference": {"noise_scale": 0.4, "length_scale": 1.0, "noise_w": 0.5},
        }
        cfg = PiperConfig.from_dict(config_dict)

        assert isinstance(cfg, PiperConfig)
        assert cfg.sample_rate == 22050
        assert cfg.num_symbols == 100
        assert cfg.num_speakers == 1
        assert cfg.hop_size == 256
        assert cfg.noise_scale == pytest.approx(0.4)
        assert cfg.length_scale == pytest.approx(1.0)
        assert cfg.noise_w == pytest.approx(0.5)
        assert cfg.phoneme_type is PhonemeType.MULTILINGUAL
        assert cfg.phoneme_id_map == {"_": [0], "a": [10]}
        assert cfg.num_languages == 1
        assert cfg.language_id_map is None

    @pytest.mark.unit
    def test_config_from_dict_inference_defaults(self):
        """When `inference` is missing, the documented defaults apply.

        Pinned defaults (PR #222 / DR-008 v2 canonical): noise_scale=0.4,
        length_scale=1.0, noise_w=0.5. These come from `from_dict()`
        directly \u2014 not the dict \u2014 so this test fails if anyone changes
        the defaults without bumping the doc.
        """
        from piper_plus.config import PiperConfig

        cfg = PiperConfig.from_dict(
            {
                "audio": {"sample_rate": 22050},
                "num_symbols": 50,
                "num_speakers": 1,
                "phoneme_id_map": {"_": [0]},
                # No "inference" key at all.
            }
        )
        assert cfg.noise_scale == pytest.approx(0.4)
        assert cfg.length_scale == pytest.approx(1.0)
        assert cfg.noise_w == pytest.approx(0.5)
        # hop_size default
        assert cfg.hop_size == 256

    @pytest.mark.unit
    def test_config_from_dict_zero_noise_scale_preserved(self):
        """Regression: noise_scale=0.0 must NOT be overridden by the default.

        Pre-fix, an `inference.get("noise_scale", 0.4)` could swallow
        an explicit zero. Verify the explicit value reaches the config.
        """
        from piper_plus.config import PiperConfig

        cfg = PiperConfig.from_dict(
            {
                "audio": {"sample_rate": 22050},
                "num_symbols": 50,
                "num_speakers": 1,
                "phoneme_id_map": {"_": [0]},
                "inference": {"noise_scale": 0.0, "length_scale": 1.0, "noise_w": 0.0},
            }
        )
        assert cfg.noise_scale == 0.0
        assert cfg.noise_w == 0.0

    @pytest.mark.unit
    def test_japanese_phoneme_id_map_with_pua(self):
        """Japanese OpenJTalk config: PUA-mapped multi-char phonemes survive parsing.

        The `\ue00e` \u2194 "ch" / `\ue00f` \u2194 "ts" mapping is the production
        contract enforced by token_mapper.FIXED_PUA_MAPPING.  Use the real
        `PiperConfig.from_dict()` path so a future regression in PUA-key
        preservation is caught.
        """
        from piper_plus.config import PhonemeType, PiperConfig

        cfg = PiperConfig.from_dict(
            {
                "audio": {"sample_rate": 22050},
                "num_symbols": 100,
                "num_speakers": 1,
                "phoneme_type": "openjtalk",
                "phoneme_id_map": {
                    "_": [0],
                    "\ue00e": [30],  # ch
                    "\ue00f": [31],  # ts
                },
                "inference": {
                    "noise_scale": 0.4,
                    "length_scale": 1.0,
                    "noise_w": 0.5,
                },
            }
        )
        assert cfg.phoneme_type is PhonemeType.OPENJTALK
        assert "\ue00e" in cfg.phoneme_id_map
        assert "\ue00f" in cfg.phoneme_id_map
        # PUA codepoints are preserved as keys (not silently mangled).
        pua_keys = [k for k in cfg.phoneme_id_map if 0xE000 <= ord(k[0]) <= 0xF8FF]
        assert len(pua_keys) == 2
        assert cfg.phoneme_id_map["\ue00e"] == [30]
        assert cfg.phoneme_id_map["\ue00f"] == [31]

    @pytest.mark.unit
    def test_config_from_dict_with_language_id_map(self):
        """language_id_map round-trips through from_dict()."""
        from piper_plus.config import PiperConfig

        cfg = PiperConfig.from_dict(
            {
                "audio": {"sample_rate": 22050},
                "num_symbols": 50,
                "num_speakers": 1,
                "phoneme_id_map": {"_": [0]},
                "num_languages": 6,
                "language_id_map": {
                    "ja": 0,
                    "en": 1,
                    "zh": 2,
                    "es": 3,
                    "fr": 4,
                    "pt": 5,
                },
            }
        )
        assert cfg.num_languages == 6
        assert cfg.language_id_map == {
            "ja": 0,
            "en": 1,
            "zh": 2,
            "es": 3,
            "fr": 4,
            "pt": 5,
        }


class TestFileHash:
    """Test file hashing utilities"""

    @pytest.mark.unit
    def test_file_hash_calculation(self, temp_dir):
        """Test file hash calculation"""
        try:
            from piper_plus.file_hash import get_file_hash
        except ImportError:
            pytest.skip("File hash module not available")

        # Create test file
        test_file = temp_dir / "test.txt"
        test_file.write_text("Hello world")

        # Calculate hash
        hash1 = get_file_hash(str(test_file))
        assert isinstance(hash1, str)
        assert len(hash1) > 0

        # Same content should give same hash
        hash2 = get_file_hash(str(test_file))
        assert hash1 == hash2

        # Different content should give different hash
        test_file.write_text("Different content")
        hash3 = get_file_hash(str(test_file))
        assert hash3 != hash1


# ---------------------------------------------------------------------------
# ORT optimized-model cache concurrency (issue #686)
#
# The runtime loader used to set `optimized_model_filepath` to the shared
# `.opt.onnx`, so two sessions created concurrently for the same model asked
# ORT to write the same file at once. On Windows the second open is denied and
# the constructor throws. The sentinel cannot help: it is written *after* the
# file, so it cannot protect the file while it is being produced.
#
# Contract: docs/spec/ort-session-contract.toml [cache.concurrency].
# ---------------------------------------------------------------------------


def _fake_session_writing_its_target(written: list[str]):
    """An InferenceSession stand-in that writes whatever ORT was pointed at."""
    session = MagicMock()
    session.get_providers.return_value = ["CPUExecutionProvider"]

    def side_effect(path, sess_options=None, providers=None):
        target = getattr(sess_options, "optimized_model_filepath", "")
        if target:
            written.append(target)
            Path(target).write_bytes(b"optimized")
        return session

    return session, side_effect


def test_runtime_cache_points_ort_at_a_temp_then_publishes(tmp_path, monkeypatch):
    monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    cache = tmp_path / "model.cpu.opt.onnx"
    written: list[str] = []
    _, side_effect = _fake_session_writing_its_target(written)

    with patch(
        "piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect
    ):
        _load_session_inline(str(model), use_cuda=False)

    assert len(written) == 1
    target = written[0]
    assert target != str(cache), (
        "ORT was pointed at the shared cache path; a concurrent writer would "
        "collide on it (issue #686)"
    )
    assert target.endswith(".tmp")
    assert cache.read_bytes() == b"optimized"
    assert not Path(target).exists()
    assert (tmp_path / "model.cpu.opt.onnx.ok").exists()


def test_runtime_cache_temp_paths_differ_between_writers(tmp_path, monkeypatch):
    """Anti-vacuity: a constant temp name would still collide."""
    monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    written: list[str] = []
    _, side_effect = _fake_session_writing_its_target(written)

    with patch(
        "piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect
    ):
        _load_session_inline(str(model), use_cuda=False)
        (tmp_path / "model.cpu.opt.onnx").unlink()
        (tmp_path / "model.cpu.opt.onnx.ok").unlink()
        _load_session_inline(str(model), use_cuda=False)

    assert len(written) == 2
    assert written[0] != written[1]


def test_runtime_cache_lost_rename_race_does_not_fail_the_load(tmp_path, monkeypatch):
    """A lost race leaves no sentinel, no temp, and a working session.

    Writing the sentinel when the rename did not happen would advertise a file
    that is not there, and the next run would try to load it and fail.
    """
    monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    written: list[str] = []
    _, side_effect = _fake_session_writing_its_target(written)

    with (
        patch("piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect),
        patch("piper_plus.voice.os.replace", side_effect=OSError("denied")),
    ):
        session = _load_session_inline(str(model), use_cuda=False)

    assert session is not None
    assert not (tmp_path / "model.cpu.opt.onnx.ok").exists()
    assert not Path(written[0]).exists()


# The loader used to delete a `.opt.onnx` that had no `.ok` as "half written",
# but a peer may be between its rename and its sentinel write; the delete then
# left a lone `.ok`. The shared paths are no longer deleted: the next rename
# replaces an old `.opt.onnx`, and a writer stands down only when BOTH files
# are there. Contract: docs/spec/ort-session-contract.toml [cache.concurrency].


def test_runtime_cache_sentinel_only_state_publishes_both(tmp_path, monkeypatch):
    monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    cache = tmp_path / "model.cpu.opt.onnx"
    sentinel = tmp_path / "model.cpu.opt.onnx.ok"
    sentinel.write_text("ok")
    written: list[str] = []
    _, side_effect = _fake_session_writing_its_target(written)

    with patch(
        "piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect
    ):
        _load_session_inline(str(model), use_cuda=False)

    assert cache.read_bytes() == b"optimized"
    assert sentinel.exists()
    assert len(written) == 1
    assert not Path(written[0]).exists()


def test_runtime_cache_without_sentinel_is_not_deleted_and_is_replaced(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    cache = tmp_path / "model.cpu.opt.onnx"
    sentinel = tmp_path / "model.cpu.opt.onnx.ok"
    cache.write_bytes(b"old")
    seen: dict = {}
    session = MagicMock()

    def side_effect(path, sess_options=None, providers=None):
        # ORT is optimizing now; the peer's file must still be there.
        seen["cache_existed_while_optimizing"] = cache.exists()
        target = getattr(sess_options, "optimized_model_filepath", "")
        if target:
            Path(target).write_bytes(b"new")
        return session

    with patch(
        "piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect
    ):
        _load_session_inline(str(model), use_cuda=False)

    assert seen["cache_existed_while_optimizing"] is True
    assert cache.read_bytes() == b"new"
    assert sentinel.exists()


def test_runtime_cache_publish_skips_when_a_peer_already_published(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    cache = tmp_path / "model.cpu.opt.onnx"
    sentinel = tmp_path / "model.cpu.opt.onnx.ok"
    written: list[str] = []
    session = MagicMock()

    def side_effect(path, sess_options=None, providers=None):
        target = getattr(sess_options, "optimized_model_filepath", "")
        if target:
            written.append(target)
            Path(target).write_bytes(b"mine")
        # Another writer publishes while this one is optimizing.
        cache.write_bytes(b"peer")
        sentinel.write_text("ok")
        return session

    with patch(
        "piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect
    ):
        result = _load_session_inline(str(model), use_cuda=False)

    assert result is session
    assert cache.read_bytes() == b"peer"
    assert sentinel.exists()
    assert len(written) == 1
    assert not Path(written[0]).exists()


def test_runtime_cache_already_published_is_not_a_warning(
    tmp_path, monkeypatch, caplog
):
    """Standing down for a peer's complete cache is normal, not a failure."""
    monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    cache = tmp_path / "model.cpu.opt.onnx"
    sentinel = tmp_path / "model.cpu.opt.onnx.ok"

    def side_effect(path, sess_options=None, providers=None):
        target = getattr(sess_options, "optimized_model_filepath", "")
        if target:
            Path(target).write_bytes(b"mine")
        cache.write_bytes(b"peer")
        sentinel.write_text("ok")
        return MagicMock()

    caplog.set_level(logging.DEBUG, logger="piper_plus.voice")
    with patch(
        "piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect
    ):
        _load_session_inline(str(model), use_cuda=False)

    assert cache.read_bytes() == b"peer"
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings == [], [r.getMessage() for r in warnings]
    assert any("already published" in r.getMessage() for r in caplog.records)


def test_runtime_cache_lost_rename_is_still_a_warning(tmp_path, monkeypatch, caplog):
    """Only the 'already published' case is quiet; a real failure still warns."""
    monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    written: list[str] = []
    _, side_effect = _fake_session_writing_its_target(written)

    caplog.set_level(logging.DEBUG, logger="piper_plus.voice")
    with (
        patch("piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect),
        patch("piper_plus.voice.os.replace", side_effect=OSError("denied")),
    ):
        _load_session_inline(str(model), use_cuda=False)

    assert any(
        r.levelno == logging.WARNING and "Could not publish" in r.getMessage()
        for r in caplog.records
    )


def test_runtime_cache_load_failure_falls_back_and_replaces_the_cache(
    tmp_path, monkeypatch
):
    """A published cache that ORT cannot load must not fail the load.

    The original model is loaded instead, and the rebuilt cache replaces the
    broken one even though both files exist (contract: on_load_failure).
    """
    monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    cache = tmp_path / "model.cpu.opt.onnx"
    sentinel = tmp_path / "model.cpu.opt.onnx.ok"
    cache.write_bytes(b"broken")
    sentinel.write_text("ok")
    calls: list[tuple[str, object, str]] = []
    session = MagicMock()

    def side_effect(path, sess_options=None, providers=None):
        target = getattr(sess_options, "optimized_model_filepath", "")
        calls.append((str(path), sess_options.graph_optimization_level, target))
        if str(path) == str(cache.resolve()):
            raise RuntimeError("cannot load the cached model")
        if target:
            Path(target).write_bytes(b"rebuilt")
        return session

    with patch(
        "piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect
    ):
        result = _load_session_inline(str(model), use_cuda=False)

    assert result is session
    assert len(calls) == 2
    assert calls[1][0] == str(model)
    # The retry optimizes again rather than inheriting ORT_DISABLE_ALL.
    assert calls[1][1] != onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    assert calls[1][2].endswith(".tmp")
    assert cache.read_bytes() == b"rebuilt"
    assert sentinel.exists()
    assert not Path(calls[1][2]).exists()


@pytest.mark.unit
def test_runtime_session_allows_eight_threads_on_macos_arm64(tmp_path, monkeypatch):
    """The standalone voice loader accepts the Apple Silicon opt-in."""
    monkeypatch.setenv("PIPER_PLUS_INTRA_THREADS", "8")
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    captured = {}

    def side_effect(path, sess_options=None, providers=None):
        captured["options"] = sess_options
        return MagicMock()

    with (
        patch("sys.platform", "darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect),
    ):
        _load_session_inline(str(model), use_cuda=False)

    assert captured["options"].intra_op_num_threads == 8


@pytest.mark.unit
def test_runtime_session_clamps_macos_arm64_threads_to_eight(tmp_path, monkeypatch):
    """The standalone loader clamps an oversized Apple Silicon opt-in."""
    monkeypatch.setenv("PIPER_PLUS_INTRA_THREADS", "12")
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    captured = {}

    def side_effect(path, sess_options=None, providers=None):
        captured["options"] = sess_options
        return MagicMock()

    with (
        patch("sys.platform", "darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect),
    ):
        _load_session_inline(str(model), use_cuda=False)

    assert captured["options"].intra_op_num_threads == 8


@pytest.mark.unit
def test_runtime_session_keeps_four_thread_cap_for_cuda_on_macos_arm64(
    tmp_path, monkeypatch
):
    """CUDA sessions keep the existing four-thread cap."""
    monkeypatch.setenv("PIPER_PLUS_INTRA_THREADS", "8")
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    captured = {}

    def side_effect(path, sess_options=None, providers=None):
        captured["options"] = sess_options
        return MagicMock()

    with (
        patch("sys.platform", "darwin"),
        patch("platform.machine", return_value="arm64"),
        patch("piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect),
    ):
        _load_session_inline(str(model), use_cuda=True)

    assert captured["options"].intra_op_num_threads == 4


@pytest.mark.unit
def test_runtime_session_keeps_four_thread_cap_off_macos(tmp_path, monkeypatch):
    """The Apple Silicon opt-in does not change other platforms."""
    monkeypatch.setenv("PIPER_PLUS_INTRA_THREADS", "8")
    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    captured = {}

    def side_effect(path, sess_options=None, providers=None):
        captured["options"] = sess_options
        return MagicMock()

    with (
        patch("sys.platform", "linux"),
        patch("platform.machine", return_value="x86_64"),
        patch("piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect),
    ):
        _load_session_inline(str(model), use_cuda=False)

    assert captured["options"].intra_op_num_threads == 4


# ---------------------------------------------------------------------------
# Env-var parsing against the shared fixture (issue #1081).
#
# tests/fixtures/ort_session/env_parse_cases.json is read by the Python, Rust,
# C#, C++ and Go tests, so every runtime reads PIPER_PLUS_INTRA_THREADS and
# PIPER_PLUS_G2P_PARALLELISM the same way ([env_vars.parsing] of
# docs/spec/ort-session-contract.toml).
# ---------------------------------------------------------------------------

_ENV_PARSE_FIXTURE = json.loads(
    (
        Path(__file__).resolve().parents[3]
        / "tests/fixtures/ort_session/env_parse_cases.json"
    ).read_text(encoding="utf-8")
)
_ENV_INTRA = _ENV_PARSE_FIXTURE["intra_threads"]
_ENV_G2P = _ENV_PARSE_FIXTURE["g2p_parallelism"]


def _set_or_unset_env(monkeypatch, name: str, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)


@pytest.mark.unit
@pytest.mark.parametrize("case", _ENV_INTRA["cases"], ids=lambda c: c["name"])
def test_intra_threads_env_parse_contract(case, tmp_path, monkeypatch):
    """The standalone loader reads PIPER_PLUS_INTRA_THREADS per the fixture."""
    _set_or_unset_env(monkeypatch, _ENV_INTRA["env_var"], case["value"])
    monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", "1")
    # min(cores // 2, 4) with 2 * auto_detected cores is auto_detected.
    cores = set(range(2 * _ENV_INTRA["auto_detected"]))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: cores, raising=False)

    model = tmp_path / "model.onnx"
    model.write_bytes(b"dummy")
    captured = {}

    def side_effect(path, sess_options=None, providers=None):
        captured["options"] = sess_options
        return MagicMock()

    with patch(
        "piper_plus.voice.onnxruntime.InferenceSession", side_effect=side_effect
    ):
        _load_session_inline(str(model), use_cuda=False)

    expected = case["expected"]
    if expected == "auto":
        expected = _ENV_INTRA["auto_detected"]
    elif expected == "max":
        expected = _get_env_intra_thread_limit()
    assert captured["options"].intra_op_num_threads == expected


@pytest.mark.unit
@pytest.mark.parametrize("case", _ENV_G2P["cases"], ids=lambda c: c["name"])
def test_g2p_parallelism_env_parse_contract(case, monkeypatch):
    """_resolve_g2p_parallelism reads PIPER_PLUS_G2P_PARALLELISM per the fixture."""
    n_sentences = case.get("n_sentences", _ENV_G2P["n_sentences"])

    monkeypatch.delenv(_ENV_G2P["env_var"], raising=False)
    auto = _resolve_g2p_parallelism(n_sentences)

    _set_or_unset_env(monkeypatch, _ENV_G2P["env_var"], case["value"])
    got = _resolve_g2p_parallelism(n_sentences)

    expected = auto if case["expected"] == "auto" else case["expected"]
    assert got == expected
