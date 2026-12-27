"""Tests for piper_plus.api.engine -- standalone ONNX inference engine.

Verifies session creation, audio conversion, config loading, warmup,
and the synthesize() entry point using mock ORT sessions.
Follows t-wada TDD principles: behaviour-driven naming, Arrange-Act-Assert,
triangulation across boundary values.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import onnxruntime
import pytest
from piper_plus.api.engine import (
    WARMUP_PHONEME_LENGTH,
    _get_logical_core_count,
    _get_providers,
    audio_float_to_int16,
    create_ort_session,
    get_language_id_map,
    get_sample_rate,
    get_speaker_id_map,
    load_config,
    synthesize,
    synthesize_float,
    warmup_session,
)


# ===================================================================
# Helper: mock ORT session
# ===================================================================


def _make_mock_session(
    *,
    has_sid: bool = False,
    has_lid: bool = False,
    has_prosody: bool = False,
    has_speaker_embedding: bool = False,
    speaker_embedding_dim: int = 256,
) -> MagicMock:
    """Create a mock InferenceSession with configurable inputs."""
    session = MagicMock(spec=onnxruntime.InferenceSession)
    inputs = []
    for name in ("input", "input_lengths", "scales"):
        inp = MagicMock()
        inp.name = name
        inputs.append(inp)
    if has_sid:
        inp = MagicMock()
        inp.name = "sid"
        inputs.append(inp)
    if has_lid:
        inp = MagicMock()
        inp.name = "lid"
        inputs.append(inp)
    if has_prosody:
        inp = MagicMock()
        inp.name = "prosody_features"
        inputs.append(inp)
    if has_speaker_embedding:
        inp = MagicMock()
        inp.name = "speaker_embedding"
        inp.shape = [1, speaker_embedding_dim]
        inputs.append(inp)
        mask = MagicMock()
        mask.name = "speaker_embedding_mask"
        mask.shape = [1, 1]
        inputs.append(mask)
    session.get_inputs.return_value = inputs

    out = MagicMock()
    out.name = "output"
    session.get_outputs.return_value = [out]

    # Default: return a 3-D float array (batch=1, channels=1, time=100)
    session.run.return_value = [np.random.randn(1, 1, 100).astype(np.float32)]
    return session


# ===================================================================
# audio_float_to_int16
# ===================================================================


@pytest.mark.unit
class TestAudioFloatToInt16:
    """audio_float_to_int16 is PiperVoice's conversion: peak-normalized int16 (#1078)."""

    def test_converts_zero_array(self):
        audio = np.zeros(10, dtype=np.float32)
        result = audio_float_to_int16(audio)
        assert result.dtype == np.int16
        np.testing.assert_array_equal(result, np.zeros(10, dtype=np.int16))

    def test_normalizes_the_peak_to_full_scale(self):
        audio = np.array([0.5, -0.25], dtype=np.float32)
        result = audio_float_to_int16(audio)
        np.testing.assert_array_equal(result, np.array([32767, -16383], dtype=np.int16))

    def test_scales_down_values_above_one(self):
        audio = np.array([2.0, -1.0], dtype=np.float32)
        result = audio_float_to_int16(audio)
        np.testing.assert_array_equal(result, np.array([32767, -16383], dtype=np.int16))

    def test_quiet_audio_is_raised_at_most_to_the_0_01_floor(self):
        audio = np.array([0.005], dtype=np.float32)
        result = audio_float_to_int16(audio)
        assert result[0] == 16383

    def test_volume_scales_after_normalizing(self):
        audio = np.array([0.5], dtype=np.float32)
        result = audio_float_to_int16(audio, volume=0.5)
        assert result[0] == 16383

    def test_matches_piper_voice_conversion(self):
        from piper_plus.util import audio_float_to_int16 as voice_conversion

        audio = np.random.default_rng(0).normal(0, 0.3, 1000).astype(np.float32)
        np.testing.assert_array_equal(
            audio_float_to_int16(audio), voice_conversion(audio)
        )

    def test_empty_array(self):
        audio = np.array([], dtype=np.float32)
        result = audio_float_to_int16(audio)
        assert result.dtype == np.int16
        assert len(result) == 0


# ===================================================================
# load_config / get_sample_rate / get_*_id_map
# ===================================================================


@pytest.mark.unit
class TestLoadConfig:
    """load_config reads JSON and returns a dict."""

    def test_loads_valid_json(self, tmp_path):
        config = {"audio": {"sample_rate": 22050}, "phoneme_id_map": {}}
        path = tmp_path / "config.json"
        path.write_text(json.dumps(config), encoding="utf-8")

        loaded = load_config(path)

        assert loaded == config

    def test_raises_on_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_config(tmp_path / "nonexistent.json")

    def test_raises_on_invalid_json(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{ not valid json }", encoding="utf-8")

        with pytest.raises(json.JSONDecodeError):
            load_config(path)

    def test_accepts_path_object(self, tmp_path):
        path = tmp_path / "config.json"
        path.write_text('{"key": "value"}', encoding="utf-8")

        result = load_config(Path(path))
        assert result == {"key": "value"}


@pytest.mark.unit
class TestConfigHelpers:
    """get_sample_rate / get_language_id_map / get_speaker_id_map."""

    def test_get_sample_rate_from_config(self):
        config = {"audio": {"sample_rate": 44100}}
        assert get_sample_rate(config) == 44100

    def test_get_sample_rate_default_when_missing(self):
        assert get_sample_rate({}) == 22050

    def test_get_sample_rate_default_when_audio_key_missing_sample_rate(self):
        assert get_sample_rate({"audio": {}}) == 22050

    def test_get_language_id_map_returns_map(self):
        config = {"language_id_map": {"ja": 0, "en": 1}}
        assert get_language_id_map(config) == {"ja": 0, "en": 1}

    def test_get_language_id_map_empty_when_missing(self):
        assert get_language_id_map({}) == {}

    def test_get_speaker_id_map_returns_map(self):
        config = {"speaker_id_map": {"alice": 0, "bob": 1}}
        assert get_speaker_id_map(config) == {"alice": 0, "bob": 1}

    def test_get_speaker_id_map_empty_when_missing(self):
        assert get_speaker_id_map({}) == {}


# ===================================================================
# _get_logical_core_count
# ===================================================================


@pytest.mark.unit
class TestGetLogicalCoreCount:
    """_get_logical_core_count respects cgroup/affinity limits."""

    @patch("os.sched_getaffinity", create=True, return_value={0, 1})
    def test_uses_sched_getaffinity_when_available(self, _mock):
        assert _get_logical_core_count() == 2

    @patch("os.sched_getaffinity", create=True, side_effect=AttributeError)
    @patch("os.cpu_count", return_value=16)
    def test_falls_back_to_cpu_count(self, _mock_cpu, _mock_affinity):
        assert _get_logical_core_count() == 16

    @patch("os.sched_getaffinity", create=True, side_effect=AttributeError)
    @patch("os.cpu_count", return_value=None)
    def test_returns_2_when_cpu_count_is_none(self, _mock_cpu, _mock_affinity):
        assert _get_logical_core_count() == 2


# ===================================================================
# _get_providers
# ===================================================================


@pytest.mark.unit
class TestGetProviders:
    """_get_providers returns execution providers for the requested device."""

    def test_cpu_returns_cpu_provider_only(self):
        providers = _get_providers("cpu")
        assert providers == ["CPUExecutionProvider"]

    @patch(
        "piper_plus.api.engine.ort.get_available_providers",
        return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    def test_gpu_with_cuda_available(self, _mock):
        providers = _get_providers("gpu")
        assert "CUDAExecutionProvider" in providers
        assert "CPUExecutionProvider" in providers

    @patch(
        "piper_plus.api.engine.ort.get_available_providers",
        return_value=["CPUExecutionProvider"],
    )
    def test_gpu_without_cuda_falls_back_to_cpu(self, _mock):
        providers = _get_providers("gpu")
        assert providers == ["CPUExecutionProvider"]

    def test_cuda_device_with_id(self):
        providers = _get_providers("cuda:1")
        assert ("CUDAExecutionProvider", {"device_id": "1"}) in providers
        assert "CPUExecutionProvider" in providers


# ===================================================================
# create_ort_session
# ===================================================================


@pytest.mark.unit
class TestCreateOrtSession:
    """create_ort_session configures ORT options per the contract spec."""

    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_sets_graph_optimization_to_enable_all(self, mock_cls, tmp_path):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")

        create_ort_session(str(model), device="cpu")

        opts = _session_opts(mock_cls)
        assert (
            opts.graph_optimization_level
            == onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_sets_sequential_execution_mode(self, mock_cls, tmp_path):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")

        create_ort_session(str(model), device="cpu")

        opts = _session_opts(mock_cls)
        assert opts.execution_mode == onnxruntime.ExecutionMode.ORT_SEQUENTIAL

    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_inter_op_threads_is_one(self, mock_cls, tmp_path):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")

        create_ort_session(str(model), device="cpu")

        opts = _session_opts(mock_cls)
        assert opts.inter_op_num_threads == 1

    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_explicit_intra_threads_override(self, mock_cls, tmp_path):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")

        create_ort_session(str(model), device="cpu", intra_threads=3)

        opts = _session_opts(mock_cls)
        assert opts.intra_op_num_threads == 3

    @patch.dict("os.environ", {"PIPER_PLUS_INTRA_THREADS": "2"})
    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_env_piper_intra_threads_overrides_arg(self, mock_cls, tmp_path):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")

        create_ort_session(str(model), device="cpu", intra_threads=4)

        opts = _session_opts(mock_cls)
        assert opts.intra_op_num_threads == 2

    @patch.dict("os.environ", {"PIPER_PLUS_INTRA_THREADS": "invalid"})
    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_env_invalid_piper_intra_threads_falls_through(self, mock_cls, tmp_path):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")

        create_ort_session(str(model), device="cpu")

        opts = _session_opts(mock_cls)
        assert opts.intra_op_num_threads >= 1

    # Issue #1078: the same PIPER_PLUS_INTRA_THREADS cap as
    # piper_train.ort_utils.create_session_options / PiperVoice — Apple
    # Silicon CPU sessions may opt in to 8, everything else stays at 4.
    @pytest.mark.parametrize(
        ("platform_name", "machine", "device", "requested", "expected"),
        [
            ("darwin", "arm64", "cpu", "8", 8),
            ("darwin", "arm64", "cpu", "12", 8),
            ("darwin", "arm64", "cuda", "8", 4),
            ("linux", "x86_64", "cpu", "8", 4),
        ],
    )
    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_env_intra_threads_cap_matches_ort_utils(
        self,
        mock_cls,
        tmp_path,
        monkeypatch,
        platform_name,
        machine,
        device,
        requested,
        expected,
    ):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")
        monkeypatch.setenv("PIPER_PLUS_INTRA_THREADS", requested)
        monkeypatch.setattr("sys.platform", platform_name)
        monkeypatch.setattr("platform.machine", lambda: machine)

        create_ort_session(str(model), device=device)

        opts = _session_opts(mock_cls)
        assert opts.intra_op_num_threads == expected

    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_memory_arena_and_pattern_enabled(self, mock_cls, tmp_path):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")

        create_ort_session(str(model), device="cpu")

        opts = _session_opts(mock_cls)
        assert opts.enable_cpu_mem_arena is True
        assert opts.enable_mem_pattern is True


# ===================================================================
# warmup_session
# ===================================================================


@pytest.mark.unit
class TestWarmupSession:
    """warmup_session runs dummy inferences to eliminate JIT cold start."""

    def test_warmup_runs_default_two_times(self):
        session = _make_mock_session()

        warmup_session(session)

        assert session.run.call_count == 2

    def test_warmup_with_custom_runs(self):
        session = _make_mock_session()

        warmup_session(session, runs=5)

        assert session.run.call_count == 5

    def test_warmup_zero_runs_does_nothing(self):
        session = _make_mock_session()

        warmup_session(session, runs=0)

        session.run.assert_not_called()

    @patch.dict("os.environ", {"PIPER_PLUS_DISABLE_WARMUP": "1"})
    def test_warmup_skipped_when_env_disable(self):
        session = _make_mock_session()

        warmup_session(session)

        session.run.assert_not_called()

    @patch.dict("os.environ", {"PIPER_PLUS_DISABLE_WARMUP": "true"})
    def test_warmup_skipped_with_env_true(self):
        session = _make_mock_session()

        warmup_session(session)

        session.run.assert_not_called()

    def test_warmup_failure_is_non_fatal(self, caplog):
        session = _make_mock_session()
        session.run.side_effect = RuntimeError("ort error")

        with caplog.at_level(logging.WARNING):
            warmup_session(session)

        assert "Warmup failed (non-fatal)" in caplog.text

    def test_warmup_feed_contains_correct_dummy_ids(self):
        session = _make_mock_session()

        warmup_session(session)

        feed = session.run.call_args[0][1]
        ids = feed["input"]
        assert ids.shape == (1, WARMUP_PHONEME_LENGTH)
        assert ids[0, 0] == 1  # BOS
        assert ids[0, -1] == 2  # EOS
        assert ids[0, 1] == 8  # filler

    def test_warmup_includes_sid_when_session_has_sid_input(self):
        session = _make_mock_session(has_sid=True)

        warmup_session(session)

        feed = session.run.call_args[0][1]
        assert "sid" in feed

    def test_warmup_includes_prosody_when_session_has_prosody_input(self):
        session = _make_mock_session(has_prosody=True)

        warmup_session(session)

        feed = session.run.call_args[0][1]
        assert "prosody_features" in feed
        assert feed["prosody_features"].shape == (1, WARMUP_PHONEME_LENGTH, 3)

    def test_warmup_includes_speaker_embedding_when_session_declares_it(self):
        # Regression for PR #401 Wyoming smoke failure:
        # 6lang multilingual checkpoints declare speaker_embedding +
        # speaker_embedding_mask as ONNX-required inputs (forward-compat hook
        # from export_onnx.py). engine.warmup_session previously omitted them,
        # so any model with these inputs failed warmup with:
        #   ValueError: Required inputs (['speaker_embedding',
        #   'speaker_embedding_mask']) are missing from input feed
        session = _make_mock_session(has_speaker_embedding=True)

        warmup_session(session)

        feed = session.run.call_args[0][1]
        assert "speaker_embedding" in feed
        assert feed["speaker_embedding"].shape == (1, 256)
        assert feed["speaker_embedding"].dtype == np.float32
        assert "speaker_embedding_mask" in feed
        assert feed["speaker_embedding_mask"].shape == (1, 1)
        # Mask=0 selects the trained speaker_id / lid path inside
        # models.py:VitsModel.infer (see torch.where branch).
        assert feed["speaker_embedding_mask"][0, 0] == 0

    def test_warmup_speaker_embedding_dim_follows_session_input_shape(self):
        # When the model declares emb_dim != 256 (e.g. a custom voice cloning
        # checkpoint with 192-dim ECAPA), the helper must read it from the
        # input shape, not hard-code 256.
        session = _make_mock_session(
            has_speaker_embedding=True, speaker_embedding_dim=192
        )

        warmup_session(session)

        feed = session.run.call_args[0][1]
        assert feed["speaker_embedding"].shape == (1, 192)


# ===================================================================
# synthesize
# ===================================================================


@pytest.mark.unit
class TestSynthesize:
    """synthesize() builds feed dict and returns int16 audio."""

    def test_returns_int16_array(self):
        session = _make_mock_session()

        result = synthesize(session, [1, 8, 5, 2])

        assert result.dtype == np.int16

    def test_returns_1d_array(self):
        session = _make_mock_session()

        result = synthesize(session, [1, 8, 5, 2])

        assert result.ndim == 1

    def test_returns_empty_for_empty_phoneme_ids(self):
        session = _make_mock_session()

        result = synthesize(session, [])

        assert len(result) == 0
        assert result.dtype == np.int16

    def test_passes_speaker_id_when_session_has_sid(self):
        session = _make_mock_session(has_sid=True)

        synthesize(session, [1, 8, 2], speaker_id=5)

        feed = session.run.call_args[0][1]
        np.testing.assert_array_equal(feed["sid"], np.array([5], dtype=np.int64))

    def test_passes_language_id_when_session_has_lid(self):
        session = _make_mock_session(has_lid=True)

        synthesize(session, [1, 8, 2], language_id=3)

        feed = session.run.call_args[0][1]
        np.testing.assert_array_equal(feed["lid"], np.array([3], dtype=np.int64))

    def test_passes_lid_zero_when_language_id_is_none(self):
        # A graph that declares lid always gets it ([runtime_feed] of
        # docs/spec/onnx-io-signature.toml): the multilingual exports require
        # it, so dropping it made ORT reject the feed.
        session = _make_mock_session(has_lid=True)

        synthesize(session, [1, 8, 2], language_id=None)

        feed = session.run.call_args[0][1]
        np.testing.assert_array_equal(feed["lid"], np.array([0], dtype=np.int64))

    def test_passes_scales_correctly(self):
        session = _make_mock_session()

        # 15 IDs: long enough that Strategy B leaves the scales alone.
        synthesize(
            session,
            [1] + [8] * 13 + [2],
            noise_scale=0.5,
            length_scale=1.2,
            noise_w=0.3,
        )

        feed = session.run.call_args[0][1]
        scales = feed["scales"]
        np.testing.assert_allclose(scales, [0.5, 1.2, 0.3], atol=1e-6)

    def test_prosody_features_padded_when_shorter(self):
        session = _make_mock_session(has_prosody=True)
        phoneme_ids = [1, 8, 5, 2]  # length 4
        prosody = [{"a1": 1, "a2": 2, "a3": 3}]  # length 1

        synthesize(session, phoneme_ids, prosody_features=prosody)

        feed = session.run.call_args[0][1]
        pf = feed["prosody_features"]
        assert pf.shape == (1, 4, 3)

    def test_prosody_features_truncated_when_longer(self):
        session = _make_mock_session(has_prosody=True)
        phoneme_ids = [1, 2]  # length 2
        prosody = [
            {"a1": 1, "a2": 2, "a3": 3},
            {"a1": 4, "a2": 5, "a3": 6},
            {"a1": 7, "a2": 8, "a3": 9},
        ]  # length 3

        synthesize(session, phoneme_ids, prosody_features=prosody)

        feed = session.run.call_args[0][1]
        pf = feed["prosody_features"]
        assert pf.shape == (1, 2, 3)

    def test_prosody_features_none_entries_become_zeros(self):
        session = _make_mock_session(has_prosody=True)

        synthesize(
            session,
            [1, 8, 2],
            prosody_features=[None, {"a1": 1, "a2": 2, "a3": 3}, None],
        )

        feed = session.run.call_args[0][1]
        pf = feed["prosody_features"]
        np.testing.assert_array_equal(pf[0, 0], [0, 0, 0])
        np.testing.assert_array_equal(pf[0, 1], [1, 2, 3])
        np.testing.assert_array_equal(pf[0, 2], [0, 0, 0])

    def test_prosody_features_zero_filled_when_none_list(self):
        session = _make_mock_session(has_prosody=True)

        synthesize(session, [1, 8, 2], prosody_features=None)

        feed = session.run.call_args[0][1]
        pf = feed["prosody_features"]
        assert pf.shape == (1, 3, 3)
        np.testing.assert_array_equal(pf, np.zeros((1, 3, 3), dtype=np.int64))


# ===================================================================
# synthesize_float
# ===================================================================


@pytest.mark.unit
class TestSynthesizeFloat:
    """synthesize_float returns float32 audio in [-1, 1]."""

    def test_returns_float32_array(self):
        session = _make_mock_session()

        result = synthesize_float(session, [1, 8, 2])

        assert result.dtype == np.float32

    def test_returns_empty_for_empty_ids(self):
        session = _make_mock_session()

        result = synthesize_float(session, [])

        assert len(result) == 0
        assert result.dtype == np.float32

    def test_output_clipped_to_valid_range(self):
        session = _make_mock_session()
        # Simulate out-of-range output
        session.run.return_value = [np.array([[[2.0, -2.0, 0.5]]], dtype=np.float32)]

        result = synthesize_float(session, [1, 8, 2])

        assert result.max() <= 1.0
        assert result.min() >= -1.0


# ===================================================================
# Issue #1078: the same ORT settings and short-text steps as PiperVoice
# ===================================================================


def _session_opts(mock_cls: MagicMock):
    """The SessionOptions passed to the mocked InferenceSession."""
    call = mock_cls.call_args
    return call.kwargs.get("sess_options", call.args[1] if len(call.args) > 1 else None)


@pytest.mark.unit
class TestCreateOrtSessionCache:
    """create_ort_session keeps PiperVoice's .opt.onnx cache (ort-session-contract [cache])."""

    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_cache_miss_saves_the_optimized_model_next_to_the_model(
        self, mock_cls, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")

        create_ort_session(str(model), device="cpu")

        target = _session_opts(mock_cls).optimized_model_filepath
        assert target.startswith(str(tmp_path.resolve() / "model.cpu.opt.onnx."))
        assert target.endswith(".tmp")

    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_cache_hit_loads_the_optimized_model_without_reoptimizing(
        self, mock_cls, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")
        cached = tmp_path / "model.cpu.opt.onnx"
        cached.write_bytes(b"optimized")
        (tmp_path / "model.cpu.opt.onnx.ok").write_text("ok")

        create_ort_session(str(model), device="cpu")

        assert mock_cls.call_args.args[0] == str(cached.resolve())
        assert (
            _session_opts(mock_cls).graph_optimization_level
            == onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
        )

    @pytest.mark.parametrize("value", ["1", "true", "yes"])
    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_disable_cache_env_skips_the_cache(
        self, mock_cls, tmp_path, monkeypatch, value
    ):
        monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", value)
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")
        (tmp_path / "model.cpu.opt.onnx").write_bytes(b"optimized")
        (tmp_path / "model.cpu.opt.onnx.ok").write_text("ok")

        create_ort_session(str(model), device="cpu")

        assert mock_cls.call_args.args[0] == str(model)
        assert _session_opts(mock_cls).optimized_model_filepath == ""

    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_cuda_device_uses_its_own_cache_file(self, mock_cls, tmp_path, monkeypatch):
        monkeypatch.delenv("PIPER_PLUS_DISABLE_CACHE", raising=False)
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")

        create_ort_session(str(model), device="cuda:1")

        target = _session_opts(mock_cls).optimized_model_filepath
        assert target.startswith(str(tmp_path.resolve() / "model.cuda1.opt.onnx."))

    @patch("piper_plus.api.engine.ort.InferenceSession")
    def test_memory_reuse_enabled_like_piper_voice(self, mock_cls, tmp_path):
        model = tmp_path / "model.onnx"
        model.write_bytes(b"dummy")

        create_ort_session(str(model), device="cpu")

        assert _session_opts(mock_cls).enable_mem_reuse is True


@pytest.mark.unit
class TestSpeakerEmbeddingDimFromConfig:
    """A graph whose embedding axis is symbolic takes the config's
    ``speaker_embedding_dim``; without one it fails instead of assuming 192
    (#1082, tests/fixtures/config/config_interpretation_cases.json)."""

    @staticmethod
    def _dynamic_dim_session() -> MagicMock:
        session = _make_mock_session(has_speaker_embedding=True)
        for inp in session.get_inputs.return_value:
            if inp.name == "speaker_embedding":
                inp.shape = ["batch", "emb_dim"]
        return session

    @pytest.mark.parametrize("dim", [192, 256])
    def test_warmup_feeds_config_dim(self, dim):
        session = self._dynamic_dim_session()

        warmup_session(session, {"speaker_embedding_dim": dim})

        feed = session.run.call_args[0][1]
        assert feed["speaker_embedding"].shape == (1, dim)

    @pytest.mark.parametrize("dim", [192, 256])
    def test_synthesize_feeds_config_dim(self, dim):
        session = self._dynamic_dim_session()

        synthesize(session, [1, 8, 2], config={"speaker_embedding_dim": dim})

        feed = session.run.call_args[0][1]
        assert feed["speaker_embedding"].shape == (1, dim)

    def test_no_config_dim_is_an_error(self):
        session = self._dynamic_dim_session()

        with pytest.raises(ValueError, match="speaker_embedding: dim-unknown"):
            warmup_session(session, {})
        with pytest.raises(ValueError, match="speaker_embedding: dim-unknown"):
            synthesize(session, [1, 8, 2], config={})
        session.run.assert_not_called()

    def test_config_dim_must_match_static_graph(self):
        session = _make_mock_session(
            has_speaker_embedding=True, speaker_embedding_dim=192
        )

        with pytest.raises(ValueError, match="speaker_embedding: config-dim-mismatch"):
            synthesize(session, [1, 8, 2], config={"speaker_embedding_dim": 256})


_BOS, _EOS, _PAD = 1, 2, 0
_SHORT_TEXT_CONFIG = {
    "audio": {"sample_rate": 22050, "hop_size": 4},
    "phoneme_id_map": {
        "^": [_BOS],
        "$": [_EOS],
        "_": [_PAD],
        "a": [5],
        "b": [6],
        "c": [7],
    },
}


def _durations_session(*, has_prosody: bool = False, frames: int = 1) -> MagicMock:
    """A session with ``output`` + ``durations`` whose audio follows the IDs.

    Each phoneme gets ``frames`` frames, so the audio holds
    ``frames * hop_size`` samples per ID (hop_size 4 in _SHORT_TEXT_CONFIG),
    as a ramp, so a trim shows up as the slice it keeps.
    """
    session = _make_mock_session(has_prosody=has_prosody)
    out = MagicMock()
    out.name = "output"
    dur = MagicMock()
    dur.name = "durations"
    session.get_outputs.return_value = [out, dur]

    def run(_names, feed):
        n_ids = feed["input"].shape[1]
        samples = n_ids * frames * 4
        audio = np.linspace(-0.5, 0.5, samples, dtype=np.float32).reshape(1, 1, -1)
        durations = np.full((1, 1, n_ids), float(frames), dtype=np.float32)
        return [audio, durations]

    session.run.side_effect = run
    return session


def _ramp(n_ids: int, frames: int = 1) -> np.ndarray:
    return np.linspace(-0.5, 0.5, n_ids * frames * 4, dtype=np.float32)


@pytest.mark.unit
class TestSynthesizeShortText:
    """synthesize applies Strategy A/B and the trims of PiperVoice (issue #1078)."""

    def test_strategy_b_lowers_noise_scales_for_short_input(self):
        session = _durations_session()

        synthesize(
            session,
            [_BOS, 5, 6, 7, _EOS],
            config=_SHORT_TEXT_CONFIG,
            noise_scale=0.4,
            length_scale=1.2,
            noise_w=0.5,
        )

        # 5 IDs < 15: ratio 1/3 -> noise_scale x0.5, noise_w x0.4.
        scales = session.run.call_args[0][1]["scales"]
        np.testing.assert_allclose(scales, [0.2, 1.2, 0.2], atol=1e-6)

    def test_strategy_b_applies_without_bos_eos(self):
        session = _durations_session()

        synthesize(session, [5, 6, 7], noise_scale=0.4, noise_w=0.5)

        scales = session.run.call_args[0][1]["scales"]
        np.testing.assert_allclose(scales, [0.2, 1.0, 0.2], atol=1e-6)

    def test_strategy_b_leaves_long_input_alone(self):
        session = _durations_session()
        ids = [_BOS] + [5] * 13 + [_EOS]

        synthesize(
            session, ids, config=_SHORT_TEXT_CONFIG, noise_scale=0.4, noise_w=0.5
        )

        scales = session.run.call_args[0][1]["scales"]
        np.testing.assert_allclose(scales, [0.4, 1.0, 0.5], atol=1e-6)

    def test_strategy_a_pads_after_bos_and_before_eos(self):
        session = _durations_session(has_prosody=True)
        prosody = [
            None,
            {"a1": 1, "a2": 2, "a3": 3},
            {"a1": 4, "a2": 5, "a3": 6},
            {"a1": 7, "a2": 8, "a3": 9},
            None,
        ]

        synthesize(
            session,
            [_BOS, 5, 6, 7, _EOS],
            config=_SHORT_TEXT_CONFIG,
            prosody_features=prosody,
        )

        feed = session.run.call_args[0][1]
        assert feed["input"][0].tolist() == (
            [_BOS] + [_PAD] * 5 + [5, 6, 7] + [_PAD] * 5 + [_EOS]
        )
        pf = feed["prosody_features"][0]
        assert pf.shape == (15, 3)
        np.testing.assert_array_equal(pf[6:9], [[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        np.testing.assert_array_equal(pf[1:6], np.zeros((5, 3)))
        np.testing.assert_array_equal(pf[9:14], np.zeros((5, 3)))

    def test_strategy_a_trims_the_padding_by_durations(self):
        session = _durations_session()

        audio = synthesize(session, [_BOS, 5, 6, 7, _EOS], config=_SHORT_TEXT_CONFIG)

        # BOS + 5 pads (6 IDs) off the front, 5 pads + EOS off the back:
        # the 3 body IDs remain, 4 samples each. As in PiperVoice, the audio
        # is converted (peak-normalized) before the trim.
        expected = audio_float_to_int16(_ramp(15))[24:36]
        np.testing.assert_array_equal(audio, expected)

    def test_strategy_a_trims_float_output_too(self):
        session = _durations_session()

        audio = synthesize_float(
            session, [_BOS, 5, 6, 7, _EOS], config=_SHORT_TEXT_CONFIG
        )

        np.testing.assert_allclose(audio, _ramp(15)[24:36], atol=1e-6)

    def test_long_input_drops_the_eos_region(self):
        session = _durations_session(frames=2)
        ids = [_BOS] + [5] * 18 + [_EOS]

        audio = synthesize(session, ids, config=_SHORT_TEXT_CONFIG)

        # Issue #499: the EOS frames (2 x hop 4) come off the end.
        expected = audio_float_to_int16(_ramp(20, frames=2))[:-8]
        np.testing.assert_array_equal(audio, expected)

    def test_japanese_question_marker_counts_as_eos(self):
        session = _durations_session()
        config = {
            **_SHORT_TEXT_CONFIG,
            "phoneme_id_map": {**_SHORT_TEXT_CONFIG["phoneme_id_map"], "?": [9]},
        }

        synthesize(session, [_BOS, 5, 6, 7, 9], config=config)

        assert session.run.call_args[0][1]["input"].shape == (1, 15)

    def test_ids_without_bos_eos_are_not_padded_or_trimmed(self):
        session = _durations_session()

        audio = synthesize(session, [5, 6, 7, 5, 6], config=_SHORT_TEXT_CONFIG)

        assert session.run.call_args[0][1]["input"][0].tolist() == [5, 6, 7, 5, 6]
        assert len(audio) == 5 * 4

    def test_without_config_ids_are_not_padded(self):
        session = _durations_session()

        audio = synthesize(session, [_BOS, 5, 6, 7, _EOS])

        assert session.run.call_args[0][1]["input"].shape == (1, 5)
        assert len(audio) == 5 * 4
