"""Unit tests for scripts/audio_quality_metrics.py (M2.1).

These exercise the pure-Python diff / rendering / Bencher-JSON path; the
PESQ / STOI / UTMOS / Whisper integration runs only inside the CI workflow.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
import wave
from pathlib import Path
from unittest.mock import patch

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "audio_quality_metrics.py"
MANIFEST = REPO_ROOT / "tests" / "fixtures" / "audio-corpus" / "manifest.json"


def _load():
    spec = importlib.util.spec_from_file_location("audio_quality_metrics", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def aqm():
    return _load()


@pytest.fixture
def baseline():
    return {
        "schema_version": 1,
        "thresholds": {
            "pesq_wb_min_drop": 0.15,
            "stoi_min_drop": 0.02,
            "utmos22_min_drop": 0.10,
            "wer_max_increase": 0.05,
        },
        "samples": [
            {
                "id": "ja-short-001",
                "metrics": {
                    "pesq_wb": 4.20,
                    "stoi": 0.95,
                    "utmos22": 3.80,
                    "wer": 0.00,
                },
            },
            {
                "id": "en-long-001",
                "metrics": {
                    "pesq_wb": 4.05,
                    "stoi": 0.92,
                    "utmos22": 3.70,
                    "wer": 0.02,
                },
            },
        ],
    }


def _rows(aqm, **overrides):
    return [
        aqm.MetricsRow(
            id="ja-short-001",
            language="ja",
            category="short",
            pesq_wb=overrides.get("ja_pesq", 4.20),
            stoi=overrides.get("ja_stoi", 0.95),
            utmos22=overrides.get("ja_utmos", 3.80),
            wer=overrides.get("ja_wer", 0.00),
        ),
        aqm.MetricsRow(
            id="en-long-001",
            language="en",
            category="long",
            pesq_wb=overrides.get("en_pesq", 4.05),
            stoi=overrides.get("en_stoi", 0.92),
            utmos22=overrides.get("en_utmos", 3.70),
            wer=overrides.get("en_wer", 0.02),
        ),
    ]


def test_diff_no_change_no_regressions(aqm, baseline):
    report = aqm.compute_diff(_rows(aqm), baseline)
    assert report.regressions == 0
    assert report.samples_checked == 2
    assert not report.missing_baseline


def test_diff_pesq_drop_above_threshold_is_regression(aqm, baseline):
    rows = _rows(aqm, ja_pesq=4.20 - 0.20)
    report = aqm.compute_diff(rows, baseline)
    assert report.regressions == 1
    flagged = [r for r in report.rows if r.regression]
    assert flagged[0].metric == "pesq_wb"
    assert flagged[0].id == "ja-short-001"


def test_diff_pesq_drop_below_threshold_not_flagged(aqm, baseline):
    rows = _rows(aqm, ja_pesq=4.20 - 0.10)
    report = aqm.compute_diff(rows, baseline)
    assert report.regressions == 0


def test_diff_wer_increase_is_regression(aqm, baseline):
    rows = _rows(aqm, en_wer=0.02 + 0.10)
    report = aqm.compute_diff(rows, baseline)
    assert report.regressions == 1
    flagged = [r for r in report.rows if r.regression]
    assert flagged[0].metric == "wer"


def test_diff_handles_empty_baseline(aqm):
    """Bootstrap path — first PR where baseline.samples is still []."""
    empty = {"schema_version": 1, "thresholds": {}, "samples": []}
    rows = _rows(aqm)
    report = aqm.compute_diff(rows, empty)
    assert report.regressions == 0
    assert report.missing_baseline is True
    for row in report.rows:
        assert row.baseline is None
        assert row.delta is None
        assert row.regression is False


def test_diff_handles_missing_metric(aqm, baseline):
    rows = _rows(aqm)
    rows[0].utmos22 = None
    report = aqm.compute_diff(rows, baseline)
    deltas = [
        r for r in report.rows if r.id == "ja-short-001" and r.metric == "utmos22"
    ]
    assert deltas[0].delta is None
    # The baseline measured it and the current run did not: missing, not a pass.
    assert deltas[0].missing is True
    assert deltas[0].regression is True
    assert report.missing == 1
    assert report.regressions == 1


def test_render_markdown_includes_header(aqm, baseline):
    report = aqm.compute_diff(_rows(aqm), baseline)
    md = aqm.render_markdown(report)
    assert "## Audio MOS Proxy" in md
    assert "Samples checked: **2**" in md


def test_render_markdown_v2_shows_asr_details_and_omits_blank_metrics(aqm):
    row = aqm.MetricsRow(
        id="en-001",
        language="en",
        category="short",
        wer=1.0,
        quality={"duration_sec": 0.5, "sample_rate": 22050},
        asr={
            "status": "recognized",
            "expected_text_raw": "Hello.",
            "transcript_raw": "Wrong.",
            "insertions": 0,
            "deletions": 0,
            "substitutions": 1,
            "edit_distance": 1,
            "wer": 1.0,
            "cer": None,
        },
    )
    report = aqm.compute_diff(
        [row],
        {
            "schema_version": 2,
            "thresholds": {"wer_max_increase": 0.05},
            "samples": [{"id": "en-001", "metrics": {"wer": 0.0}}],
        },
        schema_version=2,
    )
    md = aqm.render_markdown(report, [row])
    assert "Expected: `Hello.`" in md
    assert "Recognized: `Wrong.`" in md
    assert "edit_distance=1" in md
    assert "duration_sec" in md
    assert "pesq_wb" not in md
    assert "duration_sec" in md and "(≥0.0)" not in md


def test_render_markdown_surfaces_no_speech_and_escapes_text(aqm):
    row = aqm.MetricsRow(
        id="en-001",
        language="en",
        category="short",
        asr={
            "status": "no_speech",
            "expected_text_raw": "A `quoted` line\nnext",
            "transcript_raw": "",
            "edit_distance": 3,
            "insertions": 0,
            "deletions": 3,
            "substitutions": 0,
        },
    )
    md = aqm.render_markdown(aqm.DiffReport(), [row])
    assert "status=no_speech" in md
    assert "A \\`quoted\\` line next" in md
    assert ";" not in md


def test_compute_requires_audio_integrity_even_when_asr_missing(aqm, tmp_path):
    manifest = tmp_path / "manifest.json"
    synthesized = tmp_path / "synthesized"
    synthesized.mkdir()
    manifest.write_text(
        json.dumps({"samples": [{"id": "en-001", "language": "en", "text": "Hello."}]})
    )
    output = tmp_path / "metrics.json"
    args = aqm.build_parser().parse_args(
        [
            "compute",
            "--manifest",
            str(manifest),
            "--synthesized",
            str(synthesized),
            "--output",
            str(output),
            "--languages",
            "en",
            "--allow-missing-deps",
        ]
    )
    assert args.func(args) == 1
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["samples"][0]["quality"]["status"] == "missing_audio"


def test_compute_sample_rate_null_metadata_falls_back(aqm, tmp_path):
    manifest = tmp_path / "manifest.json"
    synthesized = tmp_path / "synthesized"
    synthesized.mkdir()
    manifest.write_text(
        json.dumps({"samples": [{"id": "en-001", "language": "en", "text": "Hello."}]})
    )
    with wave.open(str(synthesized / "en-001.wav"), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x01\x00" * 2205)
    (synthesized / "synthesis.json").write_text(
        json.dumps({"samples": [{"id": "en-001", "sample_rate": None}]})
    )
    output = tmp_path / "metrics.json"
    args = aqm.build_parser().parse_args(
        [
            "compute",
            "--manifest",
            str(manifest),
            "--synthesized",
            str(synthesized),
            "--output",
            str(output),
            "--languages",
            "en",
            "--allow-missing-deps",
        ]
    )
    assert args.func(args) == 0
    assert json.loads(output.read_text(encoding="utf-8"))["samples"][0]["quality"][
        "sample_rate_ok"
    ]


def test_to_bencher_json_skips_missing_metrics(aqm):
    rows = [
        aqm.MetricsRow(
            id="x",
            language="ja",
            category="short",
            pesq_wb=4.0,
            stoi=None,
            utmos22=float("nan"),
            wer=0.01,
        )
    ]
    payload = aqm.to_bencher_json(rows)
    assert "x.pesq_wb" in payload
    assert "x.wer" in payload
    assert "x.stoi" not in payload
    assert "x.utmos22" not in payload


def test_manifest_loads(aqm):
    samples = aqm.load_manifest(MANIFEST)
    # 6 languages x (6 required categories + ssml + pua), schema v2 (#1441).
    assert len(samples) == 48
    languages = {s["language"] for s in samples}
    assert languages == {"ja", "en", "zh", "es", "fr", "pt"}


def test_synthesize_stubs_emits_null_metrics(aqm, tmp_path):
    """Stub rows are unmeasured: null, never a 0.0 that reads as a perfect WER."""
    out = tmp_path / "metrics.json"
    bencher = tmp_path / "bencher.json"
    args = aqm.build_parser().parse_args(
        [
            "synthesize-stubs",
            "--manifest",
            str(MANIFEST),
            "--output",
            str(out),
            "--bencher-json",
            str(bencher),
        ]
    )
    rc = args.func(args)
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert len(data["samples"]) == 48
    assert data["stub"] is True
    for sample in data["samples"]:
        assert set(sample["metrics"]) == set(aqm.METRIC_KEYS)
        assert all(value is None for value in sample["metrics"].values())
    # Nothing was measured, so the Bencher payload has no benchmark at all.
    bencher_payload = json.loads(bencher.read_text(encoding="utf-8"))
    assert bencher_payload == {}


def test_diff_cli_writes_markdown(aqm, tmp_path, baseline):
    metrics_path = tmp_path / "metrics.json"
    baseline_path = tmp_path / "baseline.json"
    out_path = tmp_path / "diff.md"
    metrics_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "samples": [r.to_dict() for r in _rows(aqm)],
            }
        )
    )
    baseline_path.write_text(json.dumps(baseline))
    args = aqm.build_parser().parse_args(
        [
            "diff",
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
            "--output",
            str(out_path),
        ]
    )
    rc = args.func(args)
    assert rc == 0
    assert "## Audio MOS Proxy" in out_path.read_text(encoding="utf-8")


def test_diff_cli_v2_reports_asr_and_wav_quality_deltas(aqm, tmp_path):
    provenance = {
        "manifest_sha256": "manifest",
        "languages": ["ja", "en"],
        "whisper_cpp": {
            "model_sha256": "model",
            "revision": "whisper-rev",
            "language_mode": "per-sample explicit language",
        },
    }
    base_row = {
        "id": "en-001",
        "language": "en",
        "category": "short",
        "metrics": {"pesq_wb": None, "stoi": None, "utmos22": None, "wer": 0.0},
        "quality": {
            "duration_sec": 1.0,
            "sample_rate": 22050,
            "rms_db": -20.0,
            "peak_db": -2.0,
            "silence_ratio": 0.1,
            "pcm_saturation_fraction": 0.0,
        },
        "asr": {"cer": None, "transcript_raw": "Hello."},
    }
    candidate = json.loads(json.dumps(base_row))
    candidate["metrics"]["wer"] = 1.0
    candidate["quality"]["duration_sec"] = 0.5
    candidate["asr"] = {"cer": 0.5, "transcript_raw": "Wrong."}
    baseline_path = tmp_path / "baseline.json"
    metrics_path = tmp_path / "metrics.json"
    output_path = tmp_path / "diff.md"
    baseline_path.write_text(
        json.dumps(
            {"schema_version": 2, "provenance": provenance, "samples": [base_row]}
        )
    )
    metrics_path.write_text(
        json.dumps(
            {"schema_version": 2, "provenance": provenance, "samples": [candidate]}
        )
    )
    args = aqm.build_parser().parse_args(
        [
            "diff",
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
            "--output",
            str(output_path),
            "--fail-on-regression",
        ]
    )
    assert args.func(args) == 1
    report = output_path.read_text(encoding="utf-8")
    assert "cer" in report
    assert "wer" in report
    assert "duration_sec" in report
    assert "0.500" in report


def test_diff_cli_rejects_mismatched_asr_provenance(aqm, tmp_path):
    row = {
        "id": "en-001",
        "language": "en",
        "category": "short",
        "metrics": {"wer": 0.0},
        "quality": {"duration_sec": 1.0},
        "asr": {"transcript_raw": "Hello.", "cer": None},
    }
    common = {
        "manifest_sha256": "manifest",
        "languages": ["en"],
        "whisper_cpp": {
            "model_sha256": "model-a",
            "revision": "whisper-rev",
            "language_mode": "per-sample explicit language",
        },
    }
    candidate = {"schema_version": 2, "provenance": common, "samples": [row]}
    baseline_provenance = json.loads(json.dumps(common))
    baseline_provenance["whisper_cpp"]["model_sha256"] = "model-b"
    baseline = {
        "schema_version": 2,
        "provenance": baseline_provenance,
        "samples": [row],
    }
    metrics_path = tmp_path / "metrics.json"
    baseline_path = tmp_path / "baseline.json"
    output_path = tmp_path / "diff.md"
    metrics_path.write_text(json.dumps(candidate))
    baseline_path.write_text(json.dumps(baseline))
    args = aqm.build_parser().parse_args(
        [
            "diff",
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
            "--output",
            str(output_path),
        ]
    )
    with pytest.raises(ValueError, match="ASR provenance mismatch"):
        args.func(args)


def test_is_regression_handles_nan(aqm):
    assert (
        aqm.is_regression("pesq_wb", float("nan"), {"pesq_wb_min_drop": 0.15}) is False
    )


def test_normalize_expected_text_strips_ssml_and_uses_language_tokens(aqm):
    assert (
        aqm.normalize_expected_text(
            '<speak>Hello<break time="500ms"/>world.</speak>', "en"
        )
        == "hello world"
    )
    assert (
        aqm.normalize_expected_text("<speak>こんにちは<break/>世界</speak>", "ja")
        == "こんにちは世界"
    )


def test_edit_counts_report_insert_delete_substitute(aqm):
    counts = aqm._edit_counts(list("abc"), list("adcX"))
    assert counts == {
        "insertions": 1,
        "deletions": 0,
        "substitutions": 1,
        "edit_distance": 2,
    }


def test_wav_stats_distinguish_missing_silent_and_valid(aqm, tmp_path):
    missing = aqm._wav_stats(tmp_path / "missing.wav", 22050)
    assert missing["status"] == "missing_audio"

    silent_path = tmp_path / "silent.wav"
    with wave.open(str(silent_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * 2205)
    silent = aqm._wav_stats(silent_path, 22050)
    assert silent["status"] == "silent"
    assert silent["rms_db"] is None

    valid_path = tmp_path / "valid.wav"
    with wave.open(str(valid_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00\xff\x7f" * 2205)
    valid = aqm._wav_stats(valid_path, 22050)
    assert valid["status"] == "valid"
    assert valid["pcm_saturation_fraction"] > 0

    empty_path = tmp_path / "empty.wav"
    with wave.open(str(empty_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
    assert aqm._wav_stats(empty_path, 22050)["status"] == "empty_audio"


def test_whisper_cpp_json_adapter_is_explicit_and_does_not_receive_expected_text(
    aqm, tmp_path
):
    cli = tmp_path / "whisper-cli"
    model = tmp_path / "ggml-base-q5_1.bin"
    wav_path = tmp_path / "sample.wav"
    cli.write_bytes(b"cli")
    model.write_bytes(b"model")
    wav_path.write_bytes(b"wav")
    completed = types.SimpleNamespace(
        returncode=0,
        stderr="",
        stdout=json.dumps({"transcription": [{"text": " Hello world. "}]}),
    )
    with patch.object(aqm.subprocess, "run", return_value=completed) as run:
        result = aqm.run_whisper_cpp(
            wav_path, language="en", whisper_cli=cli, whisper_model=model
        )
    assert result == {"status": "recognized", "transcript_raw": "Hello world."}
    command = run.call_args.args[0]
    assert "-l" in command and command[command.index("-l") + 1] == "en"
    assert "Hello world." not in command


def test_whisper_cpp_malformed_json_is_asr_failure(aqm, tmp_path):
    cli = tmp_path / "whisper-cli"
    model = tmp_path / "model.bin"
    wav_path = tmp_path / "sample.wav"
    cli.write_bytes(b"cli")
    model.write_bytes(b"model")
    wav_path.write_bytes(b"wav")
    completed = types.SimpleNamespace(returncode=0, stderr="", stdout="not-json")
    with patch.object(aqm.subprocess, "run", return_value=completed):
        result = aqm.run_whisper_cpp(
            wav_path, language="ja", whisper_cli=cli, whisper_model=model
        )
    assert result["status"] == "asr_failed"


def test_asr_failure_does_not_report_edit_metrics(aqm):
    sample = {"id": "ja-001", "language": "ja", "text": "こんにちは"}
    result = aqm._asr_metrics(
        sample,
        {"status": "valid"},
        {"status": "asr_failed", "transcript_raw": ""},
    )
    assert result["cer"] is None
    assert result["wer"] is None
    assert result["edit_distance"] is None


def test_compute_cli_emits_quality_and_missing_asr_status(aqm, tmp_path):
    manifest = tmp_path / "manifest.json"
    synthesized = tmp_path / "synthesized"
    synthesized.mkdir()
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "samples": [
                    {
                        "id": "ja-001",
                        "language": "ja",
                        "category": "short",
                        "text": "こんにちは",
                    },
                    {
                        "id": "en-001",
                        "language": "en",
                        "category": "short",
                        "text": "Hello world.",
                    },
                ],
            }
        )
    )
    with wave.open(str(synthesized / "ja-001.wav"), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * 2205)
    output = tmp_path / "metrics.json"
    args = aqm.build_parser().parse_args(
        [
            "compute",
            "--manifest",
            str(manifest),
            "--synthesized",
            str(synthesized),
            "--output",
            str(output),
            "--languages",
            "ja,en",
            "--allow-missing-deps",
        ]
    )
    assert args.func(args) == 1
    data = json.loads(output.read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in data["samples"]}
    assert rows["ja-001"]["quality"]["status"] == "silent"
    assert rows["ja-001"]["asr"]["status"] == "no_speech"
    assert rows["en-001"]["quality"]["status"] == "missing_audio"
    assert rows["en-001"]["asr"]["status"] == "missing_audio"


def test_compute_cli_requires_allow_missing_deps_for_missing_asr(aqm, tmp_path):
    manifest = tmp_path / "manifest.json"
    synthesized = tmp_path / "synthesized"
    synthesized.mkdir()
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "samples": [
                    {
                        "id": "en-001",
                        "language": "en",
                        "category": "short",
                        "text": "Hello.",
                    }
                ],
            }
        )
    )
    wav_path = synthesized / "en-001.wav"
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x01\x00" * 2205)
    args = aqm.build_parser().parse_args(
        [
            "compute",
            "--manifest",
            str(manifest),
            "--synthesized",
            str(synthesized),
            "--output",
            str(tmp_path / "metrics.json"),
            "--languages",
            "en",
        ]
    )
    assert args.func(args) == 1


def test_synthesize_cli_uses_deterministic_voice_settings(aqm, tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    model = tmp_path / "model.onnx"
    config = tmp_path / "config.json"
    output = tmp_path / "synthesized"
    manifest.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "id": "ja-001",
                        "language": "ja",
                        "category": "short",
                        "text": "こんにちは",
                    }
                ]
            }
        )
    )
    model.write_bytes(b"model")
    config.write_bytes(b"config")
    calls = []

    class FakeVoice:
        config = types.SimpleNamespace(sample_rate=22050, language_id_map={"ja": 0})

        @staticmethod
        def load(model_path, config_path):
            return FakeVoice()

        def synthesize(self, text, wav_file, **kwargs):
            calls.append((text, kwargs))
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(22050)
            wav_file.writeframes(b"\x01\x00" * 2205)

    monkeypatch.setitem(
        sys.modules, "piper_plus", types.SimpleNamespace(PiperVoice=FakeVoice)
    )
    args = aqm.build_parser().parse_args(
        [
            "synthesize",
            "--manifest",
            str(manifest),
            "--model",
            str(model),
            "--config",
            str(config),
            "--output-dir",
            str(output),
            "--languages",
            "ja",
        ]
    )
    assert args.func(args) == 0
    assert calls[0][1]["noise_scale"] == 0.0
    assert calls[0][1]["noise_w"] == 0.0
    assert calls[0][1]["length_scale"] == 1.0
    assert (output / "ja-001.wav").exists()
    assert (output / "synthesis.json").exists()


# ---------------------------------------------------------------------------
# #1441: language-appropriate error unit, missing values, provenance
# ---------------------------------------------------------------------------


def _recognized(aqm, language, expected, transcript):
    return aqm._asr_metrics(
        {"id": f"{language}-x", "language": language, "text": expected},
        {"status": "valid"},
        {"status": "recognized", "transcript_raw": transcript},
    )


def test_zh_error_rate_is_character_based(aqm):
    """One wrong hanzi out of six is 1/6, not a whole-sentence WER of 1.0."""
    result = _recognized(aqm, "zh", "今天天气很好。", "今天天气不好")
    assert result["wer"] is None
    assert result["cer"] == pytest.approx(1 / 6)
    assert result["edit_distance"] == 1


def test_zh_error_rate_ignores_spaces_and_punctuation(aqm):
    result = _recognized(aqm, "zh", "你好，世界！", "你 好 世 界")
    assert result["cer"] == 0.0
    assert result["wer"] is None


def test_ko_error_rate_is_character_based(aqm):
    """Korean eojeol spacing varies between recognizers; score syllables."""
    result = _recognized(aqm, "ko", "안녕하세요 반갑습니다.", "안녕하세요반갑습니다")
    assert result["cer"] == 0.0
    assert result["wer"] is None
    wrong = _recognized(aqm, "ko", "안녕하세요 반갑습니다.", "안녕하세요 반갑습니까")
    assert wrong["cer"] == pytest.approx(1 / 10)


def test_region_tagged_language_codes_use_their_base_language(aqm):
    assert _recognized(aqm, "zh-CN", "你好", "你好")["cer"] == 0.0
    assert _recognized(aqm, "ja_JP", "こんにちは", "こんにちは")["cer"] == 0.0
    assert _recognized(aqm, "pt-BR", "olá mundo", "olá mundo")["wer"] == 0.0


@pytest.mark.parametrize("language", ["en", "es", "fr", "pt", "sv"])
def test_space_delimited_languages_keep_word_error_rate(aqm, language):
    result = _recognized(aqm, language, "one two three four", "one two tree four")
    assert result["cer"] is None
    assert result["wer"] == pytest.approx(1 / 4)


def test_error_rate_unit_helper(aqm):
    assert aqm.error_rate_unit("ja") == "cer"
    assert aqm.error_rate_unit("zh") == "cer"
    assert aqm.error_rate_unit("ko") == "cer"
    assert aqm.error_rate_unit("en") == "wer"


def test_select_languages_rejects_reference_empty_after_normalization(aqm):
    """A reference that normalizes to nothing has no denominator to score."""
    samples = [{"id": "zh-x", "language": "zh", "text": "<speak><break/>。</speak>"}]
    with pytest.raises(ValueError, match="empty after normalization"):
        aqm.select_languages(samples, ["zh"])


def test_empty_reference_does_not_produce_an_error_rate(aqm):
    result = _recognized(aqm, "zh", "。", "你好")
    assert result["cer"] is None
    assert result["wer"] is None


def _v2_row(sample_id, language, *, wer=None, cer=None, duration=1.0):
    return {
        "id": sample_id,
        "language": language,
        "category": "short",
        "metrics": {"pesq_wb": None, "stoi": None, "utmos22": None, "wer": wer},
        "quality": {
            "status": "valid",
            "duration_sec": duration,
            "sample_rate": 22050,
            "rms_db": -20.0,
            "peak_db": -2.0,
            "silence_ratio": 0.1,
            "pcm_saturation_fraction": 0.0,
        },
        "asr": {"status": "recognized", "cer": cer, "wer": wer},
    }


def _six_language_rows():
    return [
        _v2_row("ja-001", "ja", cer=0.0),
        _v2_row("en-001", "en", wer=0.0),
        _v2_row("zh-001", "zh", cer=0.0),
        _v2_row("es-001", "es", wer=0.0),
        _v2_row("fr-001", "fr", wer=0.0),
        _v2_row("pt-001", "pt", wer=0.0),
    ]


def _metrics_rows(aqm, raw_rows):
    return [
        aqm.MetricsRow(
            id=s["id"],
            language=s["language"],
            category=s["category"],
            **{k: s["metrics"].get(k) for k in aqm.METRIC_KEYS},
            quality=s.get("quality"),
            asr=s.get("asr"),
        )
        for s in raw_rows
    ]


def _v2_baseline(rows):
    return {
        "schema_version": 2,
        "thresholds": {"wer_max_increase": 0.05, "cer_max_increase": 0.05},
        "samples": rows,
    }


def test_diff_flags_single_language_degradation(aqm):
    baseline = _v2_baseline(_six_language_rows())
    current = _six_language_rows()
    current[2]["asr"]["cer"] = 0.5  # only zh degrades
    report = aqm.compute_diff(_metrics_rows(aqm, current), baseline, schema_version=2)
    flagged = [(row.id, row.metric) for row in report.rows if row.regression]
    assert flagged == [("zh-001", "cer")]
    assert report.regressions == 1
    assert report.missing == 0


def test_diff_counts_missing_current_value_as_regression(aqm):
    baseline = _v2_baseline(_six_language_rows())
    current = _six_language_rows()
    current[3]["metrics"]["wer"] = None  # es ASR failed
    current[3]["asr"] = {"status": "asr_failed", "cer": None, "wer": None}
    report = aqm.compute_diff(_metrics_rows(aqm, current), baseline, schema_version=2)
    missing = [row for row in report.rows if row.missing]
    assert [(row.id, row.metric) for row in missing] == [("es-001", "wer")]
    assert missing[0].regression is True
    assert missing[0].baseline == 0.0
    assert missing[0].current is None
    assert report.missing == 1
    assert report.regressions == 1


def test_diff_reports_samples_absent_from_current(aqm):
    baseline = _v2_baseline(_six_language_rows())
    current = [row for row in _six_language_rows() if row["language"] != "fr"]
    report = aqm.compute_diff(_metrics_rows(aqm, current), baseline, schema_version=2)
    assert report.missing_samples == ["fr-001"]
    fr_rows = [row for row in report.rows if row.id == "fr-001"]
    assert fr_rows, "a vanished sample must appear in the report"
    assert all(row.missing and row.regression for row in fr_rows)
    assert "wer" in {row.metric for row in fr_rows}
    assert report.regressions == len(fr_rows)
    assert report.regressions > 0


def test_diff_new_metric_without_baseline_is_not_a_regression(aqm):
    """Baseline None with a current value is the bootstrap path, not missing."""
    baseline = _v2_baseline(_six_language_rows())
    current = _six_language_rows()
    current[0]["metrics"]["pesq_wb"] = 4.0
    report = aqm.compute_diff(_metrics_rows(aqm, current), baseline, schema_version=2)
    assert report.regressions == 0
    assert report.missing == 0


def test_render_markdown_lists_missing_values_and_samples(aqm):
    baseline = _v2_baseline(_six_language_rows())
    current = [row for row in _six_language_rows() if row["language"] != "pt"]
    current[1]["metrics"]["wer"] = None
    current[1]["asr"]["wer"] = None
    report = aqm.compute_diff(_metrics_rows(aqm, current), baseline, schema_version=2)
    md = aqm.render_markdown(report)
    assert "missing: **" in md
    assert "`pt-001`" in md
    assert "| `en-001` | wer | 0.000 | — | missing" in md


def test_diff_cli_fails_on_missing_with_fail_on_regression(aqm, tmp_path):
    provenance = {"manifest_sha256": "m", "languages": ["ja", "en"]}
    baseline_rows = _six_language_rows()[:2]
    current_rows = _six_language_rows()[:1]  # en vanished
    metrics_path = tmp_path / "metrics.json"
    baseline_path = tmp_path / "baseline.json"
    output_path = tmp_path / "diff.md"
    metrics_path.write_text(
        json.dumps(
            {"schema_version": 2, "provenance": provenance, "samples": current_rows}
        )
    )
    baseline_path.write_text(
        json.dumps(
            {"schema_version": 2, "provenance": provenance, "samples": baseline_rows}
        )
    )
    args = aqm.build_parser().parse_args(
        [
            "diff",
            "--metrics",
            str(metrics_path),
            "--baseline",
            str(baseline_path),
            "--output",
            str(output_path),
            "--fail-on-regression",
        ]
    )
    assert args.func(args) == 1
    assert "`en-001`" in output_path.read_text(encoding="utf-8")


def _synthesis_provenance(model_sha="model-a", config_sha="config-a"):
    return {
        "manifest_sha256": "manifest",
        "languages": ["ja", "en"],
        "synthesis": {
            "manifest_sha256": "manifest",
            "model": {"path": "/tmp/m.onnx", "sha256": model_sha},
            "config": {"path": "/tmp/m.onnx.json", "sha256": config_sha},
            "deterministic_inference": {
                "noise_scale": 0.0,
                "noise_w": 0.0,
                "length_scale": 1.0,
            },
            "elapsed_sec": 1.0,
        },
    }


@pytest.mark.parametrize(
    ("baseline_prov", "match"),
    [
        (_synthesis_provenance(model_sha="model-b"), r"synthesis\.model\.sha256"),
        (_synthesis_provenance(config_sha="config-b"), r"synthesis\.config\.sha256"),
    ],
)
def test_provenance_rejects_different_synthesis_model_or_config(
    aqm, baseline_prov, match
):
    current = {"provenance": _synthesis_provenance()}
    baseline = {"provenance": baseline_prov}
    with pytest.raises(ValueError, match=match):
        aqm.validate_comparison_provenance(current, baseline)


def test_provenance_rejects_different_inference_settings(aqm):
    current = {"provenance": _synthesis_provenance()}
    baseline_prov = _synthesis_provenance()
    baseline_prov["synthesis"]["deterministic_inference"]["noise_scale"] = 0.667
    with pytest.raises(ValueError, match="deterministic_inference"):
        aqm.validate_comparison_provenance(current, {"provenance": baseline_prov})


def test_provenance_rejects_synthesis_sha_present_on_one_side_only(aqm):
    current = {"provenance": _synthesis_provenance()}
    baseline_prov = _synthesis_provenance()
    del baseline_prov["synthesis"]["model"]["sha256"]
    with pytest.raises(ValueError, match=r"synthesis\.model\.sha256"):
        aqm.validate_comparison_provenance(current, {"provenance": baseline_prov})


def test_provenance_accepts_same_synthesis_and_ignores_elapsed_time(aqm):
    current = {"provenance": _synthesis_provenance()}
    baseline_prov = _synthesis_provenance()
    baseline_prov["synthesis"]["elapsed_sec"] = 99.0
    baseline_prov["synthesis"]["model"]["path"] = "/elsewhere/m.onnx"
    aqm.validate_comparison_provenance(current, {"provenance": baseline_prov})


def test_provenance_rejects_error_unit_change_for_a_sample(aqm):
    """An old zh WER baseline cannot be compared with a zh CER candidate."""
    old_zh = _v2_row("zh-001", "zh", wer=1.0)
    new_zh = _v2_row("zh-001", "zh", cer=0.1)
    with pytest.raises(ValueError, match="error-rate unit"):
        aqm.validate_comparison_provenance({"samples": [new_zh]}, {"samples": [old_zh]})


def test_diff_detects_missing_cer_and_quality_when_current_row_has_no_quality(aqm):
    """A v1-shaped current row (stub, old evaluator) must not hide v2 values."""
    baseline = _v2_baseline([_v2_row("zh-001", "zh", cer=0.0)])
    current = [aqm.MetricsRow(id="zh-001", language="zh", category="short")]
    report = aqm.compute_diff(current, baseline, schema_version=1)
    missing = {row.metric for row in report.rows if row.missing}
    assert "cer" in missing
    assert {"duration_sec", "rms_db", "sample_rate"} <= missing
    assert report.regressions == report.missing == len(missing)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True])
def test_diff_treats_non_finite_or_bool_current_value_as_missing(aqm, bad):
    baseline = _v2_baseline([_v2_row("en-001", "en", wer=0.0)])
    current = [_v2_row("en-001", "en", wer=0.0)]
    current[0]["metrics"]["wer"] = bad
    report = aqm.compute_diff(_metrics_rows(aqm, current), baseline, schema_version=2)
    wer = [row for row in report.rows if row.metric == "wer"]
    assert wer[0].missing is True
    assert wer[0].regression is True


def test_to_bencher_json_skips_inf_and_bool(aqm):
    rows = [
        aqm.MetricsRow(
            id="x", language="en", category="s", pesq_wb=float("inf"), wer=True
        )
    ]
    assert aqm.to_bencher_json(rows) == {}


def test_diff_treats_stub_baseline_as_missing_baseline(aqm, tmp_path):
    stub = tmp_path / "stub.json"
    args = aqm.build_parser().parse_args(
        ["synthesize-stubs", "--manifest", str(MANIFEST), "--output", str(stub)]
    )
    assert args.func(args) == 0
    stub_payload = json.loads(stub.read_text(encoding="utf-8"))
    current = _metrics_rows(aqm, [_v2_row("ja-short-001", "ja", cer=0.0)])
    report = aqm.compute_diff(current, stub_payload, schema_version=2)
    assert report.missing_baseline is True
    assert "No baseline yet" in aqm.render_markdown(report)


def _write_diff_inputs(tmp_path, current, baseline):
    metrics_path = tmp_path / "metrics.json"
    baseline_path = tmp_path / "baseline.json"
    metrics_path.write_text(json.dumps(current))
    baseline_path.write_text(json.dumps(baseline))
    return [
        "diff",
        "--metrics",
        str(metrics_path),
        "--baseline",
        str(baseline_path),
        "--output",
        str(tmp_path / "diff.md"),
    ]


def test_diff_cli_rejects_error_unit_change(aqm, tmp_path):
    argv = _write_diff_inputs(
        tmp_path,
        {"schema_version": 2, "samples": [_v2_row("zh-001", "zh", cer=0.1)]},
        {"schema_version": 2, "samples": [_v2_row("zh-001", "zh", wer=1.0)]},
    )
    with pytest.raises(ValueError, match="error-rate unit"):
        aqm.main(argv)


def test_diff_cli_rejects_different_synthesis_model(aqm, tmp_path):
    rows = [_v2_row("en-001", "en", wer=0.0)]
    argv = _write_diff_inputs(
        tmp_path,
        {"schema_version": 2, "provenance": _synthesis_provenance(), "samples": rows},
        {
            "schema_version": 2,
            "provenance": _synthesis_provenance(model_sha="model-b"),
            "samples": rows,
        },
    )
    with pytest.raises(ValueError, match=r"synthesis\.model\.sha256"):
        aqm.main(argv)


def test_diff_cli_skips_synthesis_check_when_one_side_has_no_synthesis(aqm, tmp_path):
    rows = [_v2_row("en-001", "en", wer=0.0)]
    baseline_prov = _synthesis_provenance()
    del baseline_prov["synthesis"]
    argv = _write_diff_inputs(
        tmp_path,
        {"schema_version": 2, "provenance": _synthesis_provenance(), "samples": rows},
        {"schema_version": 2, "provenance": baseline_prov, "samples": rows},
    )
    assert aqm.main(argv) == 0


def test_whisper_receives_base_language_for_region_tag(aqm, tmp_path):
    cli = tmp_path / "whisper-cli"
    model = tmp_path / "model.bin"
    wav_path = tmp_path / "sample.wav"
    for path in (cli, model, wav_path):
        path.write_bytes(b"x")
    completed = types.SimpleNamespace(
        returncode=0, stderr="", stdout=json.dumps({"text": "你好"})
    )
    with patch.object(aqm.subprocess, "run", return_value=completed) as run:
        aqm.run_whisper_cpp(
            wav_path, language="zh-CN", whisper_cli=cli, whisper_model=model
        )
    command = run.call_args.args[0]
    assert command[command.index("-l") + 1] == "zh"


def test_compute_cli_scores_zh_by_character(aqm, tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    synthesized = tmp_path / "synthesized"
    synthesized.mkdir()
    manifest.write_text(
        json.dumps(
            {
                "samples": [
                    {"id": "zh-001", "language": "zh", "text": "今天天气很好。"},
                    {"id": "en-001", "language": "en", "text": "Hello big world."},
                ]
            }
        )
    )
    for sample_id in ("zh-001", "en-001"):
        with wave.open(str(synthesized / f"{sample_id}.wav"), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(22050)
            wav_file.writeframes(b"\x00\x10" * 2205)
    transcripts = {"zh": "今天天气不好", "en": "Hello big word"}
    monkeypatch.setattr(
        aqm,
        "run_whisper_cpp",
        lambda wav, *, language, whisper_cli, whisper_model: {
            "status": "recognized",
            "transcript_raw": transcripts[language],
        },
    )
    cli = tmp_path / "whisper-cli"
    model = tmp_path / "model.bin"
    cli.write_bytes(b"cli")
    model.write_bytes(b"model")
    output = tmp_path / "metrics.json"
    bencher = tmp_path / "bencher.json"
    rc = aqm.main(
        [
            "compute",
            "--manifest",
            str(manifest),
            "--synthesized",
            str(synthesized),
            "--output",
            str(output),
            "--languages",
            "zh,en",
            "--whisper-cli",
            str(cli),
            "--whisper-model",
            str(model),
            "--bencher-json",
            str(bencher),
        ]
    )
    assert rc == 0
    rows = {row["id"]: row for row in json.loads(output.read_text())["samples"]}
    assert rows["zh-001"]["metrics"]["wer"] is None
    assert rows["zh-001"]["asr"]["cer"] == pytest.approx(1 / 6)
    assert rows["en-001"]["metrics"]["wer"] == pytest.approx(1 / 3)
    assert rows["en-001"]["asr"]["cer"] is None
    payload = json.loads(bencher.read_text())
    assert "zh-001.cer" in payload and "zh-001.wer" not in payload
    assert "en-001.wer" in payload and "en-001.cer" not in payload


# ---------------------------------------------------------------------------
# #1441 (rest): manifest schema v2
# ---------------------------------------------------------------------------

REQUIRED_CATEGORIES = ("short", "long", "question", "number", "proper_noun", "mixed")
SIX_LANGUAGES = ("ja", "en", "zh", "es", "fr", "pt")


def _manifest_data():
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_checked_in_manifest_is_v2_with_full_category_coverage(aqm):
    data = _manifest_data()
    assert data["schema_version"] == 2
    assert tuple(data["required_categories"]) == REQUIRED_CATEGORIES
    assert aqm.validate_manifest(data, require_coverage=True) == []
    covered = {(s["language"], s["category"]) for s in data["samples"]}
    for language in SIX_LANGUAGES:
        for category in REQUIRED_CATEGORIES:
            assert (language, category) in covered, (language, category)


def test_manifest_v2_samples_declare_overlap_reading_and_reference(aqm):
    for sample in _manifest_data()["samples"]:
        assert sample["training_overlap"] in aqm.TRAINING_OVERLAP_VALUES
        assert "expected_phonemes" in sample
        assert "reference_audio" in sample


def test_validate_manifest_detects_a_missing_category(aqm):
    data = _manifest_data()
    data["samples"] = [
        s
        for s in data["samples"]
        if not (s["language"] == "fr" and s["category"] == "question")
    ]
    problems = aqm.validate_manifest(data, require_coverage=True)
    assert any("fr" in p and "question" in p for p in problems), problems


def test_validate_manifest_detects_a_language_without_samples(aqm):
    data = _manifest_data()
    data["samples"] = [s for s in data["samples"] if s["language"] != "pt"]
    problems = aqm.validate_manifest(data, require_coverage=True)
    assert sum("pt" in p for p in problems) == len(REQUIRED_CATEGORIES)


@pytest.mark.parametrize(
    ("key", "value", "needle"),
    [
        ("training_overlap", None, "training_overlap"),
        ("training_overlap", "maybe", "training_overlap"),
        ("category", "chitchat", "category"),
        ("expected_phonemes", 5, "expected_phonemes"),
        ("reference_audio", "ref.wav", "reference_audio"),
    ],
)
def test_validate_manifest_rejects_bad_v2_annotations(aqm, key, value, needle):
    data = _manifest_data()
    sample = data["samples"][0]
    if value is None:
        del sample[key]
    else:
        sample[key] = value
    problems = aqm.validate_manifest(data)
    assert any(sample["id"] in p and needle in p for p in problems), problems


def test_validate_manifest_rejects_unknown_schema_version(aqm):
    data = _manifest_data()
    data["schema_version"] = 3
    assert any("schema_version" in p for p in aqm.validate_manifest(data))


def _write_v1_manifest(tmp_path):
    path = tmp_path / "v1.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "samples": [
                    {"id": "ja-1", "language": "ja", "category": "short", "text": "あ"}
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_v1_manifest_still_loads_with_unchecked_annotations(aqm, tmp_path):
    path = _write_v1_manifest(tmp_path)
    (sample,) = aqm.load_manifest(path)
    assert sample["training_overlap"] == "unchecked"
    assert sample["expected_phonemes"] is None
    assert sample["reference_audio"] is None
    data = json.loads(path.read_text(encoding="utf-8"))
    assert aqm.validate_manifest(data) == []
    coverage = aqm.validate_manifest(data, require_coverage=True)
    assert any("schema_version 1" in p for p in coverage)


def test_load_manifest_rejects_unknown_schema_version(aqm, tmp_path):
    path = tmp_path / "v9.json"
    path.write_text(json.dumps({"schema_version": 9, "samples": []}))
    with pytest.raises(ValueError, match="schema_version"):
        aqm.load_manifest(path)


def test_check_manifest_cli(aqm, tmp_path):
    ok = aqm.build_parser().parse_args(["check-manifest", "--manifest", str(MANIFEST)])
    assert ok.func(ok) == 0
    data = _manifest_data()
    data["samples"] = [s for s in data["samples"] if s["category"] != "mixed"]
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    bad = aqm.build_parser().parse_args(["check-manifest", "--manifest", str(broken)])
    assert bad.func(bad) == 1
    v1 = aqm.build_parser().parse_args(
        ["check-manifest", "--manifest", str(_write_v1_manifest(tmp_path))]
    )
    assert v1.func(v1) == 1


# ---------------------------------------------------------------------------
# #1441 (rest): PER, signal metrics in compute, N/A synthesis modes
# ---------------------------------------------------------------------------


def test_phoneme_error_rate(aqm):
    assert aqm.phoneme_error_rate(["k", "o"], ["k", "a"]) == pytest.approx(0.5)
    assert aqm.phoneme_error_rate("k o N", ["k", "o", "N"]) == 0.0
    assert aqm.phoneme_error_rate([], ["a"]) is None


def _tone_wav(path, *, freq=200.0, seconds=0.6, rate=22050):
    frames = bytearray()
    for i in range(int(rate * seconds)):
        value = int(12000 * math.sin(2 * math.pi * freq * i / rate))
        frames += int(value).to_bytes(2, "little", signed=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(bytes(frames))


def _signal_case(tmp_path, *, expected_phonemes, synthesis_phonemes):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "languages": ["ja"],
                "required_categories": ["short"],
                "samples": [
                    {
                        "id": "ja-001",
                        "language": "ja",
                        "category": "short",
                        "text": "こんにちは",
                        "training_overlap": "unchecked",
                        "expected_phonemes": expected_phonemes,
                        "reference_audio": None,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    synthesized = tmp_path / "synthesized"
    synthesized.mkdir()
    _tone_wav(synthesized / "ja-001.wav")
    record = {"id": "ja-001", "sample_rate": 22050}
    if synthesis_phonemes is not None:
        record["phonemes"] = synthesis_phonemes
    (synthesized / "synthesis.json").write_text(
        json.dumps({"schema_version": 2, "mode": "inference", "samples": [record]}),
        encoding="utf-8",
    )
    return manifest, synthesized


def _compute(aqm, manifest, synthesized, output, *extra):
    args = aqm.build_parser().parse_args(
        [
            "compute",
            "--manifest",
            str(manifest),
            "--synthesized",
            str(synthesized),
            "--output",
            str(output),
            "--languages",
            "ja",
            "--allow-missing-deps",
            *extra,
        ]
    )
    rc = args.func(args)
    return rc, json.loads(output.read_text(encoding="utf-8"))


def test_compute_reports_per_and_signal_metrics_with_reference(aqm, tmp_path):
    manifest, synthesized = _signal_case(
        tmp_path,
        expected_phonemes=["k", "o", "N", "n", "i", "ch", "i", "w", "a"],
        synthesis_phonemes=["k", "o", "N", "n", "i", "ch", "i", "w", "o"],
    )
    references = tmp_path / "refs"
    references.mkdir()
    _tone_wav(references / "ja-001.wav")
    embeddings = tmp_path / "emb.json"
    embeddings.write_text(
        json.dumps(
            {
                "embeddings": {
                    "ja-001": {"reference": [1.0, 0.0], "synthesized": [1.0, 0.0]}
                }
            }
        )
    )
    rc, data = _compute(
        aqm,
        manifest,
        synthesized,
        tmp_path / "metrics.json",
        "--reference-dir",
        str(references),
        "--speaker-embeddings",
        str(embeddings),
    )
    assert rc == 0
    (row,) = data["samples"]
    signal = row["signal"]
    assert signal["metrics"]["per"] == pytest.approx(1 / 9)
    assert signal["per_source"] == "synthesis_frontend_phonemes"
    assert signal["metrics"]["speaker_similarity"] == pytest.approx(1.0)
    assert signal["metrics"]["f0_rmse_cents"] == pytest.approx(0.0, abs=1.0)
    assert signal["alignment"]["method"] == "dtw"
    assert signal["reference_audio"]["source"] == "reference_dir"
    assert signal["na_reasons"] == {}
    assert data["provenance"]["signal_config"]["alignment"]["method"] == "dtw"


def test_compute_marks_unmeasurable_signal_metrics_with_reasons(aqm, tmp_path):
    manifest, synthesized = _signal_case(
        tmp_path, expected_phonemes=None, synthesis_phonemes=["a"]
    )
    rc, data = _compute(aqm, manifest, synthesized, tmp_path / "metrics.json")
    assert rc == 0
    (row,) = data["samples"]
    signal = row["signal"]
    assert signal["metrics"]["per"] is None
    assert signal["na_reasons"]["per"] == "no_expected_phonemes"
    assert signal["metrics"]["f0_rmse_cents"] is None
    assert signal["na_reasons"]["f0_rmse_cents"] == "no_reference_audio"
    assert signal["na_reasons"]["speaker_similarity"] == "no_speaker_embedding"
    assert signal["metrics"]["f0_mean_hz"] == pytest.approx(200.0, rel=0.03)


def test_compute_per_without_frontend_phonemes_is_missing(aqm, tmp_path):
    manifest, synthesized = _signal_case(
        tmp_path, expected_phonemes=["a"], synthesis_phonemes=None
    )
    _, data = _compute(aqm, manifest, synthesized, tmp_path / "metrics.json")
    signal = data["samples"][0]["signal"]
    assert signal["metrics"]["per"] is None
    assert signal["na_reasons"]["per"] == "no_hypothesis_phonemes"


def test_compute_without_numpy_records_signal_metrics_as_missing(
    aqm, tmp_path, monkeypatch
):
    manifest, synthesized = _signal_case(
        tmp_path, expected_phonemes=["a"], synthesis_phonemes=["a"]
    )

    def _unavailable():
        raise ImportError("No module named 'numpy'")

    monkeypatch.setattr(aqm, "_load_signal_module", _unavailable)
    rc, data = _compute(aqm, manifest, synthesized, tmp_path / "metrics.json")
    assert rc == 0
    signal = data["samples"][0]["signal"]
    # PER is pure Python and still measured.
    assert signal["metrics"]["per"] == 0.0
    assert signal["metrics"]["f0_mean_hz"] is None
    assert signal["na_reasons"]["f0_mean_hz"] == "numpy_unavailable"
    assert data["provenance"]["signal_config"] is None


@pytest.mark.parametrize(
    ("mode", "checkpoint", "reference", "status", "reason"),
    [
        ("inference", None, None, "supported", None),
        ("posterior_reconstruction", None, None, "n/a", "requires_training_checkpoint"),
        (
            "posterior_reconstruction",
            "x.ckpt",
            None,
            "n/a",
            "requires_reference_recording",
        ),
        ("mas_aligned_prior", "x.ckpt", {"path": "r.wav"}, "n/a", "not_implemented"),
        (
            "mas_aligned_prior",
            None,
            {"path": "r.wav"},
            "n/a",
            "requires_training_checkpoint",
        ),
    ],
)
def test_synthesis_mode_status(aqm, mode, checkpoint, reference, status, reason):
    sample = {"id": "ja-1", "reference_audio": reference}
    result = aqm.synthesis_mode_status(mode, sample, checkpoint=checkpoint)
    assert result["status"] == status
    assert result["reason"] == reason


def test_synthesis_mode_status_rejects_unknown_mode(aqm):
    with pytest.raises(ValueError, match="mode"):
        aqm.synthesis_mode_status("vocoder_only", {"id": "x"}, checkpoint=None)


def test_synthesize_cli_unsupported_mode_writes_na_without_loading_a_voice(
    aqm, tmp_path, monkeypatch
):
    class Boom:
        def __getattr__(self, name):
            raise AssertionError("piper_plus must not be loaded for an N/A mode")

    monkeypatch.setitem(sys.modules, "piper_plus", Boom())
    model = tmp_path / "model.onnx"
    config = tmp_path / "config.json"
    model.write_bytes(b"model")
    config.write_bytes(b"config")
    output = tmp_path / "synthesized"
    args = aqm.build_parser().parse_args(
        [
            "synthesize",
            "--manifest",
            str(MANIFEST),
            "--model",
            str(model),
            "--config",
            str(config),
            "--output-dir",
            str(output),
            "--languages",
            "ja",
            "--mode",
            "posterior_reconstruction",
        ]
    )
    assert args.func(args) == 0
    metadata = json.loads((output / "synthesis.json").read_text(encoding="utf-8"))
    assert metadata["mode"] == "posterior_reconstruction"
    assert metadata["samples"]
    assert all(r["status"] == "n/a" for r in metadata["samples"])
    assert {r["reason"] for r in metadata["samples"]} == {
        "requires_training_checkpoint"
    }
    assert not list(output.glob("*.wav"))

    rc, data = _compute(aqm, MANIFEST, output, tmp_path / "metrics.json")
    assert rc == 0
    for row in data["samples"]:
        assert row["mode_status"] == {
            "mode": "posterior_reconstruction",
            "status": "n/a",
            "reason": "requires_training_checkpoint",
        }
        assert row["quality"]["status"] == "not_applicable"
        assert row["asr"]["status"] == "not_applicable"


def test_synthesize_cli_records_frontend_phonemes(aqm, tmp_path, monkeypatch):
    manifest, _ = _signal_case(
        tmp_path, expected_phonemes=None, synthesis_phonemes=None
    )
    model = tmp_path / "model.onnx"
    config = tmp_path / "config.json"
    model.write_bytes(b"model")
    config.write_bytes(b"config")

    class FakeVoice:
        config = types.SimpleNamespace(sample_rate=22050, language_id_map={"ja": 0})

        @staticmethod
        def load(model_path, config_path):
            return FakeVoice()

        def phonemize(self, text, **kwargs):
            return [["k", "o"], ["N"]]

        def synthesize(self, text, wav_file, **kwargs):
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(22050)
            wav_file.writeframes(b"\x01\x00" * 2205)

    monkeypatch.setitem(
        sys.modules, "piper_plus", types.SimpleNamespace(PiperVoice=FakeVoice)
    )
    output = tmp_path / "out"
    args = aqm.build_parser().parse_args(
        [
            "synthesize",
            "--manifest",
            str(manifest),
            "--model",
            str(model),
            "--config",
            str(config),
            "--output-dir",
            str(output),
            "--languages",
            "ja",
        ]
    )
    assert args.func(args) == 0
    metadata = json.loads((output / "synthesis.json").read_text(encoding="utf-8"))
    assert metadata["mode"] == "inference"
    assert metadata["samples"][0]["phonemes"] == ["k", "o", "N"]


# ---------------------------------------------------------------------------
# #1441 (rest): per-language JSON and comparison table
# ---------------------------------------------------------------------------


def _report_row(sample_id, language, *, rate=0.0, signal=None, na=None):
    row = _v2_row(
        sample_id,
        language,
        cer=rate if aqm_unit(language) == "cer" else None,
        wer=rate if aqm_unit(language) == "wer" else None,
    )
    row["signal"] = {
        "metrics": {"per": None, "f0_rmse_cents": None, **(signal or {})},
        "na_reasons": {
            "per": "no_expected_phonemes",
            "f0_rmse_cents": "no_reference_audio",
            **(na or {}),
        },
        "alignment": None,
    }
    return row


def aqm_unit(language):
    return "cer" if language in {"ja", "zh", "ko"} else "wer"


def _report_doc(rows, *, manifest_sha="m1", model_sha="model-a"):
    return {
        "schema_version": 2,
        "provenance": {
            "manifest_sha256": manifest_sha,
            "languages": sorted({r["language"] for r in rows}),
            "synthesis": {
                "model": {"sha256": model_sha},
                "config": {"sha256": "config-a"},
                "manifest_sha256": manifest_sha,
                "deterministic_inference": {"noise_scale": 0.0},
                "mode": "inference",
            },
        },
        "samples": rows,
    }


def _six_report_rows(**overrides):
    rows = []
    for language in SIX_LANGUAGES:
        for index in (1, 2):
            rate = overrides.get(f"{language}-{index}", 0.0)
            rows.append(_report_row(f"{language}-00{index}", language, rate=rate))
    return rows


def test_language_report_aggregates_per_language(aqm):
    report = aqm.build_language_report(_report_doc(_six_report_rows()))
    assert set(report["languages"]) == set(SIX_LANGUAGES)
    ja = report["languages"]["ja"]
    assert ja["samples"] == 2
    assert ja["metrics"]["cer"] == {
        "n": 2,
        "missing": 0,
        "not_applicable": 0,
        "mean": 0.0,
        "min": 0.0,
        "max": 0.0,
    }
    # The unit a language does not use is neither missing nor N/A.
    assert "wer" not in ja["metrics"]
    assert "cer" not in report["languages"]["en"]["metrics"]
    assert ja["metrics"]["per"]["not_applicable"] == 2
    assert ja["metrics"]["per"]["missing"] == 0
    assert ja["metrics"]["per"]["mean"] is None


def test_language_report_excludes_missing_values_from_the_mean(aqm):
    rows = _six_report_rows(**{"zh-1": 0.2})
    rows[5]["asr"] = {"status": "asr_failed", "cer": None, "wer": None}  # zh-002
    report = aqm.build_language_report(_report_doc(rows))
    cer = report["languages"]["zh"]["metrics"]["cer"]
    assert cer["n"] == 1
    assert cer["missing"] == 1
    assert cer["mean"] == pytest.approx(0.2)


def test_language_report_flags_a_single_language_regression(aqm):
    baseline = _report_doc(_six_report_rows())
    candidate = _report_doc(_six_report_rows(**{"fr-1": 0.4, "fr-2": 0.2}))
    report = aqm.build_language_report(candidate, baseline)
    comparison = report["comparison"]
    assert comparison["regressed_languages"] == ["fr"]
    fr = comparison["languages"]["fr"]["wer"]
    assert fr["delta"] == pytest.approx(0.3)
    assert fr["regressed"] is True
    assert comparison["languages"]["en"]["wer"]["regressed"] is False
    assert report["input_mismatch"] == []


def test_language_report_counts_missing_values_and_languages_as_regressions(aqm):
    baseline = _report_doc(_six_report_rows())
    rows = [r for r in _six_report_rows() if r["language"] != "pt"]
    rows[4]["asr"] = {"status": "asr_failed", "cer": None, "wer": None}  # zh-001
    candidate = _report_doc(rows)
    candidate["provenance"]["languages"] = baseline["provenance"]["languages"]
    report = aqm.build_language_report(candidate, baseline)
    comparison = report["comparison"]
    assert comparison["missing_languages"] == ["pt"]
    assert sorted(comparison["missing_samples"]) == ["pt-001", "pt-002"]
    zh = comparison["languages"]["zh"]["cer"]
    assert zh["missing_increase"] == 1
    assert zh["regressed"] is True
    assert comparison["regressed_languages"] == ["pt", "zh"]


def test_language_report_detects_input_mismatch(aqm):
    baseline = _report_doc(_six_report_rows())
    candidate = _report_doc(_six_report_rows(), manifest_sha="m2", model_sha="model-b")
    candidate["samples"].append(_report_row("ja-099", "ja"))
    report = aqm.build_language_report(candidate, baseline)
    fields = {m["field"] for m in report["input_mismatch"]}
    assert {"manifest_sha256", "synthesis.model.sha256", "sample_set"} <= fields


def test_language_report_detects_mode_and_language_changes(aqm):
    baseline = _report_doc(_six_report_rows())
    candidate = _report_doc(_six_report_rows())
    candidate["provenance"]["synthesis"]["mode"] = "posterior_reconstruction"
    candidate["samples"][0]["language"] = "en"
    report = aqm.build_language_report(candidate, baseline)
    fields = {m["field"] for m in report["input_mismatch"]}
    assert "synthesis.mode" in fields
    assert "sample_language:ja-001" in fields


def test_language_report_cli_writes_reproducible_json_and_table(aqm, tmp_path):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(_report_doc(_six_report_rows())))
    candidate_path.write_text(
        json.dumps(_report_doc(_six_report_rows(**{"ja-1": 0.5})))
    )
    outputs = []
    for run in (1, 2):
        out_json = tmp_path / f"report{run}.json"
        out_md = tmp_path / f"report{run}.md"
        argv = [
            "language-report",
            "--metrics",
            str(candidate_path),
            "--baseline",
            str(baseline_path),
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
            "--fail-on-regression",
        ]
        args = aqm.build_parser().parse_args(argv)
        assert args.func(args) == 1
        outputs.append((out_json.read_text(encoding="utf-8"), out_md.read_text()))
    assert outputs[0][0].replace("report1", "reportN") == outputs[1][0].replace(
        "report2", "reportN"
    )
    data = json.loads(outputs[0][0])
    assert data["kind"] == "audio_language_report"
    assert data["argv"][0] == "language-report"
    assert data["inputs"]["metrics"]["sha256"] == aqm.sha256_file(candidate_path)
    assert data["inputs"]["baseline"]["sha256"] == aqm.sha256_file(baseline_path)
    assert data["comparison"]["regressed_languages"] == ["ja"]
    table = outputs[0][1]
    assert "| Language |" in table
    assert "| ja |" in table
    assert "regressed" in table


def test_language_report_cli_refuses_input_mismatch(aqm, tmp_path):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(_report_doc(_six_report_rows())))
    candidate_path.write_text(
        json.dumps(_report_doc(_six_report_rows(), manifest_sha="other"))
    )
    base_argv = [
        "language-report",
        "--metrics",
        str(candidate_path),
        "--baseline",
        str(baseline_path),
        "--output-json",
        str(tmp_path / "r.json"),
        "--output-md",
        str(tmp_path / "r.md"),
    ]
    args = aqm.build_parser().parse_args(base_argv)
    assert args.func(args) == 2
    assert json.loads((tmp_path / "r.json").read_text())["input_mismatch"]
    args = aqm.build_parser().parse_args([*base_argv, "--allow-input-mismatch"])
    assert args.func(args) == 0


def test_language_report_counts_not_applicable_mode_separately(aqm):
    rows = _six_report_rows()
    for row in rows:
        row["mode_status"] = {
            "mode": "mas_aligned_prior",
            "status": "n/a",
            "reason": "requires_training_checkpoint",
        }
        row["asr"] = {"status": "not_applicable", "cer": None, "wer": None}
    report = aqm.build_language_report(_report_doc(rows))
    ja = report["languages"]["ja"]
    assert ja["not_applicable_samples"] == 2
    assert ja["metrics"]["cer"]["missing"] == 0
    assert ja["metrics"]["cer"]["not_applicable"] == 2


def test_signal_metric_keys_mirror_the_signal_module(aqm):
    assert aqm.SIGNAL_METRIC_KEYS == aqm._load_signal_module().SIGNAL_METRIC_KEYS


def test_provenance_rejects_different_synthesis_mode(aqm):
    current = {"provenance": _synthesis_provenance(), "samples": []}
    baseline = {"provenance": _synthesis_provenance(), "samples": []}
    current["provenance"]["synthesis"]["mode"] = "posterior_reconstruction"
    with pytest.raises(ValueError, match=r"synthesis\.mode"):
        aqm.validate_comparison_provenance(current, baseline)
    # synthesis.json before #1441 had no mode: it was plain inference.
    current["provenance"]["synthesis"]["mode"] = "inference"
    aqm.validate_comparison_provenance(current, baseline)


# ---------------------------------------------------------------------------
# #1450: comparing two models under the Q01 conditions
# ---------------------------------------------------------------------------


def _two_sample_manifest(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "samples": [
                    {
                        "id": "ja-001",
                        "language": "ja",
                        "category": "short",
                        "text": "こんにちは",
                    },
                    {
                        "id": "ja-002",
                        "language": "ja",
                        "category": "short",
                        "text": "ありがとう",
                    },
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return manifest


def _embedding_voice(calls, input_names=("input", "speaker_embedding")):
    class FakeInput:
        def __init__(self, name):
            self.name = name

    class FakeSession:
        @staticmethod
        def get_inputs():
            return [FakeInput(name) for name in input_names]

    class FakeVoice:
        config = types.SimpleNamespace(sample_rate=22050, language_id_map={"ja": 0})
        session = FakeSession()

        @staticmethod
        def load(model_path, config_path):
            return FakeVoice()

        def synthesize(self, text, wav_file, **kwargs):
            calls.append((text, kwargs))
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(22050)
            wav_file.writeframes(b"\x01\x00" * 2205)

    return FakeVoice


def _synthesize_argv(manifest, tmp_path, *extra):
    model = tmp_path / "model.onnx"
    config = tmp_path / "config.json"
    model.write_bytes(b"model")
    config.write_bytes(b"config")
    return [
        "synthesize",
        "--manifest",
        str(manifest),
        "--model",
        str(model),
        "--config",
        str(config),
        "--output-dir",
        str(tmp_path / "out"),
        "--languages",
        "ja",
        *extra,
    ]


def test_synthesize_cli_feeds_per_sample_speaker_embeddings(aqm, tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    manifest = _two_sample_manifest(tmp_path)
    embedding_dir = tmp_path / "embeddings"
    embedding_dir.mkdir()
    own = np.arange(4, dtype=np.float32)
    shared = np.full(4, 0.5, dtype=np.float32)
    np.save(embedding_dir / "ja-001.npy", own)
    np.save(tmp_path / "shared.npy", shared)
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "piper_plus",
        types.SimpleNamespace(PiperVoice=_embedding_voice(calls)),
    )
    argv = _synthesize_argv(
        manifest,
        tmp_path,
        "--speaker-embedding-dir",
        str(embedding_dir),
        "--speaker-embedding",
        str(tmp_path / "shared.npy"),
    )
    args = aqm.build_parser().parse_args(argv)
    assert args.func(args) == 0
    fed = {text: kwargs["speaker_embedding"] for text, kwargs in calls}
    assert np.array_equal(fed["こんにちは"], own)
    assert np.array_equal(fed["ありがとう"], shared)
    metadata = json.loads(
        (tmp_path / "out" / "synthesis.json").read_text(encoding="utf-8")
    )
    records = {r["id"]: r for r in metadata["samples"]}
    assert records["ja-001"]["speaker_embedding"] == {
        "source": "speaker_embedding_dir",
        "path": str(embedding_dir / "ja-001.npy"),
        "sha256": aqm.sha256_file(embedding_dir / "ja-001.npy"),
    }
    assert records["ja-002"]["speaker_embedding"]["source"] == "speaker_embedding"
    assert records["ja-002"]["speaker_embedding"]["sha256"] == aqm.sha256_file(
        tmp_path / "shared.npy"
    )


def test_synthesize_cli_without_embedding_options_is_unchanged(
    aqm, tmp_path, monkeypatch
):
    manifest = _two_sample_manifest(tmp_path)
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "piper_plus",
        types.SimpleNamespace(PiperVoice=_embedding_voice(calls)),
    )
    args = aqm.build_parser().parse_args(_synthesize_argv(manifest, tmp_path))
    assert args.func(args) == 0
    assert all("speaker_embedding" not in kwargs for _, kwargs in calls)
    metadata = json.loads(
        (tmp_path / "out" / "synthesis.json").read_text(encoding="utf-8")
    )
    assert all("speaker_embedding" not in r for r in metadata["samples"])


def test_synthesize_cli_refuses_a_sample_without_an_embedding(
    aqm, tmp_path, monkeypatch
):
    np = pytest.importorskip("numpy")
    manifest = _two_sample_manifest(tmp_path)
    embedding_dir = tmp_path / "embeddings"
    embedding_dir.mkdir()
    np.save(embedding_dir / "ja-001.npy", np.zeros(4, dtype=np.float32))

    class Boom:
        def __getattr__(self, name):
            raise AssertionError("the voice must not load before the check")

    monkeypatch.setitem(sys.modules, "piper_plus", Boom())
    argv = _synthesize_argv(
        manifest, tmp_path, "--speaker-embedding-dir", str(embedding_dir)
    )
    args = aqm.build_parser().parse_args(argv)
    with pytest.raises(ValueError, match="ja-002"):
        args.func(args)


def test_synthesize_cli_refuses_embeddings_for_a_model_without_the_input(
    aqm, tmp_path, monkeypatch
):
    np = pytest.importorskip("numpy")
    manifest = _two_sample_manifest(tmp_path)
    np.save(tmp_path / "shared.npy", np.zeros(4, dtype=np.float32))
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "piper_plus",
        types.SimpleNamespace(
            PiperVoice=_embedding_voice(calls, input_names=("input", "sid"))
        ),
    )
    argv = _synthesize_argv(
        manifest, tmp_path, "--speaker-embedding", str(tmp_path / "shared.npy")
    )
    args = aqm.build_parser().parse_args(argv)
    with pytest.raises(ValueError, match="speaker_embedding"):
        args.func(args)
    assert calls == []


def test_compare_models_skips_only_the_model_and_config_sha(aqm):
    current = {"provenance": _synthesis_provenance()}
    baseline = {"provenance": _synthesis_provenance("model-b", "config-b")}
    with pytest.raises(ValueError, match=r"synthesis\.model\.sha256"):
        aqm.validate_comparison_provenance(current, baseline)
    aqm.validate_comparison_provenance(current, baseline, compare_models=True)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            lambda p: p["synthesis"]["deterministic_inference"].update(
                noise_scale=0.667
            ),
            "deterministic_inference",
        ),
        (lambda p: p["synthesis"].update(manifest_sha256="other"), "manifest"),
        (lambda p: p.update(manifest_sha256="other"), "manifest_sha256"),
        (lambda p: p["synthesis"].update(mode="mas_aligned_prior"), "mode"),
        (
            lambda p: p.update(whisper_cpp={"model_sha256": "w-b"}),
            r"whisper_cpp\.model_sha256",
        ),
    ],
)
def test_compare_models_still_requires_the_same_evaluation_conditions(
    aqm, change, match
):
    current_prov = _synthesis_provenance()
    current_prov["whisper_cpp"] = {"model_sha256": "w-a"}
    baseline_prov = _synthesis_provenance("model-b", "config-b")
    baseline_prov["whisper_cpp"] = {"model_sha256": "w-a"}
    change(baseline_prov)
    with pytest.raises(ValueError, match=match):
        aqm.validate_comparison_provenance(
            {"provenance": current_prov},
            {"provenance": baseline_prov},
            compare_models=True,
        )


def test_compare_models_requires_synthesis_provenance_on_both_sides(aqm):
    baseline_prov = _synthesis_provenance("model-b")
    del baseline_prov["synthesis"]
    with pytest.raises(ValueError, match="synthesis provenance"):
        aqm.validate_comparison_provenance(
            {"provenance": _synthesis_provenance()},
            {"provenance": baseline_prov},
            compare_models=True,
        )


def _with_embedding(provenance, sample_id, sha):
    provenance["synthesis"]["samples"] = [
        {"id": sample_id, "speaker_embedding": {"sha256": sha, "path": "x.npy"}}
    ]
    return provenance


@pytest.mark.parametrize("compare_models", [False, True])
def test_provenance_rejects_a_different_speaker_embedding(aqm, compare_models):
    model_b = "model-b" if compare_models else "model-a"
    current = {"provenance": _with_embedding(_synthesis_provenance(), "ja-001", "e1")}
    baseline = {
        "provenance": _with_embedding(_synthesis_provenance(model_b), "ja-001", "e2")
    }
    with pytest.raises(ValueError, match="speaker_embedding.*ja-001"):
        aqm.validate_comparison_provenance(
            current, baseline, compare_models=compare_models
        )
    baseline["provenance"]["synthesis"]["samples"][0]["speaker_embedding"]["path"] = (
        "elsewhere.npy"
    )
    baseline["provenance"]["synthesis"]["samples"][0]["speaker_embedding"]["sha256"] = (
        "e1"
    )
    aqm.validate_comparison_provenance(current, baseline, compare_models=compare_models)


def test_diff_cli_compare_models(aqm, tmp_path):
    rows = [_v2_row("en-001", "en", wer=0.0)]
    argv = _write_diff_inputs(
        tmp_path,
        {"schema_version": 2, "provenance": _synthesis_provenance(), "samples": rows},
        {
            "schema_version": 2,
            "provenance": _synthesis_provenance("model-b", "config-b"),
            "samples": rows,
        },
    )
    with pytest.raises(ValueError, match=r"synthesis\.model\.sha256"):
        aqm.main(argv)
    assert aqm.main([*argv, "--compare-models"]) == 0
    markdown = (tmp_path / "diff.md").read_text(encoding="utf-8")
    assert "model-b" in markdown and "model-a" in markdown


def test_language_report_compare_models_keeps_other_mismatches(aqm):
    baseline = _report_doc(_six_report_rows())
    candidate = _report_doc(_six_report_rows(), model_sha="model-b")
    candidate["provenance"]["synthesis"]["config"]["sha256"] = "config-b"
    report = aqm.build_language_report(candidate, baseline, compare_models=True)
    assert report["input_mismatch"] == []
    assert report["model_comparison"] == {
        "baseline": {"model_sha256": "model-a", "config_sha256": "config-a"},
        "candidate": {"model_sha256": "model-b", "config_sha256": "config-b"},
    }
    other = _report_doc(_six_report_rows(), manifest_sha="m2", model_sha="model-b")
    fields = {
        m["field"]
        for m in aqm.build_language_report(other, baseline, compare_models=True)[
            "input_mismatch"
        ]
    }
    assert "manifest_sha256" in fields
    assert "synthesis.model.sha256" not in fields
    # Without the flag the report keeps its existing shape.
    assert "model_comparison" not in aqm.build_language_report(candidate, baseline)


def _language_report_argv(tmp_path, candidate, baseline, *extra):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(baseline))
    candidate_path.write_text(json.dumps(candidate))
    return [
        "language-report",
        "--metrics",
        str(candidate_path),
        "--baseline",
        str(baseline_path),
        "--output-json",
        str(tmp_path / "r.json"),
        "--output-md",
        str(tmp_path / "r.md"),
        *extra,
    ]


def test_language_report_cli_compare_models(aqm, tmp_path):
    argv = _language_report_argv(
        tmp_path,
        _report_doc(_six_report_rows(), model_sha="model-b"),
        _report_doc(_six_report_rows()),
    )
    assert aqm.main(argv) == 2
    assert aqm.main([*argv, "--compare-models"]) == 0
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert "--compare-models" in data["argv"]
    assert data["input_mismatch"] == []


def test_wilcoxon_signed_rank_exact_without_ties(aqm):
    # scipy.stats.wilcoxon([1, 2, 3, -4, 5]) -> p = 0.4375 (W- = 4 of 32).
    assert aqm.wilcoxon_signed_rank([1, 2, 3, -4, 5]) == pytest.approx(0.4375)
    assert aqm.wilcoxon_signed_rank([1, 2, 3, 4, 5]) == pytest.approx(0.0625)
    assert aqm.wilcoxon_signed_rank([-1, -2, -3, -4, -5]) == pytest.approx(0.0625)


def test_wilcoxon_signed_rank_ties_zeros_and_large_n(aqm):
    # Mid-ranks 1.5 1.5 3 5 5 5; W- = 3 -> 10 of 64 sign assignments
    # (scipy.stats.wilcoxon default: 0.15625). Zeros are dropped.
    assert aqm.wilcoxon_signed_rank([1, 1, -2, 3, 3, 3]) == pytest.approx(0.15625)
    assert aqm.wilcoxon_signed_rank([0, 1, 1, -2, 3, 3, 3]) == pytest.approx(0.15625)
    assert aqm.wilcoxon_signed_rank([0.0, 0.0]) == 1.0
    assert aqm.wilcoxon_signed_rank([]) is None
    # n > 50: normal approximation with the tie correction, no continuity
    # correction (scipy method="approx").
    big = [1, 1, -2, 3, 3, 3] * 10
    w_plus = sum(r for r, d in zip(_midranks([abs(x) for x in big]), big) if d > 0)
    n = len(big)
    ties = [20, 10, 30]  # |d| = 1 (20 times), 2 (10), 3 (30)
    var = n * (n + 1) * (2 * n + 1) / 24 - sum(t**3 - t for t in ties) / 48
    z = (w_plus - n * (n + 1) / 4) / math.sqrt(var)
    assert aqm.wilcoxon_signed_rank(big) == pytest.approx(
        math.erfc(abs(z) / math.sqrt(2))
    )


def _midranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def test_holm_adjust(aqm):
    assert aqm.holm_adjust([0.01, 0.04, 0.03, 0.5]) == pytest.approx(
        [0.04, 0.09, 0.09, 0.5]
    )
    assert aqm.holm_adjust([0.6, 0.6]) == pytest.approx([1.0, 1.0])
    assert aqm.holm_adjust([]) == []


def test_percentile_matches_linear_interpolation(aqm):
    # numpy.percentile([1, 2, 3, 4], [2.5, 97.5]) -> 1.075, 3.925
    assert aqm._percentile([1.0, 2.0, 3.0, 4.0], 0.025) == pytest.approx(1.075)
    assert aqm._percentile([1.0, 2.0, 3.0, 4.0], 0.975) == pytest.approx(3.925)


def test_paired_bootstrap_ci(aqm):
    low, high = aqm.paired_bootstrap_ci([0.1, 0.1, 0.1], resamples=200, seed=1)
    assert low == pytest.approx(0.1) and high == pytest.approx(0.1)
    # Two pairs: a resampled mean is 0 (1/4), 0.5 (1/2) or 1 (1/4).
    assert aqm.paired_bootstrap_ci([0.0, 1.0], resamples=2000, seed=1234) == (
        0.0,
        1.0,
    )
    values = [0.3, -0.1, 0.4, 0.0, 0.2, 0.25, -0.05]
    first = aqm.paired_bootstrap_ci(values, resamples=500, seed=7)
    assert first == aqm.paired_bootstrap_ci(values, resamples=500, seed=7)
    assert first[0] < sum(values) / len(values) < first[1]
    assert aqm.paired_bootstrap_ci([], resamples=10, seed=1) == (None, None)


def test_paired_statistics_per_language_and_metric(aqm):
    baseline = _report_doc(_six_report_rows())
    rows = _six_report_rows(**{"ja-1": 0.5, "ja-2": 0.3, "fr-1": 0.2})
    rows[8]["asr"] = {"status": "asr_failed", "cer": None, "wer": None}  # fr-001
    rows[8]["metrics"]["wer"] = None
    candidate = _report_doc(rows)
    paired = aqm.build_paired_statistics(
        candidate, baseline, metrics=["cer", "wer"], resamples=2000, seed=1234
    )
    assert paired["method"]["resamples"] == 2000
    assert paired["method"]["seed"] == 1234
    assert paired["family_size"] == 6
    ja = paired["languages"]["ja"]["cer"]
    assert ja["n_pairs"] == 2
    assert ja["unpaired"] == 0
    assert ja["mean_difference"] == pytest.approx(0.4)
    assert ja["ci95"] == pytest.approx([0.3, 0.5])
    assert ja["p_value"] == pytest.approx(0.5)
    assert ja["p_holm"] == pytest.approx(1.0)
    fr = paired["languages"]["fr"]["wer"]
    assert fr["n_pairs"] == 1
    assert fr["unpaired"] == 1
    assert fr["mean_difference"] == 0.0
    en = paired["languages"]["en"]["wer"]
    assert en["p_value"] == 1.0
    assert "cer" not in paired["languages"]["en"]


def test_language_report_cli_paired_stats(aqm, tmp_path):
    argv = _language_report_argv(
        tmp_path,
        _report_doc(_six_report_rows(**{"ja-1": 0.5, "ja-2": 0.3})),
        _report_doc(_six_report_rows()),
    )
    assert aqm.main(argv) == 0
    plain = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert "paired" not in plain["comparison"]
    assert (
        aqm.main(
            [
                *argv,
                "--paired-stats",
                "--paired-metrics",
                "cer,wer",
                "--bootstrap-resamples",
                "300",
                "--bootstrap-seed",
                "5",
            ]
        )
        == 0
    )
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    paired = data["comparison"]["paired"]
    assert paired["method"]["resamples"] == 300
    assert paired["method"]["seed"] == 5
    assert paired["languages"]["ja"]["cer"]["n_pairs"] == 2
    markdown = (tmp_path / "r.md").read_text(encoding="utf-8")
    assert "Paired differences" in markdown
    assert "Holm" in markdown


def test_paired_stats_needs_a_baseline(aqm, tmp_path):
    candidate = tmp_path / "candidate.json"
    candidate.write_text(json.dumps(_report_doc(_six_report_rows())))
    with pytest.raises(SystemExit):
        aqm.main(
            [
                "language-report",
                "--metrics",
                str(candidate),
                "--output-json",
                str(tmp_path / "r.json"),
                "--paired-stats",
            ]
        )


def _asr_doc(rows):
    return {"schema_version": 2, "samples": rows}


def test_asr_policy_default_changes_nothing(aqm):
    row = _v2_row("en-001", "en", wer=3.0)
    row["asr"]["transcript_raw"] = "thank you " * 30
    doc = _asr_doc([row])
    before = json.loads(json.dumps(doc))
    assert aqm.apply_asr_policy(doc) == before
    assert doc == before


def test_asr_policy_caps_the_error_rate(aqm):
    doc = _asr_doc(
        [
            _v2_row("en-001", "en", wer=3.0),
            _v2_row("ja-001", "ja", cer=1.5),
            _v2_row("en-002", "en", wer=0.4),
        ]
    )
    capped = aqm.apply_asr_policy(doc, cap_error=1.0)
    en, ja, en2 = capped["samples"]
    assert en["asr"]["wer"] == 1.0
    assert en["metrics"]["wer"] == 1.0
    assert en["asr"]["error_rate_uncapped"] == 3.0
    assert ja["asr"]["cer"] == 1.0
    assert en2["asr"]["wer"] == 0.4
    assert "error_rate_uncapped" not in en2["asr"]
    # The input document is not modified.
    assert doc["samples"][0]["asr"]["wer"] == 3.0


def test_asr_policy_marks_a_hallucination_as_missing(aqm):
    looping = _v2_row("en-001", "en", wer=4.0)
    looping["asr"]["transcript_raw"] = "thank you " * 30
    normal = _v2_row("en-002", "en", wer=0.2)
    normal["asr"]["transcript_raw"] = "the cat sat on the mat"
    result = aqm.apply_asr_policy(
        _asr_doc([looping, normal]), hallucination_compression_ratio=2.4
    )
    looped, kept = result["samples"]
    assert looped["asr"]["status"] == "hallucination"
    assert looped["asr"]["wer"] is None
    assert looped["metrics"]["wer"] is None
    assert looped["asr"]["compression_ratio"] > 2.4
    assert kept["asr"]["status"] == "recognized"
    assert kept["asr"]["wer"] == 0.2
    assert aqm._classify_value(looped, "wer") == ("missing", "hallucination")


def test_asr_compression_ratio(aqm):
    assert aqm.asr_compression_ratio("") is None
    assert aqm.asr_compression_ratio("ああ" * 50) == pytest.approx(20.0)
    assert aqm.asr_compression_ratio("the cat sat on the mat") < 1.0


def test_diff_cli_cap_error(aqm, tmp_path):
    argv = _write_diff_inputs(
        tmp_path,
        {"schema_version": 2, "samples": [_v2_row("en-001", "en", wer=3.0)]},
        {
            **_v2_baseline([_v2_row("en-001", "en", wer=0.0)]),
            "schema_version": 2,
        },
    )
    assert aqm.main(argv) == 0
    assert "+3.000" in (tmp_path / "diff.md").read_text(encoding="utf-8")
    assert aqm.main([*argv, "--cap-error", "1.0"]) == 0
    markdown = (tmp_path / "diff.md").read_text(encoding="utf-8")
    assert "+1.000" in markdown
    assert "cap-error 1.0" in markdown


def test_language_report_cli_asr_policy(aqm, tmp_path):
    rows = _six_report_rows()
    rows[2]["asr"]["transcript_raw"] = "thank you " * 30  # en-001
    rows[2]["asr"]["wer"] = 5.0
    rows[2]["metrics"]["wer"] = 5.0
    argv = _language_report_argv(
        tmp_path, _report_doc(rows), _report_doc(_six_report_rows())
    )
    assert aqm.main(argv) == 0
    plain = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert "asr_policy" not in plain
    assert plain["languages"]["en"]["metrics"]["wer"]["mean"] == pytest.approx(2.5)
    assert (
        aqm.main(
            [*argv, "--cap-error", "1.0", "--hallucination-compression-ratio", "2.4"]
        )
        == 0
    )
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert data["asr_policy"] == {
        "cap_error": 1.0,
        "hallucination_compression_ratio": 2.4,
    }
    wer = data["languages"]["en"]["metrics"]["wer"]
    assert wer["n"] == 1
    assert wer["missing"] == 1
    assert data["languages"]["en"]["missing_reasons"]["wer"] == {"hallucination": 1}


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_asr_policy_rejects_non_positive_values(aqm, tmp_path, value):
    argv = _write_diff_inputs(
        tmp_path,
        {"schema_version": 2, "samples": [_v2_row("en-001", "en", wer=0.0)]},
        _v2_baseline([_v2_row("en-001", "en", wer=0.0)]),
    )
    with pytest.raises(SystemExit):
        aqm.main([*argv, "--cap-error", value])
