"""Unit tests for scripts/audio_quality_metrics.py (M2.1).

These exercise the pure-Python diff / rendering / Bencher-JSON path; the
PESQ / STOI / UTMOS / Whisper integration runs only inside the CI workflow.
"""

from __future__ import annotations

import importlib.util
import json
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
    assert len(samples) == 30  # 6 languages × 5 categories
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
    assert len(data["samples"]) == 30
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
