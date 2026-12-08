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


def test_synthesize_stubs_emits_zero_filled_metrics(aqm, tmp_path):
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
    assert all(v == 0.0 for v in data["samples"][0]["metrics"].values())
    bencher_payload = json.loads(bencher.read_text(encoding="utf-8"))
    assert len(bencher_payload) == 30 * 4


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
