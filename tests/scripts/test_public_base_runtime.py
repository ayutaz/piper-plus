"""The evidence collector must reject missing engines, wrong weights and silence."""

import array
import copy
import hashlib
import io
import json
import urllib.error
import wave

import pytest

from scripts import public_base_runtime as runtime


def make_report(engine):
    cases = [
        {"key": key, "sha256": "reference" if key == "ja-1" else key}
        for key, _, _ in runtime.TEXTS
    ]
    cases += [
        {"key": "ja-conditioning-repeat", "sha256": "reference"},
        {"key": "ja-conditioning-negative", "sha256": "negative"},
    ]
    return {
        "runtime": engine,
        "base_revision": runtime.BASE_REVISION,
        "model_sha256": runtime.FILES["base.onnx"],
        "reference_sha256": runtime.REFERENCE_SHA256,
        "embedding_dimension": 192,
        "conditioning_changes_audio": True,
        "provider": "ORT Web WASM" if engine == "wasm" else "native CPU",
        "cases": cases,
    }


def reports(tmp_path, records):
    root = tmp_path / "reports"
    root.mkdir()
    for index, record in enumerate(records):
        folder = root / str(index)
        folder.mkdir()
        (folder / "report.json").write_text(json.dumps(record), encoding="utf-8")
    return root


def test_summary_requires_all_six_engines(tmp_path):
    root = reports(tmp_path, [make_report(engine) for engine in runtime.RUNTIMES[:-1]])
    with pytest.raises(ValueError, match="Missing runtime"):
        runtime.summarize(root, tmp_path / "summary.json")
    assert not (tmp_path / "summary.json").exists()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("base_revision", "legacy", "Wrong model"),
        ("model_sha256", "different", "Wrong model"),
        ("reference_sha256", "private-ref", "Wrong reference"),
        ("embedding_dimension", 256, "conditioning evidence"),
        ("conditioning_changes_audio", False, "conditioning evidence"),
        ("provider", "onnxruntime-node", "WASM provider"),
    ],
)
def test_summary_rejects_wrong_evidence(tmp_path, field, value, message):
    records = [make_report(engine) for engine in runtime.RUNTIMES]
    records[-1][field] = value
    with pytest.raises(ValueError, match=message):
        runtime.summarize(reports(tmp_path, records), tmp_path / "summary.json")


def test_summary_rejects_skipped_language(tmp_path):
    record = make_report("python")
    record["cases"].pop(5)
    with pytest.raises(ValueError, match="Missing cases"):
        runtime.summarize(reports(tmp_path, [record]), tmp_path / "summary.json")


def test_summary_rejects_stochastic_or_ignored_conditioning(tmp_path):
    records = [make_report(engine) for engine in runtime.RUNTIMES]
    records[-1]["cases"][-2]["sha256"] = "not-repeatable"
    with pytest.raises(ValueError, match="Non-repeatable"):
        runtime.summarize(reports(tmp_path, records), tmp_path / "summary.json")


def test_all_engines_are_required_without_claiming_quality(tmp_path):
    records = [make_report(engine) for engine in runtime.RUNTIMES]
    output = tmp_path / "summary.json"
    runtime.summarize(reports(tmp_path, records), output)
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert set(summary["runtimes"]) == set(runtime.RUNTIMES)
    assert summary["quality_approval"] is False


def test_duplicate_engine_rejected(tmp_path):
    record = make_report("python")
    with pytest.raises(ValueError, match="duplicate"):
        runtime.summarize(
            reports(tmp_path, [record, copy.deepcopy(record)]),
            tmp_path / "summary.json",
        )


def write_wav(path, samples, rate=22050):
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(array.array("h", samples).tobytes())


def test_silent_or_short_wav_cannot_count_as_success(tmp_path):
    wav = tmp_path / "silent.wav"
    write_wav(wav, [0] * 3000)
    with pytest.raises(ValueError, match="Silent"):
        runtime.inspect_wav(wav, 22050)
    write_wav(wav, [1000] * 100)
    with pytest.raises(ValueError, match="short"):
        runtime.inspect_wav(wav, 22050)


@pytest.mark.parametrize(
    "samples",
    [
        # One loud sample in silence is not speech (#1060).
        [32767] + [0] * 2999,
        # Neither is 1-LSB noise, nonzero in every sample.
        [1, -1] * 1500,
        # Audible for under 10% of the frames.
        [1000, -1000] * 100 + [0] * 2800,
    ],
    ids=["one-sample", "lsb-noise", "under-10-percent"],
)
def test_near_silent_wav_cannot_count_as_success(tmp_path, samples):
    wav = tmp_path / "near-silent.wav"
    write_wav(wav, samples)
    with pytest.raises(ValueError, match="Silent"):
        runtime.inspect_wav(wav, 22050)


def test_real_pcm_wav_statistics(tmp_path):
    wav = tmp_path / "audio.wav"
    write_wav(wav, [1000, -1000] * 1500)
    stats = runtime.inspect_wav(wav, 22050)
    assert stats["frames"] == 3000
    assert stats["rms"] == pytest.approx(1000 / 32768)
    assert stats["peak"] == pytest.approx(1000 / 32768)
    with pytest.raises(ValueError, match="sample rate"):
        runtime.inspect_wav(wav, 16000)


def test_summary_requires_exactly_the_selected_engines(tmp_path):
    # A pull request runs only the runtimes whose files changed
    # (.github/workflows/public-base-runtime.yml, docs/ci/pr-vs-dev-matrix.md).
    output = tmp_path / "summary.json"
    runtime.summarize(reports(tmp_path, [make_report("go")]), output, expected=["go"])
    assert set(json.loads(output.read_text(encoding="utf-8"))["runtimes"]) == {"go"}


def test_summary_rejects_a_missing_selected_engine(tmp_path):
    root = reports(tmp_path, [make_report("go")])
    with pytest.raises(ValueError, match="Missing runtime"):
        runtime.summarize(root, tmp_path / "summary.json", expected=["go", "cpp"])


def test_summary_rejects_an_engine_that_was_not_selected(tmp_path):
    root = reports(tmp_path, [make_report("go"), make_report("cpp")])
    with pytest.raises(ValueError, match="Unexpected"):
        runtime.summarize(root, tmp_path / "summary.json", expected=["go"])


def test_summary_rejects_an_empty_or_unknown_selection(tmp_path):
    root = reports(tmp_path, [make_report("go")])
    with pytest.raises(ValueError, match="runtimes"):
        runtime.summarize(root, tmp_path / "summary.json", expected=[])
    with pytest.raises(ValueError, match="runtimes"):
        runtime.summarize(root, tmp_path / "summary.json", expected=["go", "java"])


def test_cli_reads_the_selected_runtimes_as_json(tmp_path, monkeypatch):
    root = reports(tmp_path, [make_report("go")])
    output = tmp_path / "summary.json"
    monkeypatch.setattr(
        "sys.argv",
        ["public_base_runtime.py", "summarize", "--workspace", str(root),
         "--output", str(output), "--runtimes", '["go"]'],
    )
    runtime.main()
    assert set(json.loads(output.read_text(encoding="utf-8"))["runtimes"]) == {"go"}


# -- download(): retries with exponential backoff -----------------------------


class _Response:
    def __init__(self, body):
        self._body = io.BytesIO(body)

    def read(self, size=-1):
        return self._body.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_urlopen(monkeypatch, outcomes):
    """Each call pops one outcome: bytes are served, an exception is raised."""
    calls = []

    def urlopen(url, timeout):
        calls.append((url, timeout))
        outcome = outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return _Response(outcome)

    monkeypatch.setattr(runtime.urllib.request, "urlopen", urlopen)
    return calls


def _http_error(code):
    return urllib.error.HTTPError("https://hf.example/x", code, "err", {}, None)


def test_download_retries_transient_errors_with_backoff(tmp_path, monkeypatch):
    body = b"pinned bytes"
    calls = _fake_urlopen(
        monkeypatch,
        [urllib.error.URLError("reset"), _http_error(503), TimeoutError(), body],
    )
    sleeps = []
    target = tmp_path / "base.onnx"
    runtime.download(
        "https://hf.example/x",
        target,
        hashlib.sha256(body).hexdigest(),
        sleep=sleeps.append,
    )
    assert target.read_bytes() == body
    assert len(calls) == 4 and all(timeout == 120 for _, timeout in calls)
    assert sleeps == [5, 10, 20]
    assert not (tmp_path / "base.onnx.part").exists()


def test_download_does_not_retry_a_missing_file(tmp_path, monkeypatch):
    calls = _fake_urlopen(monkeypatch, [_http_error(404)])
    sleeps = []
    with pytest.raises(RuntimeError, match="HTTP 404") as raised:
        runtime.download(
            "https://hf.example/x", tmp_path / "f", "0" * 64, sleep=sleeps.append
        )
    assert isinstance(raised.value.__cause__, urllib.error.HTTPError)
    assert len(calls) == 1 and sleeps == []
    assert list(tmp_path.iterdir()) == []


def test_download_gives_up_after_the_last_attempt(tmp_path, monkeypatch):
    calls = _fake_urlopen(monkeypatch, [_http_error(429)] * 4)
    sleeps = []
    with pytest.raises(RuntimeError, match="after 4 attempt"):
        runtime.download(
            "https://hf.example/x", tmp_path / "f", "0" * 64, sleep=sleeps.append
        )
    assert len(calls) == runtime.DOWNLOAD_ATTEMPTS == 4
    assert sleeps == [5, 10, 20]
    assert list(tmp_path.iterdir()) == []


def test_download_does_not_retry_a_hash_mismatch(tmp_path, monkeypatch):
    calls = _fake_urlopen(monkeypatch, [b"other bytes", b"other bytes"])
    sleeps = []
    with pytest.raises(ValueError, match="Downloaded hash mismatch: f"):
        runtime.download(
            "https://hf.example/x", tmp_path / "f", "0" * 64, sleep=sleeps.append
        )
    assert len(calls) == 1 and sleeps == []
    assert list(tmp_path.iterdir()) == []


def test_wasm_runner_writes_wav_with_the_package_int16_conversion():
    """The WASM runner peak-normalizes like the other five runtimes.

    It scaled the model output by 32767 without normalizing, so its WAVs were
    up to 27 dB quieter than the native ones (zh at -42.5 dBFS RMS).
    """
    from pathlib import Path

    runner = (
        Path(__file__).resolve().parents[2]
        / "src/wasm/openjtalk-web/scripts/public-base-runtime.mjs"
    ).read_text(encoding="utf-8")
    assert 'import { floatToPcm16 } from "../src/audio-result.js";' in runner
    assert "floatToPcm16(audio)" in runner
    assert "* 32767" not in runner
