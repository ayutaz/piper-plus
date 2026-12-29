"""The evidence collector must reject missing engines, wrong weights and silence."""

import array
import copy
import hashlib
import io
import json
import math
import subprocess
import urllib.error
import wave
from pathlib import Path

import pytest

from scripts import public_base_runtime as runtime


RATE = 22050


def tone(index, frames=None, *, freq=None, amp=8000):
    """A short PCM16 tone: case ``index`` has its own length and pitch."""
    frames = frames or 2205 + 64 * index
    freq = freq or 220 + 37 * index
    return [int(amp * math.sin(2 * math.pi * freq * n / RATE)) for n in range(frames)]


def wav_bytes(samples, rate=RATE):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(array.array("h", samples).tobytes())
    return buffer.getvalue()


def add_case(record, key, samples, *, prefix="", rate=RATE, status="ok", **extra):
    """Append a case whose WAV ``reports`` writes next to the report."""
    case = {"key": key, "status": status, **extra}
    if status == "ok":
        rel = f"{prefix}{key}/audio.wav"
        data = wav_bytes(samples, rate)
        record.setdefault("_wavs", {})[rel] = data
        case.update(
            wav=rel,
            sha256=hashlib.sha256(data).hexdigest(),
            frames=len(samples),
            sample_rate=rate,
        )
    return case


def base_keys():
    return [key for key, _, _ in runtime.TEXTS] + [
        "ja-conditioning-repeat",
        "ja-conditioning-negative",
    ]


def make_report(engine, *, public=False):
    record = {
        "runtime": engine,
        "base_revision": runtime.BASE_REVISION,
        "model_sha256": runtime.FILES["base.onnx"],
        "reference_sha256": runtime.REFERENCE_SHA256,
        "embedding_dimension": 192,
        "conditioning_changes_audio": True,
        "provider": "ORT Web WASM" if engine == "wasm" else "native CPU",
    }
    cases = []
    for index, key in enumerate(base_keys()):
        if key == "ja-conditioning-repeat":
            samples = tone(0)
        elif key == "ja-conditioning-negative":
            samples = tone(0, freq=990)
        else:
            samples = tone(index)
        cases.append(add_case(record, key, samples))
    record["cases"] = cases
    if public:
        record["public_models"] = {
            name: make_public(record, name) for name in runtime.PUBLIC_MODELS
        }
    return record


def make_public(record, name, *, overrides=None):
    """One public model's evidence; ``overrides`` maps a case key to samples."""
    spec = runtime.PUBLIC_MODELS[name]
    overrides = overrides or {}
    cases = []
    for index, case in enumerate(runtime.public_case_keys(name)):
        samples = overrides.get(case, tone(index, freq=300 + 51 * index))
        cases.append(add_case(record, case, samples, prefix=f"public/{name}/"))
    return {
        "repo": spec["repo"],
        "revision": spec["revision"],
        "model_sha256": spec["model"][1],
        "config_sha256": spec["config"][1],
        "variant": spec["variant"],
        "cases": cases,
    }


def reports(tmp_path, records):
    root = tmp_path / "reports"
    root.mkdir()
    for index, record in enumerate(records):
        folder = root / str(index)
        folder.mkdir()
        record = dict(record)
        for rel, data in record.pop("_wavs", {}).items():
            (folder / rel).parent.mkdir(parents=True, exist_ok=True)
            (folder / rel).write_bytes(data)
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
        [
            "public_base_runtime.py",
            "summarize",
            "--workspace",
            str(root),
            "--output",
            str(output),
            "--runtimes",
            '["go"]',
        ],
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


# ---------------------------------------------------------------------------
# The six runtimes are compared under the same conditions as
# runtime-parity-deep.yml: the post-inference trims of synthesize_ids_to_raw
# and no trailing sentence silence (run 50466864365: Rust / Go / C# were 4410
# frames longer, WASM 512-5632 frames longer than Python and C++).
# ---------------------------------------------------------------------------

WASM_RUNNER = (
    Path(__file__).resolve().parents[2]
    / "src/wasm/openjtalk-web/scripts/public-base-runtime.mjs"
)


@pytest.mark.parametrize("engine", [e for e in runtime.RUNTIMES if e != "wasm"])
def test_native_command_adds_no_trailing_sentence_silence(engine):
    cmd = runtime.command(engine, "piper", Path("/w"), Path("/w/out/audio.wav"))
    assert cmd.count("--sentence-silence") == 1
    assert cmd[cmd.index("--sentence-silence") + 1] == "0"


def test_wasm_runner_applies_the_post_inference_trims():
    """_synthesizeIds is PiperVoice.synthesize_ids_to_raw; _infer is the raw output."""
    text = WASM_RUNNER.read_text(encoding="utf-8")
    assert "piper._synthesizeIds(entry.phoneme_ids, entry.prosody_features, {" in text
    assert "piper._infer(" not in text


def test_summary_rejects_a_frame_count_that_differs_between_runtimes(tmp_path):
    records = [make_report(engine) for engine in runtime.RUNTIMES]
    records[2]["cases"][3]["frames"] += 4410
    with pytest.raises(ValueError, match="Frame counts differ"):
        runtime.summarize(reports(tmp_path, records), tmp_path / "summary.json")


def test_summary_rejects_a_case_without_frames(tmp_path):
    records = [make_report(engine) for engine in runtime.RUNTIMES]
    del records[0]["cases"][0]["frames"]
    with pytest.raises(ValueError, match="frames"):
        runtime.summarize(reports(tmp_path, records), tmp_path / "summary.json")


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
    up to 27 dB quieter than the native ones (zh at -42.5 dBFS RMS). The
    scale is the peak of the whole model output from ``_synthesizeIds``, taken
    before the post trim as the native runtimes do (#1084).
    """
    from pathlib import Path

    runner = (
        Path(__file__).resolve().parents[2]
        / "src/wasm/openjtalk-web/scripts/public-base-runtime.mjs"
    ).read_text(encoding="utf-8")
    assert 'import { floatToPcm16 } from "../src/audio-result.js";' in runner
    assert "peak: outputPeak } = await piper._synthesizeIds(" in runner
    assert "floatToPcm16(audio, outputPeak)" in runner
    assert "* 32767" not in runner


# ---------------------------------------------------------------------------
# Issue #1442 (R5): frames alone let a different waveform pass. summarize
# compares every runtime's WAV with the reference runtime's by
# audio_parity.compare_pair (frames, then sha256 or peak RMS + SNR), writes the
# cells as onnx-compat-results/1 for onnx_compat_report.py, and on a push to
# dev requires the pinned public models besides the base.
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]


def noisy(samples, amp=3000, seed=7):
    """The same frames with loud deterministic noise (SNR far below 60 dB)."""
    state = seed
    out = []
    for value in samples:
        state = (1103515245 * state + 12345) % 2**31
        out.append(max(-32768, min(32767, value + state % (2 * amp) - amp)))
    return out


def replace_wav(record, key, samples, prefix=""):
    """Swap one case's WAV for ``samples`` and keep its report entry honest."""
    rel = f"{prefix}{key}/audio.wav"
    data = wav_bytes(samples)
    record["_wavs"][rel] = data
    cases = (
        record["cases"]
        if not prefix
        else record["public_models"][prefix.split("/")[1]]["cases"]
    )
    for case in cases:
        if case["key"] == key:
            case["sha256"] = hashlib.sha256(data).hexdigest()
            case["frames"] = len(samples)


def results_of(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    return data, {(r["model"], r["runtime"], r["check"]): r for r in data["results"]}


def test_summary_rejects_a_different_waveform_with_the_same_frames(tmp_path):
    records = [make_report(engine) for engine in runtime.RUNTIMES]
    replace_wav(records[3], "zh", noisy(tone(4)))
    results = tmp_path / "results.json"
    with pytest.raises(ValueError, match="SNR"):
        runtime.summarize(
            reports(tmp_path, records), tmp_path / "summary.json", results=results
        )
    assert not (tmp_path / "summary.json").exists()
    _, cells = results_of(results)
    engine = records[3]["runtime"]
    assert cells[("public/zs-v1-base", engine, "fixed_ids")]["result"] == "fail"
    assert "zh" in cells[("public/zs-v1-base", engine, "fixed_ids")]["detail"]
    assert cells[("public/zs-v1-base", "python", "fixed_ids")]["result"] == "pass"


def test_summary_rejects_a_wav_that_does_not_match_its_report(tmp_path):
    records = [make_report(engine) for engine in runtime.RUNTIMES]
    records[1]["_wavs"]["en/audio.wav"] = wav_bytes(tone(3, freq=500))
    with pytest.raises(ValueError, match="does not match its report"):
        runtime.summarize(reports(tmp_path, records), tmp_path / "summary.json")


def test_summary_writes_onnx_compat_results_for_the_base(tmp_path):
    records = [make_report(engine) for engine in runtime.RUNTIMES]
    results = tmp_path / "results.json"
    runtime.summarize(
        reports(tmp_path, records), tmp_path / "summary.json", results=results
    )
    data, cells = results_of(results)
    assert data["schema"] == "onnx-compat-results/1"
    assert data["producer"] == "public-base-runtime:summarize"
    assert data["runtimes_ran"] == list(runtime.RUNTIMES)
    assert data["models"] == {
        "public/zs-v1-base": {
            "sha256": runtime.FILES["base.onnx"],
            "revision": runtime.BASE_REVISION,
        }
    }
    for engine in runtime.RUNTIMES:
        for check in ("load", "fixed_ids", "sensitivity:speaker_embedding"):
            assert cells[("public/zs-v1-base", engine, check)]["result"] == "pass"
    # Only the base on a pull request: no public-model cells are claimed.
    assert {model for model, _, _ in cells} == {"public/zs-v1-base"}
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["quality_approval"] is False
    pairs = [p for p in summary["pairs"] if p["case"] == "ja-1"]
    assert {p["b"] for p in pairs} == set(runtime.RUNTIMES) - {"python"}
    assert all(p["a"] == "python" and p["passed"] for p in pairs)
    assert all(p["sha256_equal"] for p in pairs)


def test_an_embedding_that_changes_nothing_is_insensitive(tmp_path):
    records = [make_report(engine) for engine in runtime.RUNTIMES]
    # Same frames, a few LSB apart: the sha256 differs, the sound does not.
    almost = [x + (1 if n % 50 == 0 else 0) for n, x in enumerate(tone(0))]
    replace_wav(records[0], "ja-conditioning-negative", almost)
    results = tmp_path / "results.json"
    with pytest.raises(ValueError, match="speaker_embedding"):
        runtime.summarize(
            reports(tmp_path, records), tmp_path / "summary.json", results=results
        )
    _, cells = results_of(results)
    cell = cells[("public/zs-v1-base", "python", "sensitivity:speaker_embedding")]
    assert cell["result"] == "insensitive"


def test_a_single_runtime_claims_no_cross_runtime_cell(tmp_path):
    results = tmp_path / "results.json"
    runtime.summarize(
        reports(tmp_path, [make_report("go")]),
        tmp_path / "summary.json",
        expected=["go"],
        results=results,
    )
    data, cells = results_of(results)
    assert data["runtimes_ran"] == ["go"]
    assert ("public/zs-v1-base", "go", "fixed_ids") not in cells
    assert cells[("public/zs-v1-base", "go", "load")]["result"] == "pass"


def test_reference_is_python_and_falls_back_in_contract_order(tmp_path):
    results = tmp_path / "results.json"
    runtime.summarize(
        reports(tmp_path, [make_report("cpp"), make_report("csharp")]),
        tmp_path / "summary.json",
        expected=["cpp", "csharp"],
        results=results,
    )
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert {p["a"] for p in summary["pairs"]} == {"csharp"}


def test_public_models_are_pinned_to_a_revision_and_hashes():
    import tomllib

    manifest = tomllib.loads(
        (ROOT / "docs/spec/model-sha256-manifest.toml").read_text(encoding="utf-8")
    )
    pinned = {
        (m.get("hf_mirror_repo"), m.get("hf_revision"), a["filename"]): a["sha256"]
        for m in manifest["models"]
        for a in m.get("artifacts", [])
    }
    signature = tomllib.loads(
        (ROOT / "docs/spec/onnx-io-signature.toml").read_text(encoding="utf-8")
    )
    variants = {v["name"]: v for v in signature["variants"]}
    assert set(runtime.PUBLIC_MODELS) == {
        "tsukuyomi-zs-v1",
        "tsukuyomi-6lang-v2-fp16",
        "amy-low",
        "semaine",
    }
    for name, spec in runtime.PUBLIC_MODELS.items():
        assert len(spec["revision"]) == 40 and int(spec["revision"], 16) >= 0, name
        for path, sha in (spec["model"], spec["config"]):
            assert len(sha) == 64 and int(sha, 16) >= 0, (name, path)
            assert spec["revision"] not in path
        assert spec["variant"] in variants, name
        if spec["repo"].startswith("ayousanz/"):
            # The same bytes as the manifest pins (scripts/check_sha256_copies.py).
            for path, sha in (spec["model"], spec["config"]):
                assert pinned.get((spec["repo"], spec["revision"], path)) == sha, path
        else:
            # The upstream file the signature spec compared by hand.
            checked = " ".join(variants[spec["variant"]].get("checked", []))
            assert spec["model"][0] in checked and spec["model"][1] in checked


def test_upstream_ids_use_the_padded_layout_and_reject_unknown_phonemes():
    id_map = {"_": [0], "^": [1], "$": [2], " ": [3], "h": [20], "ə": [59]}
    assert runtime.upstream_ids(id_map, "hə h") == [1, 0, 20, 0, 59, 0, 3, 0, 20, 0, 2]
    with pytest.raises(ValueError, match="not in phoneme_id_map"):
        runtime.upstream_ids(id_map, "hx")


def test_derived_config_drops_only_the_espeak_phoneme_type():
    """phoneme_type "espeak" fails the load in every runtime (#1082); IDs are given."""
    config = {"phoneme_type": "espeak", "num_speakers": 4, "audio": {}}
    derived = runtime.derive_config(config)
    assert "phoneme_type" not in derived and derived["num_speakers"] == 4
    assert config["phoneme_type"] == "espeak"
    plain = {"num_speakers": 1}
    assert runtime.derive_config(plain) == plain


def test_public_model_cases_cover_six_languages_and_two_speakers():
    for name in ("tsukuyomi-zs-v1", "tsukuyomi-6lang-v2-fp16"):
        assert runtime.public_case_keys(name) == ["ja", "en", "zh", "es", "fr", "pt"]
    assert runtime.public_case_keys("amy-low") == ["en"]
    assert runtime.public_case_keys("semaine") == ["sid-0", "sid-1"]


def _all_public(tmp_path, mutate=None):
    records = [make_report(engine, public=True) for engine in runtime.RUNTIMES]
    if mutate:
        mutate(records)
    results = tmp_path / "results.json"
    return records, results, reports(tmp_path, records)


def test_push_requires_and_passes_every_public_model(tmp_path):
    _, results, root = _all_public(tmp_path)
    runtime.summarize(
        root, tmp_path / "summary.json", public_models=True, results=results
    )
    data, cells = results_of(results)
    assert set(data["models"]) == {"public/zs-v1-base"} | {
        f"public/{name}" for name in runtime.PUBLIC_MODELS
    }
    assert data["models"]["public/amy-low"] == {
        "sha256": runtime.PUBLIC_MODELS["amy-low"]["model"][1],
        "revision": runtime.PUBLIC_MODELS["amy-low"]["revision"],
    }
    expected = {
        "tsukuyomi-zs-v1": ["load", "fixed_ids"],
        "tsukuyomi-6lang-v2-fp16": ["load", "fixed_ids"],
        "amy-low": ["load", "fixed_ids"],
        "semaine": ["load", "fixed_ids", "speaker", "sensitivity:sid"],
    }
    for name, checks in expected.items():
        for engine in runtime.RUNTIMES:
            for check in checks:
                cell = cells[(f"public/{name}", engine, check)]
                assert cell["result"] == "pass", (name, engine, check, cell)


def test_push_fails_when_a_runtime_has_no_public_model_evidence(tmp_path):
    def drop(records):
        del records[4]["public_models"]

    _, results, root = _all_public(tmp_path, drop)
    with pytest.raises(ValueError, match="public model"):
        runtime.summarize(
            root, tmp_path / "summary.json", public_models=True, results=results
        )
    assert results.exists()


def test_push_fails_when_a_public_model_is_missing_from_a_report(tmp_path):
    def drop(records):
        del records[2]["public_models"]["amy-low"]

    _, _, root = _all_public(tmp_path, drop)
    with pytest.raises(ValueError, match="amy-low"):
        runtime.summarize(root, tmp_path / "summary.json", public_models=True)


def test_public_model_with_the_wrong_pin_is_rejected(tmp_path):
    def repin(records):
        records[0]["public_models"]["semaine"]["model_sha256"] = "0" * 64

    _, _, root = _all_public(tmp_path, repin)
    with pytest.raises(ValueError, match="Wrong model: semaine"):
        runtime.summarize(root, tmp_path / "summary.json", public_models=True)


def test_a_failed_public_case_is_a_fail_cell_not_a_crash(tmp_path):
    def fail(records):
        cases = records[5]["public_models"]["tsukuyomi-6lang-v2-fp16"]["cases"]
        cases[2] = {"key": "zh", "status": "failed", "reason": "exit 1"}
        records[5]["_wavs"].pop("public/tsukuyomi-6lang-v2-fp16/zh/audio.wav")

    records, results, root = _all_public(tmp_path, fail)
    with pytest.raises(ValueError, match="tsukuyomi-6lang-v2-fp16"):
        runtime.summarize(
            root, tmp_path / "summary.json", public_models=True, results=results
        )
    _, cells = results_of(results)
    engine = records[5]["runtime"]
    model = "public/tsukuyomi-6lang-v2-fp16"
    assert cells[(model, engine, "load")]["result"] == "fail"
    assert cells[(model, engine, "fixed_ids")]["result"] == "fail"
    assert cells[(model, "python", "fixed_ids")]["result"] == "pass"
    # The other models still get their verdict.
    assert cells[("public/amy-low", engine, "fixed_ids")]["result"] == "pass"


def test_a_low_snr_public_case_fails_its_cell(tmp_path):
    def degrade(records):
        replace_wav(
            records[1], "en", noisy(tone(0, freq=300)), prefix="public/amy-low/"
        )

    records, results, root = _all_public(tmp_path, degrade)
    with pytest.raises(ValueError, match="amy-low"):
        runtime.summarize(
            root, tmp_path / "summary.json", public_models=True, results=results
        )
    _, cells = results_of(results)
    cell = cells[("public/amy-low", records[1]["runtime"], "fixed_ids")]
    assert cell["result"] == "fail" and "SNR" in cell["detail"]


def test_a_skipped_public_case_claims_no_cell(tmp_path):
    """WASM has no speaker_id in its synthesis API (feature-matrix speaker_select gap)."""

    def skip(records):
        cases = records[5]["public_models"]["semaine"]["cases"]
        cases[1] = {"key": "sid-1", "status": "skipped", "reason": "speaker_select gap"}
        records[5]["_wavs"].pop("public/semaine/sid-1/audio.wav")

    records, results, root = _all_public(tmp_path, skip)
    assert records[5]["runtime"] == "wasm"
    runtime.summarize(
        root, tmp_path / "summary.json", public_models=True, results=results
    )
    _, cells = results_of(results)
    assert ("public/semaine", "wasm", "speaker") not in cells
    assert ("public/semaine", "wasm", "sensitivity:sid") not in cells
    assert cells[("public/semaine", "wasm", "load")]["result"] == "pass"
    assert cells[("public/semaine", "wasm", "fixed_ids")]["result"] == "pass"


def test_semaine_speakers_that_sound_the_same_are_insensitive(tmp_path):
    def same(records):
        record = records[0]
        first = record["_wavs"]["public/semaine/sid-0/audio.wav"]
        record["_wavs"]["public/semaine/sid-1/audio.wav"] = first
        case = record["public_models"]["semaine"]["cases"][1]
        case["sha256"] = hashlib.sha256(first).hexdigest()
        case["frames"] = record["public_models"]["semaine"]["cases"][0]["frames"]

    _, results, root = _all_public(tmp_path, same)
    with pytest.raises(ValueError, match="semaine"):
        runtime.summarize(
            root, tmp_path / "summary.json", public_models=True, results=results
        )
    _, cells = results_of(results)
    assert (
        cells[("public/semaine", "python", "sensitivity:sid")]["result"]
        == "insensitive"
    )


def test_cli_passes_public_models_and_results(tmp_path, monkeypatch):
    _, results, root = _all_public(tmp_path)
    output = tmp_path / "summary.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "public_base_runtime.py",
            "summarize",
            "--workspace",
            str(root),
            "--output",
            str(output),
            "--public-models",
            "--results",
            str(results),
        ],
    )
    runtime.main()
    data, _ = results_of(results)
    assert "public/semaine" in data["models"]


def test_native_command_points_at_the_public_model(tmp_path):
    model = tmp_path / "public/amy-low/model.onnx"
    config = tmp_path / "public/amy-low/model.onnx.json"
    cmd = runtime.command(
        "rust", "piper", tmp_path, tmp_path / "o.wav", model=model, config=config
    )
    assert cmd[cmd.index("--model") + 1] == str(model)
    assert cmd[cmd.index("--config") + 1] == str(config)
    assert cmd[cmd.index("--noise-scale") + 1] == "0"


def test_run_keeps_going_after_a_public_case_fails(tmp_path, monkeypatch):
    workspace = tmp_path / "w"
    workspace.mkdir()
    (workspace / "base.onnx.json").write_text(
        json.dumps({"audio": {"sample_rate": RATE}}), encoding="utf-8"
    )
    base_cases = [
        {"key": key, "language": "ja", "phoneme_ids": [1, 2]} for key in base_keys()
    ]
    (workspace / "cases.json").write_text(json.dumps(base_cases), encoding="utf-8")
    public = workspace / "public" / "amy-low"
    public.mkdir(parents=True)
    (public / "model.onnx.json").write_text(
        json.dumps({"audio": {"sample_rate": 16000}}), encoding="utf-8"
    )
    (public / "cases.json").write_text(
        json.dumps([{"key": "en", "phoneme_ids": [1, 0, 2]}]), encoding="utf-8"
    )
    record = {
        "base_revision": runtime.BASE_REVISION,
        "public_models": {
            "amy-low": {
                "repo": "r",
                "revision": "v",
                "model_sha256": "m",
                "config_sha256": "c",
                "variant": "x",
            }
        },
    }
    monkeypatch.setattr(runtime, "verify_files", lambda _w: record)

    def fake_run(cmd, **_kwargs):
        out = Path(cmd[cmd.index("--output-file") + 1])
        if "public" in out.parts:
            return subprocess.CompletedProcess(cmd, 1, "", "boom")
        key = out.parent.name
        index = 0 if key in {"ja-1", "ja-conditioning-repeat"} else len(key)
        samples = tone(index, 3000, freq=990 if key.endswith("negative") else None)
        out.write_bytes(wav_bytes(samples))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(runtime.subprocess, "run", fake_run)
    with pytest.raises(ValueError, match="amy-low/en"):
        runtime.run(workspace, "rust", "piper")
    report = json.loads((workspace / "rust" / "report.json").read_text("utf-8"))
    assert report["cases"][0]["wav"] == "ja-1/audio.wav"
    case = report["public_models"]["amy-low"]["cases"][0]
    assert case["status"] == "failed" and "boom" in case["reason"]
    assert report["public_models"]["amy-low"]["model_sha256"] == "m"


def test_wasm_runner_records_wav_paths_and_the_public_models():
    text = WASM_RUNNER.read_text(encoding="utf-8")
    assert "wav: `${entry.key}.wav`" in text
    assert "public_models" in text
    # WASM's synthesis API cannot pick a speaker id (feature-matrix speaker_select).
    assert 'status: "skipped"' in text and "speaker_select" in text


# The reference embedding of the CI is a CAM++ input like the runtimes' and
# the training side's: kaiser_best to 16 kHz (Issue #1522; it was soxr HQ).
# Written out here, not read from piper_train, so the comparison does not
# depend on the constant under test (src/rust/piper-core/src/kaldi_fbank.rs).
KAISER_BEST = {
    "lowpass_filter_width": 64,
    "rolloff": 0.9475937167399596,
    "resampling_method": "sinc_interp_kaiser",
    "beta": 14.769656459379492,
}


def test_campplus_frontend_is_the_runtime_kaiser_best():
    frontend = runtime._load_campplus_frontend()
    assert frontend.CAMPPLUS_SAMPLE_RATE == 16000
    assert dict(frontend.KAISER_BEST) == KAISER_BEST


def _tone_float(rate, seconds=0.5):
    np = pytest.importorskip("numpy")
    t = np.arange(int(rate * seconds)) / rate
    return (
        0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.sin(2 * np.pi * 7750 * t)
    ).astype(np.float32)


@pytest.mark.parametrize("rate", [16000, 22050, 44100, 48000])
def test_campplus_waveform_is_kaiser_best(rate):
    torch = pytest.importorskip("torch")
    torchaudio = pytest.importorskip("torchaudio")
    audio = _tone_float(rate)
    expected = torch.from_numpy(audio)
    if rate != 16000:
        expected = torchaudio.functional.resample(expected, rate, 16000, **KAISER_BEST)
    actual = runtime.campplus_waveform(audio, rate)
    assert actual.shape == (1, expected.shape[-1])
    assert torch.equal(actual[0], expected)


def test_prepare_resamples_the_reference_through_campplus_waveform(
    tmp_path, monkeypatch
):
    for module in (
        "numpy",
        "onnxruntime",
        "soundfile",
        "torchaudio",
        "piper_plus.voice",
    ):
        pytest.importorskip(module, reason=f"needs {module}")
    import soundfile as sf

    def fake_download(url, path, expected, **_kwargs):
        if path.name == "reference.wav":
            stereo = [[v, v * 0.5] for v in _tone_float(48000)]
            sf.write(str(path), stereo, 48000, subtype="FLOAT")
        else:
            path.write_bytes(b"")

    seen = {}

    class Stop(Exception):
        pass

    def fake_campplus_waveform(audio, rate):
        seen["rate"] = rate
        seen["shape"] = audio.shape
        raise Stop

    monkeypatch.setattr(runtime, "download", fake_download)
    monkeypatch.setattr(runtime, "campplus_waveform", fake_campplus_waveform)
    with pytest.raises(Stop):
        runtime.prepare(tmp_path / "workspace")
    assert seen == {"rate": 48000, "shape": (24000,)}
