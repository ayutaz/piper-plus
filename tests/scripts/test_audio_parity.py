"""Unit tests for scripts/audio_parity.py (M2.2)."""

from __future__ import annotations

import importlib.util
import math
import re
import struct
import subprocess
import sys
import tomllib
import wave
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "audio_parity.py"
CONTRACT = REPO_ROOT / "docs" / "spec" / "audio-parity-contract.toml"


def _load():
    spec = importlib.util.spec_from_file_location("audio_parity", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ap():
    return _load()


def _write_sine(
    path: Path, freq: float = 440.0, amp: float = 0.1, dur_sec: float = 0.5
):
    rate = 22050
    n = int(rate * dur_sec)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(
            b"".join(
                struct.pack(
                    "<h", int(amp * 32767 * math.sin(2 * math.pi * freq * i / rate))
                )
                for i in range(n)
            )
        )


def _write_silence(path: Path, dur_sec: float = 0.5):
    rate = 22050
    n = int(rate * dur_sec)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * n)


def test_contract_loads_and_thresholds_present(ap):
    data = ap.load_contract(CONTRACT)
    t = data["thresholds"]
    assert t["snr_min_db"] > 0
    assert t["mel_spec_max_mse"] > 0
    assert t["peak_rms_max_diff"] > 0


def test_contract_rejects_zero_threshold(ap, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text(
        "[thresholds]\n"
        "peak_rms_max_diff = 0\n"
        "chromaprint_max_hamming = 32\n"
        "mel_spec_max_mse = 0.001\n"
        "snr_min_db = 60\n"
    )
    with pytest.raises(ValueError):
        ap.load_contract(bad)


def test_identical_wavs_pass_tier1(ap, tmp_path):
    a = tmp_path / "a.wav"
    _write_sine(a)
    b = tmp_path / "b.wav"
    b.write_bytes(a.read_bytes())  # byte-identical
    sa = ap.snapshot("python", a)
    sb = ap.snapshot("rust", b)
    contract = ap.load_contract(CONTRACT)
    res = ap.compare_pair(sa, sb, contract)
    assert res.passed
    assert [t.name for t in res.tiers] == ["frames", "sha256"]
    assert all(t.passed for t in res.tiers)


def _tiers(res):
    return {t.name: t.passed for t in res.tiers}


def test_distinct_but_close_pair_passes_rms_and_snr(ap, tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    _write_sine(a, amp=0.1)
    _write_sine(b, amp=0.1001)  # tiny amplitude diff
    sa = ap.snapshot("python", a)
    sb = ap.snapshot("rust", b)
    contract = ap.load_contract(CONTRACT)
    res = ap.compare_pair(sa, sb, contract)
    tiers = _tiers(res)
    assert tiers["frames"] is True
    assert tiers["sha256"] is False
    assert tiers["peak_rms"] is True
    assert tiers["snr"] is True
    assert res.passed


def test_amplitude_only_difference_passes_after_peak_and_gain_matching(ap, tmp_path):
    """Python peak-normalises its output and the other runtimes do not, so a
    pure gain difference must not count as a mismatch: peak RMS is taken on
    peak-normalised samples and SNR after least-squares gain matching."""
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    _write_sine(a, amp=0.1)
    _write_sine(b, amp=0.2)
    res = ap.compare_pair(
        ap.snapshot("python", a), ap.snapshot("rust", b), ap.load_contract(CONTRACT)
    )
    tiers = _tiers(res)
    assert tiers["sha256"] is False
    assert tiers["peak_rms"] is True
    assert tiers["snr"] is True
    assert res.passed


def test_same_rms_but_different_waveform_fails(ap, tmp_path):
    """Regression: the old cascade passed a pair as soon as any tier passed,
    so two unrelated signals with equal RMS were reported as parity. A
    440 Hz and an 880 Hz sine have the same RMS but are not the same sound."""
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    _write_sine(a, freq=440.0)
    _write_sine(b, freq=880.0)
    res = ap.compare_pair(
        ap.snapshot("python", a), ap.snapshot("rust", b), ap.load_contract(CONTRACT)
    )
    tiers = _tiers(res)
    assert tiers["peak_rms"] is True
    assert tiers["snr"] is False
    assert not res.passed


def test_frame_count_mismatch_fails_even_when_rms_matches(ap, tmp_path):
    """Regression: frame counts were only checked inside the SNR tier, which
    the cascade never reached once peak RMS passed. Rust appended 0.2 s of
    sentence silence and C# doubled the length, and both still "passed"."""
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    _write_sine(a, dur_sec=0.5)
    _write_sine(b, dur_sec=0.6)
    res = ap.compare_pair(
        ap.snapshot("python", a), ap.snapshot("rust", b), ap.load_contract(CONTRACT)
    )
    assert res.tiers[0].name == "frames"
    assert res.tiers[0].passed is False
    assert "11025 vs 13230" in res.tiers[0].detail
    assert not res.passed


def test_sample_rate_mismatch_fails_frames_tier(ap, tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    _write_sine(a)
    with wave.open(str(a), "rb") as src, wave.open(str(b), "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(2)
        dst.setframerate(16000)
        dst.writeframes(src.readframes(src.getnframes()))
    res = ap.compare_pair(
        ap.snapshot("python", a), ap.snapshot("rust", b), ap.load_contract(CONTRACT)
    )
    assert _tiers(res)["frames"] is False
    assert not res.passed


def test_both_silent_pair_passes(ap, tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    _write_silence(a)
    _write_silence(b)
    res = ap.compare_pair(
        ap.snapshot("python", a), ap.snapshot("rust", b), ap.load_contract(CONTRACT)
    )
    assert res.passed


def test_silent_vs_loud_fails_all_tiers(ap, tmp_path):
    a = tmp_path / "loud.wav"
    b = tmp_path / "silent.wav"
    _write_sine(a, amp=0.5)
    _write_silence(b)
    sa = ap.snapshot("python", a)
    sb = ap.snapshot("rust", b)
    contract = ap.load_contract(CONTRACT)
    res = ap.compare_pair(sa, sb, contract)
    assert not res.passed
    tiers = _tiers(res)
    assert tiers["frames"] is True  # same length
    assert tiers["sha256"] is False
    assert tiers["snr"] is False


def test_render_markdown(ap, tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    _write_sine(a)
    b.write_bytes(a.read_bytes())
    snaps = {"python": ap.snapshot("python", a), "rust": ap.snapshot("rust", b)}
    contract = ap.load_contract(CONTRACT)
    report = ap.gather_pairs(snaps, contract)
    md = ap.render_markdown(report)
    assert "Runtime Parity Deep" in md
    assert "python" in md and "rust" in md


def test_cli_compare_pass(ap, tmp_path, capsys):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    out = tmp_path / "diff.md"
    _write_sine(a)
    b.write_bytes(a.read_bytes())
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            f"python={a}",
            f"rust={b}",
            "--output",
            str(out),
        ]
    )
    rc = args.func(args)
    assert rc == 0
    assert out.exists()


def test_cli_compare_fail_on_mismatch(ap, tmp_path):
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    out = tmp_path / "diff.md"
    _write_sine(a, amp=0.5)
    _write_silence(b)
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            f"python={a}",
            f"rust={b}",
            "--output",
            str(out),
            "--fail-on-mismatch",
        ]
    )
    rc = args.func(args)
    assert rc == 1


def test_cli_require_all_runtimes_fails_when_any_runtime_is_missing(ap, tmp_path):
    """A dump job that dies uploads no WAV; the compare step used to turn that
    into a skip row and exit 0, so a broken runtime looked like parity."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            f"python={a}",
            f"rust={a}",
            "--output",
            str(tmp_path / "diff.md"),
            "--fail-on-mismatch",
            "--require-all-runtimes",
        ]
    )
    assert args.func(args) == 1


def test_cli_require_all_runtimes_passes_with_every_runtime(ap, tmp_path):
    a = tmp_path / "a.wav"
    _write_sine(a)
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            *(f"{name}={a}" for name in ALL_RUNTIMES),
            "--output",
            str(tmp_path / "diff.md"),
            "--fail-on-mismatch",
            "--require-all-runtimes",
        ]
    )
    assert args.func(args) == 0


def test_parse_inputs_requires_runtime_prefix(ap):
    with pytest.raises(SystemExit):
        ap.parse_inputs(["a.wav"])


# ---------- skip logic (Phase 2: all 6 runtimes enabled) ----------


ALL_RUNTIMES = ("python", "rust", "csharp", "go", "cpp", "wasm")


def _write_ad_hoc_contract(tmp_path: Path, disabled: set[str]) -> Path:
    """Generate a contract toml where ``disabled`` runtimes have
    supports_dump_wav=false. Used by tests that need to assert the skip
    behaviour without depending on the production contract toml (which
    has all 6 runtimes enabled in Phase 2)."""
    lines = [
        "[thresholds]",
        "peak_rms_max_diff = 0.005",
        "chromaprint_max_hamming = 32",
        "mel_spec_max_mse = 0.001",
        "snr_min_db = 60.0",
        "",
        "[runtimes]",
    ]
    for name in ALL_RUNTIMES:
        supports = "false" if name in disabled else "true"
        lines.append(f'{name} = {{ id = "{name}", supports_dump_wav = {supports} }}')
    path = tmp_path / "ad-hoc-contract.toml"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_collect_skips_drops_supports_dump_wav_false(ap, tmp_path):
    """A runtime declared with supports_dump_wav=false is skipped even when an
    --inputs entry is provided. Verified via an ad-hoc fixture toml so the
    regression test stays valid after Phase 2 enabled all runtimes."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    contract = ap.load_contract(_write_ad_hoc_contract(tmp_path, {"wasm"}))
    kept, skipped = ap.collect_skips({"wasm": a, "python": a}, contract)
    assert "python" in kept and "wasm" not in kept
    reasons = {entry.runtime: entry.reason for entry in skipped}
    assert "wasm" in reasons
    assert "supports_dump_wav" in reasons["wasm"]


def test_collect_skips_drops_missing_runtimes(ap, tmp_path):
    """Runtimes declared in contract but absent from --inputs are skipped with
    a clear reason. The workflow uses this when a build job fails and never
    uploads its wav."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    contract = ap.load_contract(CONTRACT)  # production contract: 6 enabled
    kept, skipped = ap.collect_skips({"python": a, "rust": a}, contract)
    skipped_names = {entry.runtime for entry in skipped}
    # All 4 remaining runtimes (csharp/go/cpp/wasm) are missing --inputs
    assert skipped_names == {"csharp", "go", "cpp", "wasm"}
    assert kept == {"python": a, "rust": a}
    for entry in skipped:
        assert "no --inputs entry" in entry.reason


def test_render_markdown_includes_skipped_table(ap, tmp_path):
    a = tmp_path / "a.wav"
    _write_sine(a)
    snaps = {"python": ap.snapshot("python", a), "rust": ap.snapshot("rust", a)}
    contract = ap.load_contract(CONTRACT)
    skipped = [
        ap.SkipEntry("wasm", "supports_dump_wav = false (Phase 2 follow-up)"),
        ap.SkipEntry("csharp", "no --inputs entry provided"),
    ]
    report = ap.gather_pairs(snaps, contract, skipped=skipped)
    md = ap.render_markdown(report)
    assert "Skipped runtimes" in md
    assert "wasm" in md and "csharp" in md
    assert "supports_dump_wav" in md


def test_cli_compare_reports_skips_for_partial_inputs(ap, tmp_path):
    """End-to-end CLI run: only python + rust inputs given (out of 6 enabled
    runtimes) → 1 pair compared, 4 runtimes skipped (csharp/go/cpp/wasm
    missing inputs)."""
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    out = tmp_path / "diff.md"
    _write_sine(a)
    b.write_bytes(a.read_bytes())
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            f"python={a}",
            f"rust={b}",
            "--output",
            str(out),
        ]
    )
    rc = args.func(args)
    assert rc == 0
    text = out.read_text()
    assert "Pairs compared: **1**" in text
    assert "runtimes skipped: **4**" in text
    # all 4 missing runtimes show up in the skip table
    for name in ("csharp", "go", "cpp", "wasm"):
        assert f"`{name}`" in text


def test_cli_compare_accepts_only_unsupported_runtime(ap, tmp_path):
    """If only an unsupported runtime is provided we still produce a report
    (no pairs, only skips) and exit success — informational tier should not
    crash on a degenerate input set. Verified via ad-hoc fixture toml
    (production contract now has all 6 supported)."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    out = tmp_path / "diff.md"
    ad_hoc = _write_ad_hoc_contract(tmp_path, {"wasm"})
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            f"wasm={a}",
            "--output",
            str(out),
            "--contract",
            str(ad_hoc),
        ]
    )
    rc = args.func(args)
    assert rc == 0
    text = out.read_text()
    assert "Pairs compared: **0**" in text
    assert "`wasm`" in text


# ---------- Phase 2 coverage (all 6 runtimes enabled) ----------


def test_load_contract_runtimes_section_has_six_runtimes(ap):
    """Phase 2 production contract enables all 6 inference runtimes."""
    contract = ap.load_contract(CONTRACT)
    runtimes = contract.get("runtimes", {})
    assert set(runtimes) == set(ALL_RUNTIMES)
    for name, spec in runtimes.items():
        assert spec.get("supports_dump_wav") is True, f"{name} should be enabled"


def test_collect_skips_all_runtimes_enabled_full_inputs(ap, tmp_path):
    """When inputs are provided for every runtime in the contract, every
    runtime is kept and no skip rows are emitted."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    contract = ap.load_contract(CONTRACT)
    inputs = dict.fromkeys(ALL_RUNTIMES, a)
    kept, skipped = ap.collect_skips(inputs, contract)
    assert set(kept) == set(ALL_RUNTIMES)
    assert skipped == []


def test_collect_skips_unknown_runtime_is_kept_verbatim(ap, tmp_path):
    """An --inputs entry whose runtime key is not in the contract is kept
    verbatim. This lets contributors add ad-hoc runtimes for one-off
    diagnostics without editing the production contract toml."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    contract = ap.load_contract(CONTRACT)
    inputs = {"python": a, "myrust": a}
    kept, _ = ap.collect_skips(inputs, contract)
    assert "myrust" in kept
    assert "python" in kept


def test_collect_skips_priority_dump_wav_over_missing(ap, tmp_path):
    """When a runtime is both disabled (supports_dump_wav=false) AND missing
    --inputs, the unsupported reason wins. This pin keeps the skip table
    free of redundant entries."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    contract = ap.load_contract(_write_ad_hoc_contract(tmp_path, {"wasm", "cpp"}))
    # Provide python only; wasm/cpp are both unsupported AND missing
    kept, skipped = ap.collect_skips({"python": a}, contract)
    reasons = {entry.runtime: entry.reason for entry in skipped}
    assert "supports_dump_wav" in reasons["wasm"]
    assert "supports_dump_wav" in reasons["cpp"]
    # Other runtimes (rust/csharp/go) are missing inputs only
    for name in ("rust", "csharp", "go"):
        assert "no --inputs entry" in reasons[name]
    assert kept == {"python": a}


def test_render_markdown_full_six_runtime_pair_count(ap, tmp_path):
    """When all 6 runtimes are compared, render_markdown shows C(6,2)=15
    pairs — pin the form so a future refactor can't silently drop pairs."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    snaps = {name: ap.snapshot(name, a) for name in ALL_RUNTIMES}
    contract = ap.load_contract(CONTRACT)
    report = ap.gather_pairs(snaps, contract)
    assert len(report.pairs) == 15
    md = ap.render_markdown(report)
    assert "Pairs compared: **15**" in md
    for name in ALL_RUNTIMES:
        assert f"`{name}`" in md


def test_cli_compare_phase2_full_six_runtimes(ap, tmp_path):
    """End-to-end CLI run with all 6 runtime inputs (byte-identical wavs):
    15 pairs all pass tier 1, 0 skip rows, exit 0."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    out = tmp_path / "diff.md"
    # --inputs uses nargs="*", so pass all values in a single flag invocation
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            *(f"{name}={a}" for name in ALL_RUNTIMES),
            "--output",
            str(out),
        ]
    )
    rc = args.func(args)
    assert rc == 0
    text = out.read_text()
    assert "Pairs compared: **15**" in text
    assert "runtimes skipped: **0**" in text
    assert "Skipped runtimes" not in text  # no skip section when empty


def test_cli_compare_phase2_partial_three_inputs(ap, tmp_path):
    """3 inputs out of 6 → C(3,2)=3 pairs + 3 missing-input skip rows."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    out = tmp_path / "diff.md"
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            f"python={a}",
            f"rust={a}",
            f"cpp={a}",
            "--output",
            str(out),
        ]
    )
    rc = args.func(args)
    assert rc == 0
    text = out.read_text()
    assert "Pairs compared: **3**" in text
    assert "runtimes skipped: **3**" in text
    for missing in ("csharp", "go", "wasm"):
        assert f"`{missing}`" in text


def test_cli_compare_phase2_fail_on_mismatch_across_runtimes(ap, tmp_path):
    """--fail-on-mismatch propagates a non-zero exit when any pair fails
    even in a Phase 2 full-runtime comparison. Reused regression coverage
    for the rc==1 path applied to the new 6-runtime topology."""
    a = tmp_path / "loud.wav"
    b = tmp_path / "silent.wav"
    out = tmp_path / "diff.md"
    _write_sine(a, amp=0.5)
    _write_silence(b)
    # Use 2 mismatched inputs; the rest will be skipped (missing) so the
    # fail-on-mismatch is anchored on a real pair.
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            f"python={a}",
            f"rust={b}",
            "--output",
            str(out),
            "--fail-on-mismatch",
        ]
    )
    rc = args.func(args)
    assert rc == 1
    text = out.read_text()
    assert "Pairs compared: **1**" in text


# ---------- garbage tolerance / contract edge cases ----------


def test_cli_compare_all_inputs_unsupported_runtime(ap, tmp_path):
    """All --inputs entries map to supports_dump_wav=false runtimes →
    0 pair + N skip rows + exit 0. Confirms informational tier does not
    crash on a fully-skipped corpus."""
    a = tmp_path / "a.wav"
    _write_sine(a)
    out = tmp_path / "diff.md"
    ad_hoc = _write_ad_hoc_contract(tmp_path, {"wasm", "cpp"})
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            f"wasm={a}",
            f"cpp={a}",
            "--output",
            str(out),
            "--contract",
            str(ad_hoc),
        ]
    )
    rc = args.func(args)
    assert rc == 0
    text = out.read_text()
    assert "Pairs compared: **0**" in text
    # Both unsupported entries appear in the skip table; other 4 runtimes
    # are also listed as missing --inputs (declared in ad-hoc contract).
    for name in ("wasm", "cpp"):
        assert f"`{name}`" in text
    # supports_dump_wav reason wins over missing for wasm/cpp
    assert text.count("supports_dump_wav") >= 2


def test_contract_with_empty_runtimes_section_keeps_inputs_verbatim(ap, tmp_path):
    """A contract with no [runtimes] entries should accept any --inputs key
    without skipping. Edge case for diagnostic / ad-hoc parity runs."""
    bad = tmp_path / "no-runtimes.toml"
    bad.write_text(
        "[thresholds]\n"
        "peak_rms_max_diff = 0.005\n"
        "chromaprint_max_hamming = 32\n"
        "mel_spec_max_mse = 0.001\n"
        "snr_min_db = 60\n"
    )
    contract = ap.load_contract(bad)
    a = tmp_path / "a.wav"
    _write_sine(a)
    kept, skipped = ap.collect_skips({"foo": a, "bar": a}, contract)
    assert kept == {"foo": a, "bar": a}
    assert skipped == []


def test_contract_spec_missing_supports_dump_wav_defaults_to_true(
    ap,
    tmp_path,
):
    """A runtime entry without the supports_dump_wav field should be treated
    as enabled (default True). Forward-compat for older contract dialects."""
    bad = tmp_path / "default-true.toml"
    bad.write_text(
        "[thresholds]\n"
        "peak_rms_max_diff = 0.005\n"
        "chromaprint_max_hamming = 32\n"
        "mel_spec_max_mse = 0.001\n"
        "snr_min_db = 60\n"
        "\n"
        "[runtimes]\n"
        'python = { id = "python" }\n'  # no supports_dump_wav
        'rust   = { id = "rust", supports_dump_wav = true }\n'
    )
    contract = ap.load_contract(bad)
    a = tmp_path / "a.wav"
    _write_sine(a)
    kept, skipped = ap.collect_skips({"python": a, "rust": a}, contract)
    assert set(kept) == {"python", "rust"}
    # Neither is skipped — defaults to enabled
    assert skipped == []


def test_contract_spec_non_dict_runtime_entry_treated_as_enabled(
    ap,
    tmp_path,
):
    """If a runtime entry is malformed (not a dict — TOML scalar / array),
    collect_skips should not crash. It treats the entry as enabled
    (default True). This is the garbage-tolerance contract for
    misconfigured ad-hoc TOML files."""
    bad = tmp_path / "scalar-runtime.toml"
    bad.write_text(
        "[thresholds]\n"
        "peak_rms_max_diff = 0.005\n"
        "chromaprint_max_hamming = 32\n"
        "mel_spec_max_mse = 0.001\n"
        "snr_min_db = 60\n"
        "\n"
        "[runtimes]\n"
        'python = "deadbeef"\n'  # malformed: scalar instead of inline table
    )
    contract = ap.load_contract(bad)
    a = tmp_path / "a.wav"
    _write_sine(a)
    # Should not raise; python is kept (default True path handles non-dict)
    kept, _ = ap.collect_skips({"python": a}, contract)
    assert "python" in kept


# ---------- parity fixture validation ----------


def test_parity_fixture_phoneme_ids_jsonl_is_valid(ap):
    """The canonical phoneme_ids.jsonl fixture (Phase 1) must remain a
    valid single-line JSONL with the contract fields. A drift in this
    fixture would silently change what every runtime parity job
    synthesizes, so we pin it here."""
    import json

    fixture = (
        REPO_ROOT
        / "tests"
        / "fixtures"
        / "audio-corpus"
        / "parity"
        / "phoneme_ids.jsonl"
    )
    assert fixture.exists(), "phoneme_ids.jsonl fixture is missing"
    lines = [line for line in fixture.read_text().splitlines() if line.strip()]
    assert len(lines) >= 1, "fixture must contain at least one utterance"
    for line in lines:
        entry = json.loads(line)
        ids = entry["phoneme_ids"]
        assert isinstance(ids, list)
        assert len(ids) >= 3, "needs BOS / body / EOS at minimum"
        assert all(isinstance(i, int) for i in ids)
        # piper-plus contract: ID 1 = BOS, ID 2 = EOS, ID 0 = PAD
        assert ids[0] == 1, "first ID should be BOS (=1)"
        assert ids[-1] == 2, "last ID should be EOS (=2)"


def test_parity_fixture_first_utterance_matches_expected_layout():
    """The first fixture utterance is `あいうえお` interspersed with PAD.
    Pinning the exact ID layout (`^ a _ i _ u _ e _ o _ $`) makes any
    accidental edit to the fixture (and therefore the parity baseline)
    show up as a test failure rather than silent audio drift."""
    import json

    fixture = (
        REPO_ROOT
        / "tests"
        / "fixtures"
        / "audio-corpus"
        / "parity"
        / "phoneme_ids.jsonl"
    )
    first_line = next(line for line in fixture.read_text().splitlines() if line.strip())
    entry = json.loads(first_line)
    assert entry["phoneme_ids"] == [1, 10, 0, 11, 0, 12, 0, 13, 0, 14, 0, 2]
    assert entry.get("language_id") == 0  # ja


# ---------- snapshot edge cases ----------


def test_snapshot_handles_8bit_pcm_wav(ap, tmp_path):
    """A non-16-bit WAV should still load without raising — only the
    sample_width is recorded, samples_f32 / rms stay None so tier 2/3
    cleanly report as 'unavailable'."""
    a = tmp_path / "8bit.wav"
    with wave.open(str(a), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(1)  # 8-bit
        w.setframerate(22050)
        w.writeframes(b"\x80" * 100)
    snap = ap.snapshot("python", a)
    assert snap.sample_width == 1
    assert snap.samples_f32 is None
    assert snap.rms is None


def test_snapshot_handles_stereo_wav(ap, tmp_path):
    """Stereo (2-channel) PCM 16-bit input gets averaged to mono so
    downstream tier 2/3 comparisons stay valid (cross-runtime contract
    is mono 22050 Hz). Pin the averaging behaviour."""
    a = tmp_path / "stereo.wav"
    with wave.open(str(a), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(22050)
        # L=+0.5, R=-0.5 → avg = 0
        frames = []
        for _ in range(100):
            frames.append(struct.pack("<hh", 16384, -16384))
        w.writeframes(b"".join(frames))
    snap = ap.snapshot("python", a)
    assert snap.num_channels == 2
    assert snap.samples_f32 is not None
    assert all(abs(s) < 1e-6 for s in snap.samples_f32)


def test_snapshot_records_sha256_even_when_pcm_unavailable(ap, tmp_path):
    """SHA256 is the tier 1 anchor; it must work regardless of sample
    format (24-bit / 32-bit-float / 8-bit) so the workflow can still
    detect byte-identical outputs."""
    a = tmp_path / "24bit.wav"
    with wave.open(str(a), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)  # 24-bit
        w.setframerate(22050)
        w.writeframes(b"\x00\x00\x00" * 100)
    snap = ap.snapshot("python", a)
    assert snap.sha256
    assert len(snap.sha256) == 64


# ---------- Phase 2 follow-up: CLI argument edge cases ----------


def test_cli_compare_zero_inputs_with_empty_contract_exits_2(ap, tmp_path, capsys):
    """`--inputs` 空 + 空 contract で exit code 2 と stderr メッセージ.

    cmd_compare:346-350 の guard を pin する。 contract に runtimes が
    無く inputs も無い完全に degenerate な状態で silently 0 で抜けないこと。
    本番 contract には 6 runtime 登録済みのため、 本 guard は ad-hoc
    contract でのみ trigger される (production では「6 skip 行 / 0 pair」
    が返るため別経路)。
    """
    empty = tmp_path / "empty-contract.toml"
    empty.write_text(
        "[thresholds]\n"
        "peak_rms_max_diff = 0.005\n"
        "chromaprint_max_hamming = 32\n"
        "mel_spec_max_mse = 0.001\n"
        "snr_min_db = 60.0\n"
    )
    args = ap.build_parser().parse_args(["compare", "--contract", str(empty)])
    rc = args.func(args)
    assert rc == 2
    err = capsys.readouterr().err
    assert "at least one" in err


def test_parse_inputs_duplicate_runtime_last_wins(ap, tmp_path):
    """同じ runtime 名を 2 回与えると後勝ち (dict 上書き).

    parse_inputs:287-294 は明示的な duplicate detection を持たないので、
    behavior contract として last-wins を pin。 これが変わると CI script
    側の `--inputs python=... python=...` (誤って 2 度足された場合) の
    挙動が silently 変わってしまう。
    """
    a = tmp_path / "first.wav"
    b = tmp_path / "second.wav"
    a.write_bytes(b"first")
    b.write_bytes(b"second")
    parsed = ap.parse_inputs([f"python={a}", f"python={b}"])
    assert set(parsed.keys()) == {"python"}
    assert parsed["python"] == b


def test_snapshot_rejects_corrupt_wave_header(ap, tmp_path):
    """Corrupt RIFF/WAVE header should raise (NOT silently produce a
    degraded snapshot). wave.open() must surface the error so the
    workflow's `ls -lh` step catches the missing artifact rather than
    proceeding into tier comparison with a zero-byte audio."""
    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"NOT_A_RIFF_HEADER_AT_ALL" * 4)
    with pytest.raises(Exception):  # wave.Error / EOFError / ValueError
        ap.snapshot("python", bad)


def test_cli_compare_all_runtimes_disabled_produces_zero_pair_table(
    ap, tmp_path, capsys
):
    """全 6 runtime が supports_dump_wav=false の極端な contract でも
    cmd_compare が crash せず exit code 0 を返し、 skip table に 6 行
    並ぶこと (pair table は 0 行 / 該当 markdown が描画される)。"""
    contract = _write_ad_hoc_contract(tmp_path, disabled=set(ALL_RUNTIMES))
    a = tmp_path / "a.wav"
    _write_sine(a)
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            f"python={a}",  # supports=false だが provide してみる
            "--contract",
            str(contract),
        ]
    )
    rc = args.func(args)
    assert rc == 0  # informational tier — fail-on-mismatch 無しなら 0
    out = capsys.readouterr().out
    # 6 runtime 全て skip 行で報告される
    for name in ALL_RUNTIMES:
        assert name in out


# ---------- zero-shot speaker_embedding parity ----------


PARITY_DIR = REPO_ROOT / "tests" / "fixtures" / "audio-corpus" / "parity"
ZERO_SHOT_JSONL = PARITY_DIR / "zero_shot_phoneme_ids.jsonl"
TEST_SPEAKER_NPY = PARITY_DIR / "test_speaker.npy"


def test_create_zero_shot_phoneme_ids_jsonl_fixture():
    """JSONL + .npy fixture for zero-shot parity must exist and each row
    must carry a 192-dim L2-normalised `speaker_embedding` matching the
    canonical .npy. Pin shape / norm so a future fixture regeneration can't
    silently desync the runtime drivers."""
    import json

    np = pytest.importorskip("numpy")

    assert ZERO_SHOT_JSONL.exists(), "zero_shot_phoneme_ids.jsonl missing"
    assert TEST_SPEAKER_NPY.exists(), "test_speaker.npy missing"

    canonical = np.load(TEST_SPEAKER_NPY)
    assert canonical.dtype == np.float32
    assert canonical.shape == (192,)
    assert abs(float(np.linalg.norm(canonical)) - 1.0) < 1e-5

    lines = [line for line in ZERO_SHOT_JSONL.read_text().splitlines() if line.strip()]
    assert len(lines) >= 3, "fixture must contain at least 3 utterances"
    for line in lines:
        entry = json.loads(line)
        ids = entry["phoneme_ids"]
        assert ids[0] == 1 and ids[-1] == 2  # BOS / EOS
        assert "language_id" in entry
        emb = entry["speaker_embedding"]
        assert isinstance(emb, list)
        assert len(emb) == 192
        # Each row mirrors the canonical npy exactly (no per-row jitter)
        emb_arr = np.array(emb, dtype=np.float32)
        assert np.allclose(emb_arr, canonical, atol=1e-6)


def test_audio_parity_script_accepts_speaker_embedding_flag(ap, tmp_path):
    """`scripts/audio_parity.py compare --speaker-embedding=test_speaker.npy`
    must parse the new CLI flag, validate the .npy against the contract's
    `expected_embedding_dim`, and produce a parity report (exit 0)."""
    np = pytest.importorskip("numpy")

    a = tmp_path / "python.wav"
    b = tmp_path / "rust.wav"
    out = tmp_path / "diff.md"
    _write_sine(a)
    b.write_bytes(a.read_bytes())  # byte-identical → tier 1 pass

    # Parser exposes the flag and routes it to args.speaker_embedding
    args = ap.build_parser().parse_args(
        [
            "compare",
            "--inputs",
            f"python={a}",
            f"rust={b}",
            "--speaker-embedding",
            str(TEST_SPEAKER_NPY),
            "--output",
            str(out),
        ]
    )
    assert args.speaker_embedding == TEST_SPEAKER_NPY
    rc = args.func(args)
    assert rc == 0
    assert out.exists()

    # Validation helper rejects malformed embeddings (wrong dim)
    bad = tmp_path / "bad.npy"
    np.save(bad, np.zeros(100, dtype=np.float32))
    contract = ap.load_contract(CONTRACT)
    with pytest.raises(ValueError, match="expected_embedding_dim"):
        ap.validate_speaker_embedding(bad, contract)


def test_audio_parity_contract_includes_zero_shot_model_entry(ap):
    """`docs/spec/audio-parity-contract.toml` must declare
    `[models.zero_shot_test_model]` with the zero-shot input contract
    so runtime drivers can discover the embedding requirement
    declaratively (rather than hard-coding the model name)."""
    contract = ap.load_contract(CONTRACT)
    models = contract.get("models", {})
    assert "zero_shot_test_model" in models, (
        "contract missing zero_shot_test_model entry"
    )
    entry = models["zero_shot_test_model"]
    assert isinstance(entry, dict)
    assert entry.get("has_speaker_embedding") is True
    assert entry.get("expected_embedding_dim") == 192


# ---------- runtime-parity-deep.yml wiring ----------

WORKFLOW = REPO_ROOT / ".github" / "workflows" / "runtime-parity-deep.yml"
DETERMINISTIC_FIXTURE = (
    REPO_ROOT
    / "tests"
    / "fixtures"
    / "audio-corpus"
    / "parity"
    / "deterministic_phoneme_ids.jsonl"
)
WASM_BIN = REPO_ROOT / "src" / "wasm" / "openjtalk-web" / "bin" / "piper-cli.js"


def _workflow_text() -> str:
    return WORKFLOW.read_text(encoding="utf-8")


def test_workflow_has_no_continue_on_error():
    """The jobs used to run with continue-on-error, so a red parity result
    still showed as a green check."""
    assert "continue-on-error" not in _workflow_text()


# The dump and compare steps of runtime-parity-deep.yml (zero noise from the
# fixture, the compare through scripts/onnx_compat_report.py) are checked by
# tests/scripts/test_runtime_parity_deep_workflow.py (#1442).


def test_deterministic_fixture_is_long_enough_to_skip_short_text_padding():
    """Short inputs are padded to 15 IDs (docs/spec/short-text-contract.toml),
    and how each runtime trims that padding is a separate concern. The
    parity fixture stays above the threshold so it measures the decoder."""
    import json
    import tomllib

    contract = tomllib.loads(
        (REPO_ROOT / "docs" / "spec" / "short-text-contract.toml").read_text(
            encoding="utf-8"
        )
    )
    min_ids = contract["padding"]["min_phoneme_ids"]
    lines = [
        line
        for line in DETERMINISTIC_FIXTURE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 1
    entry = json.loads(lines[0])
    ids = entry["phoneme_ids"]
    assert ids[0] == 1 and ids[-1] == 2
    assert len(ids) >= min_ids
    assert entry["language_id"] == 0


def test_wasm_parity_bin_applies_the_npm_post_processing():
    """The Node bin returned the raw decoder output while PiperPlus.synthesize()
    trims the EOS region (Issue #499), so wasm was 1,536 samples longer than
    the other runtimes. Both now share src/short-text.js: applyPostTrim runs
    the padding / RMS / EOS trims, and floatToPcm16 scales by the peak of the
    whole output (``trimmed.peak``), the order of the Python runtime (#1084)."""
    text = WASM_BIN.read_text(encoding="utf-8")
    assert "from '../src/short-text.js'" in text
    for name in (
        "adjustScalesForShortInput(",
        "padPhonemeIds(",
        "applyPostTrim(",
        "resolveHopSize(config)",
        "floatToPcm16(trimmed.audio, trimmed.peak)",
    ):
        assert name in text, name


# ---------------------------------------------------------------------------
# [int16_conversion] (#1084)
# ---------------------------------------------------------------------------
# Every runtime converts float32 model output to int16 with the training-side
# rule (src/python/piper_train/vits/utils.py:audio_float_to_int16), bit for
# bit: float32 peak and scale, float32 product, clip to +-32767, truncate
# toward zero. The shared fixture tests/fixtures/int16_conversion/cases.json
# pins the result; these tests check that the contract, the sources and the
# per-runtime fixture tests agree with each other.

INT16_FIXTURE = "tests/fixtures/int16_conversion/cases.json"
INT16_GENERATOR = REPO_ROOT / "scripts" / "regenerate_int16_conversion_fixture.py"

# The core of each runtime's float32 rule, as written in its source. Loose on
# purpose: only the parts that make the arithmetic float32 are pinned.
_FLOAT32_RULE_PATTERNS = {
    # numpy keeps float32 when a Python float meets a float32 array (NEP 50).
    "python": r"max\(0\.01, np\.max\(np\.abs\(audio\)\)\)",
    "rust": r"32767\.0(?:_?f32)? / \w+",
    "go": (
        r"float32\(\s*(?:32767(?:\.0)?|float64\(math\.MaxInt16\))\s*/\s*"
        r"math\.Max\(0\.01, float64\(peak\)\)\s*\)"
    ),
    "csharp": r"32767\.0f / Math\.Max\(0\.01f, \w+\)",
    "cpp": r"(?:32767\.0f|kMaxWavValue)\s*/\s*std::max\((?:0\.01f|kMinPeak), \w+\)",
    "wasm": r"Math\.fround\(\s*32767 / Math\.max\(0\.01, peak\)\s*\)",
}
# Where each source clips to +-32767 (not -32768).
_CLIP_PATTERNS = {
    "python": r"np\.clip\(audio_norm, -max_wav_value, max_wav_value\)",
    "rust": r"clamp\(-32767\.0, 32767\.0\)",
    "go": r"v < -(?:math\.MaxInt16|32767)\b",
    "csharp": r"Math\.Clamp\([^;]*-32767f, 32767f\)",
    "cpp": r"-32767\.0f|-kMaxWavValue, kMaxWavValue",
    "wasm": r"Math\.max\(-32767, Math\.min\(32767,",
}
# int16 -> float in the RMS trim.
_RMS_DIVISOR_PATTERNS = {
    32768: r"/ 32768(?:\.0)?f?\b",
    32767: r"/ (?:32767(?:\.0)?f?|math\.MaxInt16)\b",
}


def _contract_data() -> dict:
    return tomllib.loads(CONTRACT.read_text(encoding="utf-8"))


def _int16_section() -> dict:
    data = _contract_data()
    assert "int16_conversion" in data, (
        "audio-parity-contract.toml has no [int16_conversion]"
    )
    return data["int16_conversion"]


def test_int16_conversion_lists_every_runtime_once():
    section = _int16_section()
    runtimes = set(_contract_data()["runtimes"])
    assert set(section["peak_normalized"]) == runtimes
    assert section["clamp_only"] == []
    for table in ("sources", "tests", "rms_trim_divisor", "rms_trim_sources"):
        assert set(section[table]) == runtimes, table


def test_int16_conversion_states_the_rule():
    section = _int16_section()
    assert (
        section["canonical"]
        == "src/python/piper_train/vits/utils.py:audio_float_to_int16"
    )
    assert section["fixture"] == INT16_FIXTURE
    assert section["fixture_generator"] == (
        "scripts/regenerate_int16_conversion_fixture.py"
    )
    assert section["max_wav_value"] == 32767
    assert section["min_peak"] == 0.01
    assert section["arithmetic"] == "float32"
    assert section["rounding"] == "truncate_toward_zero"
    for path in (section["fixture"], section["fixture_generator"]):
        assert (REPO_ROOT / path).is_file(), path


def test_int16_conversion_canonical_is_the_training_function():
    path, name = _int16_section()["canonical"].split(":")
    text = (REPO_ROOT / path).read_text(encoding="utf-8")
    assert f"def {name}(" in text
    body = text[text.index(f"def {name}(") :]
    assert "max(0.01, np.max(np.abs(audio)))" in body
    assert "np.clip(audio_norm, -max_wav_value, max_wav_value)" in body
    assert 'astype("int16")' in body


@pytest.mark.parametrize("runtime", sorted(_FLOAT32_RULE_PATTERNS))
def test_int16_source_uses_the_float32_rule(runtime):
    section = _int16_section()
    text = (REPO_ROOT / section["sources"][runtime]).read_text(encoding="utf-8")
    assert re.search(_FLOAT32_RULE_PATTERNS[runtime], text), section["sources"][runtime]
    assert re.search(_CLIP_PATTERNS[runtime], text), section["sources"][runtime]


@pytest.mark.parametrize("runtime", sorted(_FLOAT32_RULE_PATTERNS))
def test_int16_runtime_test_reads_the_fixture(runtime):
    section = _int16_section()
    test_path = REPO_ROOT / section["tests"][runtime]
    assert test_path.is_file(), section["tests"][runtime]
    text = test_path.read_text(encoding="utf-8")
    if runtime == "csharp":
        # The C# tests read the copy MSBuild links into TestData.
        assert "int16_conversion_cases.json" in text
        csproj = (
            REPO_ROOT / "src/csharp/PiperPlus.Core.Tests/PiperPlus.Core.Tests.csproj"
        ).read_text(encoding="utf-8")
        assert "tests\\fixtures\\int16_conversion\\cases.json" in csproj
        assert "TestData\\int16_conversion_cases.json" in csproj
        return
    # A literal path or a joined one ("int16_conversion", "cases.json").
    assert INT16_FIXTURE in text or (
        "int16_conversion" in text and "cases.json" in text
    ), section["tests"][runtime]


def test_wasm_cli_uses_the_shared_conversion():
    """The WASM CLI writes int16 through AudioResult's floatToPcm16."""
    text = WASM_BIN.read_text(encoding="utf-8")
    assert re.search(
        r"import \{[^}]*\bfloatToPcm16\b[^}]*\} from '\.\./src/audio-result\.js'",
        text,
    )
    assert "floatToPcm16(" in text.split("from '../src/audio-result.js'", 1)[1]
    assert "function floatToInt16(" not in text
    assert "Math.round(s * 32767)" not in text


def test_int16_fixture_matches_the_generator():
    result = subprocess.run(
        [sys.executable, str(INT16_GENERATOR), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_rms_trim_divisors_match_source():
    section = _int16_section()
    assert set(section["rms_trim_divisor"].values()) == {32768}
    for runtime in section["rms_trim_divisor"]:
        text = (REPO_ROOT / section["rms_trim_sources"][runtime]).read_text(
            encoding="utf-8"
        )
        assert re.search(_RMS_DIVISOR_PATTERNS[32768], text), runtime
        assert not re.search(_RMS_DIVISOR_PATTERNS[32767], text), runtime


def test_header_does_not_say_only_python_normalises():
    header = CONTRACT.read_text(encoding="utf-8").split("[meta]", 1)[0]
    assert "Python は出力を peak 正規化し、 ほかの runtime はしない" not in header
    assert "[-1, 1] に clamp する" not in header


# --------------------------------------------------------------------------
# #1442: per-model thresholds, several cases, sensitivity controls
# --------------------------------------------------------------------------


def _write_noisy(path: Path, snr_db: float, seed: int = 7) -> None:
    """A 440 Hz sine plus white noise at ``snr_db`` below the sine."""
    import random

    rng = random.Random(seed)
    rate, n, amp = 22050, 11025, 0.3
    noise_amp = amp / math.sqrt(2) / (10 ** (snr_db / 20)) * math.sqrt(3)
    samples = [
        int(
            32767
            * (
                amp * math.sin(2 * math.pi * 440 * i / rate)
                + noise_amp * rng.uniform(-1, 1)
            )
        )
        for i in range(n)
    ]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(struct.pack(f"<{n}h", *samples))


def _contract_with_model(tmp_path: Path, model_lines: list[str]) -> Path:
    text = CONTRACT.read_text(encoding="utf-8")
    path = tmp_path / "contract.toml"
    path.write_text(text + "\n" + "\n".join(model_lines) + "\n", encoding="utf-8")
    return path


def test_snr_threshold_defaults_to_the_contract(ap):
    contract = ap.load_contract(CONTRACT)
    assert ap.snr_threshold(contract) == 60.0
    assert ap.snr_threshold(contract, "multilingual_test_medium") == 60.0
    assert ap.snr_threshold(contract, "no-such-model") == 60.0


def test_per_model_threshold_is_used_by_compare_pair(ap, tmp_path):
    path = _contract_with_model(
        tmp_path,
        [
            '[models."kinds/tiny"]',
            "snr_min_db = 45.0",
            'snr_min_db_evidence = ["https://github.com/ayutaz/piper-plus/actions/runs/1"]',
        ],
    )
    contract = ap.load_contract(path)
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _write_sine(a, amp=0.3, dur_sec=0.5)
    _write_noisy(b, snr_db=50.0)
    default = ap.compare_files(a, b, contract)
    per_model = ap.compare_files(a, b, contract, model="kinds/tiny")
    assert not default.passed
    assert per_model.passed
    assert per_model.metrics["snr_min_db"] == 45.0
    assert default.metrics["snr_min_db"] == 60.0
    assert 45.0 < per_model.metrics["snr_db"] < 60.0


def test_per_model_threshold_below_40_db_is_rejected(ap, tmp_path):
    path = _contract_with_model(
        tmp_path,
        [
            '[models."kinds/tiny"]',
            "snr_min_db = 35.0",
            'snr_min_db_evidence = ["https://github.com/ayutaz/piper-plus/actions/runs/1"]',
        ],
    )
    with pytest.raises(ValueError, match="40"):
        ap.load_contract(path)


def test_per_model_threshold_needs_the_runs_it_was_measured_on(ap, tmp_path):
    path = _contract_with_model(
        tmp_path, ['[models."kinds/tiny"]', "snr_min_db = 45.0"]
    )
    with pytest.raises(ValueError, match="snr_min_db_evidence"):
        ap.load_contract(path)
    path = _contract_with_model(
        tmp_path,
        ['[models."kinds/tiny"]', "snr_min_db = 45.0", "snr_min_db_evidence = []"],
    )
    with pytest.raises(ValueError, match="snr_min_db_evidence"):
        ap.load_contract(path)


def test_compare_pair_records_metrics(ap, tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _write_sine(a, amp=0.1)
    _write_sine(b, amp=0.1001)
    contract = ap.load_contract(CONTRACT)
    res = ap.compare_pair(ap.snapshot("python", a), ap.snapshot("rust", b), contract)
    assert res.metrics["frames"] == [11025, 11025]
    assert res.metrics["sha256_equal"] is False
    assert res.metrics["snr_db"] is not None and res.metrics["snr_db"] > 60
    assert res.metrics["peak_rms_diff"] is not None
    same = ap.compare_files(a, a, contract)
    assert same.metrics["sha256_equal"] is True
    assert same.metrics["identical"] is True
    short = tmp_path / "short.wav"
    _write_sine(short, dur_sec=0.25)
    differ = ap.compare_files(a, short, contract)
    assert differ.metrics["frames"] == [11025, 5512]
    assert differ.metrics["snr_db"] is None


def test_metrics_are_json_serialisable(ap, tmp_path):
    import json

    a = tmp_path / "a.wav"
    _write_sine(a)
    contract = ap.load_contract(CONTRACT)
    # identical samples: SNR is infinite, written as null + identical
    b = tmp_path / "b.wav"
    _write_sine(b)
    res = ap.compare_files(a, b, contract)
    json.dumps(res.metrics, allow_nan=False)


@pytest.mark.parametrize(
    ("snr_db", "outcome"), [(12.8, "sensitive"), (90.0, "insensitive")]
)
def test_evaluate_control(ap, tmp_path, snr_db, outcome):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _write_sine(a, amp=0.3, dur_sec=0.5)
    _write_noisy(b, snr_db=snr_db)
    contract = ap.load_contract(CONTRACT)
    assert ap.evaluate_control(ap.compare_files(a, b, contract)) == outcome


def test_control_with_different_lengths_is_sensitive(ap, tmp_path):
    """Prosody changes the durations: the frames differ, so the input counts."""
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _write_sine(a, dur_sec=0.5)
    _write_sine(b, dur_sec=0.6)
    contract = ap.load_contract(CONTRACT)
    assert ap.evaluate_control(ap.compare_files(a, b, contract)) == "sensitive"


def test_compare_cases_fails_when_one_runtime_misses_one_case(ap, tmp_path):
    paths = {}
    for case in ("c1", "c2"):
        for runtime in ("python", "rust", "go"):
            path = tmp_path / f"{case}-{runtime}.wav"
            _write_sine(path, freq=440 if case == "c1" else 660)
            paths.setdefault(case, {})[runtime] = path
    paths["c2"]["go"] = None
    contract = ap.load_contract(CONTRACT)
    results = {r.case: r for r in ap.compare_cases(paths, contract)}
    assert results["c1"].passed
    assert not results["c2"].passed
    assert results["c2"].missing == ["go"]
    assert all(p.passed for p in results["c2"].pairs)
    assert len(results["c1"].pairs) == 3


def test_compare_cases_uses_the_model_threshold(ap, tmp_path):
    path = _contract_with_model(
        tmp_path,
        [
            '[models."kinds/tiny"]',
            "snr_min_db = 45.0",
            'snr_min_db_evidence = ["https://github.com/ayutaz/piper-plus/actions/runs/1"]',
        ],
    )
    contract = ap.load_contract(path)
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    _write_sine(a, amp=0.3, dur_sec=0.5)
    _write_noisy(b, snr_db=50.0)
    paths = {"c1": {"python": a, "rust": b}}
    (plain,) = ap.compare_cases(paths, contract)
    (tiny,) = ap.compare_cases(paths, contract, models={"c1": "kinds/tiny"})
    assert not plain.passed
    assert tiny.passed


def test_existing_compare_cli_is_unchanged(ap, tmp_path):
    """runtime-parity-deep.yml's call keeps working (6 runtimes, one WAV each)."""
    inputs = []
    for runtime in ("python", "rust", "go", "csharp", "cpp", "wasm"):
        path = tmp_path / f"{runtime}.wav"
        _write_sine(path)
        inputs.append(f"{runtime}={path}")
    out = tmp_path / "diff.md"
    code = ap.main(
        [
            "compare",
            "--inputs",
            *inputs,
            "--output",
            str(out),
            "--fail-on-mismatch",
            "--require-all-runtimes",
        ]
    )
    assert code == 0
    assert "Pairs compared: **15**" in out.read_text(encoding="utf-8")
