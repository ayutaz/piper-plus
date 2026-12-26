"""Regression coverage for required SSML runtime files."""

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts/check_ssml_contract.py"


def _module():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("check_ssml_contract", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_current_wasm_runtime_file_is_required():
    mod = _module()
    assert mod.check_required_runtime_files() == []


def test_missing_wasm_runtime_file_fails_closed(monkeypatch, tmp_path):
    mod = _module()
    monkeypatch.setattr(mod, "SSML_WASM_PATH", tmp_path / "renamed-ssml.js")
    errors = mod.check_required_runtime_files()
    assert errors and "required SSML runtime file missing" in errors[0]


# ---------------------------------------------------------------------------
# Issue #1091: the fixture carries SSML input -> segment cases, and every
# runtime's tests read them.
# ---------------------------------------------------------------------------

FIXTURE = ROOT / "tests/fixtures/ssml/contract.json"
REGEN = ROOT / "scripts/regenerate_ssml_fixture.py"


def _regen_module():
    spec = importlib.util.spec_from_file_location("regenerate_ssml_fixture", REGEN)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture():
    import json

    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_fixture_cases_have_segments():
    cases = _fixture()["cases"]
    assert len(cases) >= 20
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids))
    for case in cases:
        assert isinstance(case["ssml"], str)
        assert case["expected"], case["id"]
        for seg in case["expected"]:
            assert set(seg) == {"text", "break_ms", "rate"}, case["id"]
            assert isinstance(seg["text"], str)
            assert isinstance(seg["break_ms"], int)
            assert isinstance(seg["rate"], float)


def test_fixture_cases_match_python_canonical_parser():
    canonical = _regen_module()._load_python_parser()
    for case in _fixture()["cases"]:
        got = [
            {"text": s.text, "break_ms": s.break_ms, "rate": float(s.rate)}
            for s in canonical.SSMLParser.parse(case["ssml"])
        ]
        assert got == case["expected"], case["id"]


def test_fixture_has_no_divergent_cases():
    """#1080: every runtime agrees on every case; none is set aside."""
    fixture = _fixture()
    assert "divergent_cases" not in fixture
    mod = _module()
    fixture["divergent_cases"] = [{"id": "x", "reason": "y"}]
    errors = mod._check_fixture_cases(fixture)
    assert any("divergent_cases" in e for e in errors)


def test_size_cases_match_python_canonical_parser():
    canonical = _regen_module()._load_python_parser()
    cases = _fixture()["size_cases"]
    assert {c["error"] for c in cases} == {True, False}
    for case in cases:
        parts = case["ssml_parts"]
        text = parts["prefix"] + parts["repeat"] * parts["count"] + parts["suffix"]
        try:
            canonical.SSMLParser.parse(text)
            raised = False
        except ValueError:
            raised = True
        assert raised is case["error"], case["id"]


def test_size_limit_counts_code_points():
    """The at-limit astral case is over the limit in UTF-16 units and bytes."""
    cases = {c["id"]: c for c in _fixture()["size_cases"]}
    parts = cases["at_limit_astral"]["ssml_parts"]
    text = parts["prefix"] + parts["repeat"] * parts["count"] + parts["suffix"]
    assert len(text) == 100_000
    assert len(text.encode("utf-16-le")) // 2 > 100_000
    assert cases["at_limit_astral"]["error"] is False


def test_envelope_cases_match_python_canonical():
    canonical = _regen_module()._load_python_parser()
    cases = _fixture()["envelope_cases"]
    assert {c["whole_unit"] for c in cases} == {True, False}
    for case in cases:
        assert canonical.is_ssml_envelope(case["text"]) is case["whole_unit"], case[
            "id"
        ]


def test_fixture_without_size_or_envelope_cases_fails():
    mod = _module()
    for key in ("size_cases", "envelope_cases"):
        fixture = _fixture()
        del fixture[key]
        errors = mod._check_fixture_cases(fixture)
        assert errors and key in errors[0], key


def test_runtime_test_that_stops_reading_size_cases_fails(monkeypatch, tmp_path):
    mod = _module()
    stale = tmp_path / "stale_test.go"
    stale.write_text(
        '// tests/fixtures/ssml/contract.json\nfixture["cases"] "xml_cases" "max_ms" "max_rate" '
        '"max_code_points" "code_points" "segment_defaults" "walk_semantics"\n'
    )
    readers = dict(mod.RUNTIME_FIXTURE_READERS)
    readers["go"] = stale
    monkeypatch.setattr(mod, "RUNTIME_FIXTURE_READERS", readers)
    errors = mod.check_runtime_fixture_readers()
    assert len(errors) == 1 and "go" in errors[0] and "size_cases" in errors[0]


def test_envelope_reader_that_stops_reading_fails(monkeypatch, tmp_path):
    mod = _module()
    stale = tmp_path / "stale_test.cs"
    stale.write_text('// tests/fixtures/ssml/contract.json "cases"\n')
    readers = dict(mod.ENVELOPE_FIXTURE_READERS)
    readers["csharp"] = stale
    monkeypatch.setattr(mod, "ENVELOPE_FIXTURE_READERS", readers)
    errors = mod.check_runtime_fixture_readers()
    assert len(errors) == 1 and "csharp" in errors[0] and "envelope_cases" in errors[0]


def test_every_runtime_is_covered():
    mod = _module()
    assert set(mod.RUNTIME_FIXTURE_READERS) >= {
        "python_g2p",
        "python_runtime",
        "rust",
        "go",
        "csharp",
        "cpp",
        "wasm",
    }
    assert set(mod.ENVELOPE_FIXTURE_READERS) >= {
        "python_runtime",
        "rust",
        "go",
        "csharp",
        "cpp",
        "openjtalk_web",
        "docker_inference",
    }


def test_every_synthesis_entry_point_is_covered():
    """Every SSML synthesis path runs the fixture's synthesis_cases (#1080),
    including the second Python entry point (PiperPlus) and the Docker images,
    which synthesize with piper_train instead of PiperVoice."""
    mod = _module()
    assert set(mod.SYNTHESIS_FIXTURE_READERS) >= {
        "python_runtime",
        "python_piper_plus_api",
        "rust",
        "go",
        "csharp",
        "cpp",
        "openjtalk_web",
        "docker_inference",
        "docker_webui",
        "hf_space",
    }


def test_every_runtime_test_reads_the_fixture_cases():
    mod = _module()
    assert mod.check_runtime_fixture_readers() == []


def test_runtime_test_that_stops_reading_cases_fails(monkeypatch, tmp_path):
    mod = _module()
    stale = tmp_path / "stale_test.rs"
    stale.write_text("// reads tests/fixtures/ssml/contract.json constants only\n")
    readers = dict(mod.RUNTIME_FIXTURE_READERS)
    readers["rust"] = stale
    monkeypatch.setattr(mod, "RUNTIME_FIXTURE_READERS", readers)
    errors = mod.check_runtime_fixture_readers()
    assert len(errors) == 1 and "rust" in errors[0] and "cases" in errors[0]
    assert "size_cases" in errors[0]


def test_missing_runtime_test_fails(monkeypatch, tmp_path):
    mod = _module()
    readers = dict(mod.RUNTIME_FIXTURE_READERS)
    readers["go"] = tmp_path / "renamed_test.go"
    monkeypatch.setattr(mod, "RUNTIME_FIXTURE_READERS", readers)
    errors = mod.check_runtime_fixture_readers()
    assert len(errors) == 1 and "go" in errors[0]


def test_fixture_without_cases_fails():
    mod = _module()
    fixture = _fixture()
    del fixture["cases"]
    errors = mod._check_fixture_cases(fixture)
    assert errors and "cases" in errors[0]


def test_synthesis_cases_match_python_reference():
    """`synthesis_cases` follow PiperVoice._synthesize_ssml_segments (#1080)."""
    regen = _regen_module()
    parser = regen._load_python_parser().SSMLParser
    cases = _fixture()["synthesis_cases"]
    assert len(cases) >= 5
    for case in cases:
        assert (
            regen.synthesis_plan(
                parser, case["ssml"], case["sample_rate"], case["sentence_silence"]
            )
            == case["expected"]
        ), case["id"]
    by_id = {c["id"]: c["expected"] for c in cases}
    # 22050 Hz x 10 ms = 220.5 -> 220 and x 30 ms = 661.5 -> 662 (half to even).
    assert by_id["break_10ms_rounds_down"][1] == {"silence": 220}
    assert by_id["break_30ms_rounds_up"][1] == {"silence": 662}
    assert by_id["empty_document_is_silent"] == []


def test_synthesis_reader_that_stops_reading_fails(monkeypatch, tmp_path):
    mod = _module()
    stale = tmp_path / "stale_test.go"
    stale.write_text('// tests/fixtures/ssml/contract.json "cases"\n')
    readers = dict(mod.SYNTHESIS_FIXTURE_READERS)
    readers["go"] = stale
    monkeypatch.setattr(mod, "SYNTHESIS_FIXTURE_READERS", readers)
    errors = [e for e in mod.check_runtime_fixture_readers() if "stale_test" in e]
    assert len(errors) == 1 and "synthesis_cases" in errors[0]


def test_plain_sentence_silence_cases_match_python_plain_path():
    """`plain_sentence_silence_cases` follow the plain path of
    PiperVoice.synthesize_stream_raw: int(seconds * sample_rate) (#1080)."""
    cases = _fixture()["plain_sentence_silence_cases"]
    assert len(cases) >= 5
    for case in cases:
        expected = int(case["sentence_silence"] * case["sample_rate"])
        assert case["silence_samples"] == expected, case["id"]
    by_id = {c["id"]: c["silence_samples"] for c in cases}
    # Truncated, not half to even as on the SSML path (662).
    assert by_id["plain_truncates_not_half_even"] == 661
    # A binary32 product gives 4015.
    assert by_id["plain_binary64_product"] == 4016


def test_plain_silence_reader_that_stops_reading_fails(monkeypatch, tmp_path):
    mod = _module()
    stale = tmp_path / "stale_plain_test.go"
    stale.write_text('// tests/fixtures/ssml/contract.json "synthesis_cases"\n')
    readers = dict(mod.PLAIN_SILENCE_FIXTURE_READERS)
    readers["go"] = stale
    monkeypatch.setattr(mod, "PLAIN_SILENCE_FIXTURE_READERS", readers)
    errors = [e for e in mod.check_runtime_fixture_readers() if "stale_plain" in e]
    assert len(errors) == 1 and "plain_sentence_silence_cases" in errors[0]


def test_fixture_without_plain_silence_cases_fails():
    mod = _module()
    fixture = _fixture()
    del fixture["plain_sentence_silence_cases"]
    errors = mod._check_fixture_cases(fixture)
    assert any("plain_sentence_silence_cases" in e for e in errors)
