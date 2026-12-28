"""The shared invalid-input cases agree with the contracts (B-2).

tests/fixtures/onnx_io_kinds/invalid_input_cases.json is generated from the
canonical ``python -m piper_train.infer_onnx`` by
build_invalid_input_cases.py (which needs onnxruntime and the training
package, so it is not run here). These tests check, without onnxruntime,
that the file and the contracts say the same thing:

* every coded error is ``piper-plus: <field>: <code>`` with a code the
  contract lists, exit 1 (docs/spec/onnx-io-signature.toml
  ``[runtime_feed.cli]``), one line, no audio, no inference but for the
  model's output errors;
* the API / HTTP cases take the outcome of the CLI case they name, and the
  HTTP status follows ``[runtime_feed.http]``;
* the successful cases feed what the rules say (the line over the flag, the
  speaker id with the embedding, no upper bound for num_speakers 1),
  independently of the generator;
* the case list is the generator's;
* the contracts name the fixture, and a ledger cell marked implemented for
  ``invalid_input_rejection`` names it too;
* cases.json ``expected_feed_combined`` is with_embedding with the sid of
  with_speaker_id_1, and the JSONL language id cases carry the coded line.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import tomllib
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "tests/fixtures/onnx_io_kinds"
FIXTURE_REL = "tests/fixtures/onnx_io_kinds/invalid_input_cases.json"
GENERATOR_REL = "tests/fixtures/onnx_io_kinds/build_invalid_input_cases.py"
FIXTURE = json.loads((ROOT / FIXTURE_REL).read_text(encoding="utf-8"))
SIGNATURE = tomllib.loads(
    (ROOT / "docs/spec/onnx-io-signature.toml").read_text(encoding="utf-8")
)
INFERENCE = tomllib.loads(
    (ROOT / "docs/spec/inference-input-contract.toml").read_text(encoding="utf-8")
)
CLI_FLAGS = tomllib.loads(
    (ROOT / "docs/spec/cli-flag-contract.toml").read_text(encoding="utf-8")
)
MATRIX = tomllib.loads(
    (ROOT / "docs/spec/feature-matrix.toml").read_text(encoding="utf-8")
)
CASES_JSON = json.loads((FIXTURE_DIR / "cases.json").read_text(encoding="utf-8"))
LANGUAGE_ID_CASES = json.loads(
    (FIXTURE_DIR / "jsonl_language_id_cases.json").read_text(encoding="utf-8")
)

FEED = SIGNATURE["runtime_feed"]
CLI_CASES = FIXTURE["cases"]
API_CASES = FIXTURE["api_cases"]
HTTP_CASES = FIXTURE["http_cases"]
BY_ID = {case["id"]: case for case in CLI_CASES}
ERROR_CASES = [c for c in CLI_CASES if c["expect"]["exit"] != 0]
OK_CASES = [c for c in CLI_CASES if c["expect"]["exit"] == 0]
CONDITIONING = {"sid", "lid", "speaker_embedding", "speaker_embedding_mask"}
MODEL_FIELDS = {"output"}
WIDTH = FIXTURE["embedding_files"]["width"]
CALLER = 1.0 / math.sqrt(WIDTH)


def _codes(field: str) -> set[str]:
    """The codes the contracts list for a field of the error line."""
    if field == "output":
        return {
            FEED[key].removeprefix("piper-plus: output: ")
            for key in ("audio_dtype_error", "audio_missing_error")
        }
    if field == "config":
        return set(INFERENCE["config_file"]["error_codes"]["codes"]) | set(
            INFERENCE["phoneme_type"]["error_codes"]["codes"]
        )
    if field == "model":
        table = INFERENCE["model_file"]["error_codes"]
        assert table["prefix"] == "piper-plus: model: "
        return set(table["codes"])
    ranges = CLI_FLAGS["canonical_flag_ranges"]
    if field in ranges and field not in ("applies_to", "error_code", "field"):
        return {ranges["error_code"]}
    table = INFERENCE[field]["error_codes"]
    assert table["prefix"] == f"piper-plus: {field}: "
    return set(table["codes"])


def _load_generator():
    spec = importlib.util.spec_from_file_location(
        "build_invalid_input_cases", ROOT / GENERATOR_REL
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fill(desc: dict) -> float:
    assert "fill" in desc, desc
    return desc["fill"]


# --------------------------------------------------------------- the file


def test_fixture_header_names_the_contract_files():
    section = FEED["invalid_input"]
    assert section["fixture"] == FIXTURE_REL
    assert section["generator"] == GENERATOR_REL == FIXTURE["generator"]
    assert (ROOT / section["generator"]).is_file()
    assert FIXTURE["schema_version"] == 1
    assert FIXTURE["phoneme_ids"] == CASES_JSON["phoneme_ids"]


def test_case_ids_are_unique_and_are_the_generators():
    ids = [c["id"] for c in (*CLI_CASES, *API_CASES, *HTTP_CASES)]
    assert len(ids) == len(set(ids))
    generator = _load_generator()
    assert [c["id"] for c in CLI_CASES] == [c["id"] for c in generator.CASES]
    assert [c["id"] for c in API_CASES] == [c["id"] for c in generator.API_CASES]
    assert [c["id"] for c in HTTP_CASES] == [c["id"] for c in generator.HTTP_CASES]


def test_pending_cases_are_cases():
    """--provisional lists the cases the canonical did not give yet."""
    pending = FIXTURE.get("pending_canonical", [])
    assert set(pending) <= set(BY_ID)


@pytest.mark.parametrize("kind", ["cli", "api", "http"])
def test_applies_to_names_known_runtimes(kind):
    runtimes = set(FIXTURE["runtimes"][kind])
    cases = {"cli": CLI_CASES, "api": API_CASES, "http": HTTP_CASES}[kind]
    for case in cases:
        applies = set(case["applies_to"])
        assert applies and applies <= runtimes, case["id"]
        skipped = set(case.get("not_applies", {}))
        assert not applies & skipped, case["id"]
        assert skipped <= runtimes, case["id"]
        for runtime, reason in case.get("not_applies", {}).items():
            assert reason.strip(), (case["id"], runtime)


def test_models_exist():
    for case in (*CLI_CASES, *API_CASES, *HTTP_CASES):
        assert (FIXTURE_DIR / f"{case['model']}.onnx").is_file(), case["id"]
        assert (FIXTURE_DIR / f"{case['model']}.onnx.json").is_file(), case["id"]


def _check_jsonl_line_case(case: dict) -> None:
    """A [jsonl] case: invalid-json does not parse, wrong-dtype is not an
    object, invalid-utf8 is not UTF-8; jsonl_line is the physical stdin line
    of the bad line (the last one), blank lines counted."""
    code = case["expect"]["code"]
    if code == "invalid-utf8":
        raw = bytes.fromhex(case["stdin_hex"])
        with pytest.raises(UnicodeDecodeError):
            raw.decode("utf-8")
        assert case["expect"]["jsonl_line"] == raw.rstrip(b"\n").count(b"\n") + 1
        return
    text = case["jsonl_text"]
    last = text.split("\n")[-1]
    assert all(not line.strip() for line in text.split("\n")[:-1]), case["id"]
    if code == "invalid-json":
        with pytest.raises(json.JSONDecodeError):
            json.loads(last)
    else:
        assert code == "wrong-dtype"
        assert not isinstance(json.loads(last), dict), case["id"]
    assert case["expect"]["jsonl_line"] == text.count("\n") + 1, case["id"]


def test_cli_case_inputs_are_well_formed():
    for case in CLI_CASES:
        if case["entry"] == "jsonl" and case["expect"].get("field") == "jsonl":
            _check_jsonl_line_case(case)
        elif case["entry"] == "jsonl":
            assert isinstance(json.loads(case["jsonl_text"]), dict), case[
                "id"
            ]  # 1e400 loads as inf
        else:
            assert case["entry"] == "text" and case["text"] and case["language"], case[
                "id"
            ]
        for flag in case.get("flags", {}):
            name = "speaker_embedding" if flag == "speaker_embedding_file" else flag
            assert name in FIXTURE["flag_names"], case["id"]
            assert set(case["applies_to"]) <= set(FIXTURE["flag_names"][name]), (
                case["id"],
                flag,
            )
        flags = case.get("flags", {})
        assert flags.get("speaker_audio") in (None, "missing", "file"), case["id"]
        assert flags.get("speaker_encoder") in (None, "missing", "exists"), case["id"]
        assert case.get("model_file") in (None, "not-onnx", "nonexistent"), case["id"]
        for key in case.get("config_drop", []):
            config = json.loads(
                (FIXTURE_DIR / f"{case['model']}.onnx.json").read_text("utf-8")
            )
            assert key in config, (case["id"], key)
        embedding = case.get("flags", {}).get("speaker_embedding_file")
        assert embedding in (None, "caller", "alternate"), case["id"]
        assert case.get("config") in (None, "directory", "absent", "nonexistent"), case[
            "id"
        ]
        assert not ("config" in case and "config_text" in case), case["id"]


def test_config_cases_follow_the_config_file_contract():
    """unreadable / missing: the CLIs [config_file.unreadable] / [.missing]
    name, the config kind that produces the code, and the npm CLI's
    required --config left to its argument error."""
    section = INFERENCE["config_file"]
    to_key = {
        "python_train": "python-train",
        "python_runtime": "python-runtime",
        "wasm_npm": "wasm-npm",
    }
    for case_id, kind, code in (
        ("config-unreadable", "directory", "unreadable"),
        ("config-missing-explicit", "nonexistent", "missing"),
        ("config-missing-with-language", "absent", "missing"),
        ("config-missing-text", "absent", "missing"),
    ):
        case = BY_ID[case_id]
        assert case["config"] == kind and case["expect"]["code"] == code
        listed = set(section[code]["applies_to"])
        assert {to_key.get(r, r) for r in case["applies_to"]} <= listed, case_id
    assert set(section["unreadable"]["applies_to"]) == {
        to_key.get(r, r) for r in BY_ID["config-unreadable"]["applies_to"]
    }
    assert set(section["missing"]["applies_to"]) == {
        to_key.get(r, r) for r in BY_ID["config-missing-explicit"]["applies_to"]
    }
    assert "wasm_npm" in BY_ID["config-missing-with-language"]["not_applies"]
    # The canonical CLI alone synthesizes JSONL without a config (no language).
    absent = BY_ID["config-absent-jsonl"]
    assert absent["config"] == "absent" and absent["applies_to"] == ["python_train"]
    assert absent["expect"]["exit"] == 0
    assert "language" not in json.loads(absent["jsonl_text"])
    assert set(absent["not_applies"]) == set(FIXTURE["runtimes"]["cli"]) - {
        "python_train",
        "docker",
    }
    assert json.loads(BY_ID["config-missing-with-language"]["jsonl_text"])["language"]


# ------------------------------------------- B-7: config value types

WRONG_DTYPE = INFERENCE["config_file"]["wrong_dtype"]
DTYPE_CASES = [c for c in CLI_CASES if c["rule"] == "D-B7"]
_TO_CONTRACT = {
    "python_train": "python-train",
    "python_runtime": "python-runtime",
    "wasm_npm": "wasm-npm",
}
_NUMBER = r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?"


def _raw_type(raw: str) -> str:
    """The JSON type name of a raw JSON text, integer and number told apart
    by the text (a number with a fraction or an exponent is not an integer)."""
    if re.fullmatch(_NUMBER, raw):
        return "integer" if re.fullmatch(r"-?(0|[1-9][0-9]*)", raw) else "number"
    value = json.loads(raw)
    return {
        type(None): "null",
        bool: "boolean",
        str: "string",
        list: "array",
        dict: "object",
    }[type(value)]


def _checked(keypath: str) -> tuple[dict, str] | None:
    """The checked_keys row a keypath falls under, and what it names there:
    the key itself ("key"), a map value ("value") or an array element
    ("element"). None for a key the contract does not check."""
    generator = _load_generator()
    parts = generator.parse_keypath(keypath)
    rows = {row["key"]: row for row in WRONG_DTYPE["checked_keys"]}
    if (
        len(parts) >= 2
        and isinstance(parts[1], str)
        and f"{parts[0]}.{parts[1]}" in rows
    ):
        return (rows[f"{parts[0]}.{parts[1]}"], "key") if len(parts) == 2 else None
    row = rows.get(parts[0])
    if row is None or (len(parts) > 1 and "values" not in row):
        return None
    return row, ("key", "value", "element")[len(parts) - 1]


def test_config_dtype_section_is_complete():
    """[config_file.wrong_dtype] holds the decisions of the B-7 plan."""
    assert WRONG_DTYPE["codes"] == ["wrong-dtype", "out-of-range"]
    assert set(WRONG_DTYPE["codes"]) <= _codes("config")
    for key in (
        "applies_to",
        "when",
        "checked_keys",
        "ignored_keys",
        "integer_rejects_fraction",
        "npm_object_api_exception",
        "bool_is_not_number",
        "null",
        "null_in_map_or_array",
        "message_format",
        "keypath_syntax",
        "known_differences",
    ):
        assert key in WRONG_DTYPE, key
    assert WRONG_DTYPE["integer_rejects_fraction"] is True
    assert WRONG_DTYPE["bool_is_not_number"] is True
    assert (WRONG_DTYPE["null"], WRONG_DTYPE["null_in_map_or_array"]) == (
        "absent",
        "wrong-dtype",
    )
    assert WRONG_DTYPE["integer_max"] == 2**31 - 1
    assert WRONG_DTYPE["fixture_rule"] == "D-B7"
    checked = {row["key"].split(".")[0] for row in WRONG_DTYPE["checked_keys"]}
    assert not checked & {
        k.split(".")[0] for k in WRONG_DTYPE["ignored_keys"] if k != "audio.quality"
    }
    assert "phoneme_type" not in checked and "speaker_embedding_dim" not in checked
    # D12: invalid-json is every CLI's, the same list as the wrong types.
    assert set(INFERENCE["config_file"]["applies_to"]) == set(WRONG_DTYPE["applies_to"])


def test_config_invalid_json_cases_cover_every_cli():
    """D12 / D11: invalid-json in every CLI, the top level not an object too."""
    want = set(INFERENCE["config_file"]["applies_to"])
    for case_id in (
        "config-invalid-json",
        "config-top-level-array",
        "config-top-level-null",
    ):
        case = BY_ID[case_id]
        assert case["expect"]["code"] == "invalid-json", case_id
        assert {_TO_CONTRACT.get(r, r) for r in case["applies_to"]} == want, case_id
        assert "not_applies" not in case, case_id
    assert not isinstance(
        json.loads(BY_ID["config-top-level-array"]["config_text"]), dict
    )
    assert json.loads(BY_ID["config-top-level-null"]["config_text"]) is None


@pytest.mark.parametrize("case", DTYPE_CASES, ids=lambda c: c["id"])
def test_config_dtype_case_follows_the_contract(case):
    """Each D-B7 case changes one value of its model's config (config_set),
    and its outcome is what [config_file.wrong_dtype] says of that value."""
    if "config_set" not in case:
        return  # the top-level invalid-json cases (above)
    generator = _load_generator()
    assert case["config_text"] == generator.apply_config_set(
        case["model"], case["config_set"]
    )
    [[keypath, raw]] = case["config_set"]
    # Independently of the generator: the rest of the config is the model's.
    base = json.loads((FIXTURE_DIR / f"{case['model']}.onnx.json").read_text("utf-8"))
    got = json.loads(case["config_text"])
    parts = generator.parse_keypath(keypath)
    want_value, target = json.loads(raw), base
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = want_value
    assert got == base, case["id"]
    runtimes = {_TO_CONTRACT.get(r, r) for r in case["applies_to"]}
    if case["entry"] == "jsonl":
        assert runtimes == set(WRONG_DTYPE["applies_to"]), case["id"]
    else:
        assert runtimes <= set(WRONG_DTYPE["applies_to"]) and "wasm-npm" not in runtimes
    expect = case["expect"]
    checked = _checked(keypath)
    if expect["exit"] == 0:
        # null at a checked key is the absent key; else an ignored key, a key
        # of another case (D16), a value of the right type, or hop_size 0.
        if checked is not None and raw != "null":
            row, _ = checked
            assert _raw_type(raw) == row["type"] or (
                row["type"] == "number" and _raw_type(raw) == "integer"
            )
            assert int(raw) >= row.get("min", 0)
        return
    if expect["code"] == "missing-field":
        assert (
            raw == "null"
            and keypath in INFERENCE["config_file"]["missing_field"]["fields"]
        )
        assert case["entry"] == "text"
        return
    assert expect["keypath"] == keypath, case["id"]
    assert checked is not None, case["id"]
    row, where = checked
    want_type = {
        "key": row["type"],
        "value": row.get("values"),
        "element": row.get("elements"),
    }[where]
    if expect["code"] == "wrong-dtype":
        detail = f"({keypath} is {_raw_type(raw)}, expected {want_type})"
        assert _raw_type(raw) != want_type or raw == "null", case["id"]
    else:
        assert expect["code"] == "out-of-range" and want_type == "integer", case["id"]
        value = int(raw)
        low = row.get("min")
        assert value > WRONG_DTYPE["integer_max"] or (low is not None and value < low)
        upper = WRONG_DTYPE["integer_max"]
        expected = f"at most {upper}" if low is None else f"{low} to {upper}"
        detail = f"({keypath} is {value}, expected {expected})"
    assert expect["line_prefix"] == f"piper-plus: config: {expect['code']} {detail}", (
        case["id"]
    )


def test_config_dtype_cases_cover_each_decision():
    """At least one case per decision of the plan (D2 D3 D4 D5 D6 D16 D17)."""
    by_raw = {
        (c["config_set"][0][0], c["config_set"][0][1]): c
        for c in DTYPE_CASES
        if "config_set" in c
    }
    ok = {k for k, c in by_raw.items() if c["expect"]["exit"] == 0}
    assert ("num_speakers", "2.0") in by_raw  # D3
    assert ("num_speakers", "true") in by_raw  # D4
    assert ("num_speakers", "null") in ok and (
        'language_id_map["ja"]',
        "null",
    ) not in ok  # D5
    assert ("audio.sample_rate", "0") in by_raw  # D6
    assert ("Num_Speakers", '"x"') in ok  # D16
    ignored = {k for k, _ in ok} & set(WRONG_DTYPE["ignored_keys"])
    assert {"piper_version", "espeak", "prosody_id_map"} <= ignored  # D2
    text_cases = [
        c for c in DTYPE_CASES if c["entry"] == "text" and "keypath" in c["expect"]
    ]
    assert any(
        c["expect"]["keypath"].startswith("phoneme_id_map") for c in text_cases
    )  # D17
    for case in DTYPE_CASES:
        if case["expect"]["exit"] == 0:
            assert case["expect"]["feed"], case["id"]


def test_config_dtype_api_cases_take_the_config_text():
    api = [c for c in API_CASES if c["derived_from"] in {d["id"] for d in DTYPE_CASES}]
    assert len(api) >= 5
    for case in api:
        base = BY_ID[case["derived_from"]]
        assert case["config_text"] == base["config_text"], case["id"]
        assert case["call"] == {} and case["model"] == base["model"], case["id"]
        # npm-fraction-zero: no x.0 value in an API case.
        assert "fraction" not in base["id"], case["id"]
        if base["expect"]["exit"] != 0:
            assert case["expect"]["keypath"] == base["expect"]["keypath"], case["id"]
    rows = [r["id"] for r in WRONG_DTYPE["known_differences"]]
    assert "npm-fraction-zero" in rows


# ----------------------------------------------------------- the outcomes


@pytest.mark.parametrize("case", ERROR_CASES, ids=lambda c: c["id"])
def test_error_case_is_one_coded_line_with_exit_1(case):
    expect = case["expect"]
    assert expect["exit"] == FEED["cli"]["exit_status"] == 1
    assert expect["code"] in _codes(expect["field"]), case["id"]
    head = f"piper-plus: {expect['field']}: {expect['code']}"
    if "keypath" in expect:
        # B-7 [config_file.wrong_dtype]: the keypath and the types follow.
        assert expect["line_prefix"].startswith(head + f" ({expect['keypath']} is "), (
            case["id"]
        )
        assert expect["line_prefix"].endswith(")"), case["id"]
    else:
        assert expect["line_prefix"] == head, case["id"]
    assert expect["line_prefix"].startswith(FEED["cli"]["error_line_prefix"])
    assert expect["stderr_error_lines"] == 1
    assert expect["output_written"] is False
    # Refused before the session runs, but for the model's own output errors.
    assert expect["inference"] is (expect["field"] in MODEL_FIELDS)
    if expect["field"] in MODEL_FIELDS:
        assert expect["quiet_stderr_lines"] == 1


def test_expect_any_is_only_the_int64_parser_difference():
    """D7: only an integer >= 2^64 may read wrong-dtype, in the runtimes the
    known difference names."""
    with_any = [c for c in ERROR_CASES if "expect_any" in c["expect"]]
    assert [c["id"] for c in with_any] == [
        "sid-line-2p64",
        "pid-2p64",
        "pid-minus-2p63-1",
    ]
    for case in with_any:
        any_of = case["expect"]["expect_any"]
        assert case["expect"]["line_prefix"] in any_of["line_prefixes"]
        assert set(any_of["runtimes"]) <= set(case["applies_to"])
    assert json.loads(BY_ID["sid-line-2p64"]["jsonl_text"])["speaker_id"] == 2**64
    assert 2**64 in json.loads(BY_ID["pid-2p64"]["jsonl_text"])["phoneme_ids"]
    assert (
        -(2**63) - 1
        in json.loads(BY_ID["pid-minus-2p63-1"]["jsonl_text"])["phoneme_ids"]
    )
    # 2^63 is already beyond int64 and has no such allowance.
    assert 2**63 in json.loads(BY_ID["pid-2p63"]["jsonl_text"])["phoneme_ids"]
    assert BY_ID["pid-2p63"]["expect"]["code"] == "out-of-range"
    rows = FEED["jsonl_ids"]["known_differences"]
    assert [r["id"] for r in rows] == ["integer-beyond-2p64-as-float"]


@pytest.mark.parametrize("case", OK_CASES, ids=lambda c: c["id"])
def test_success_case_records_the_feed(case):
    expect = case["expect"]
    assert expect["inference"] is True and expect["output_written"] is True
    assert expect["feed"], case["id"]
    assert set(expect["feed"]) <= CONDITIONING


def _feed(case_id: str) -> dict:
    return BY_ID[case_id]["expect"]["feed"]


def test_symbol_range_and_new_fields():
    """phoneme_ids empty / the symbol bound, prosody int64, the model file,
    the voice cloning files, the canonical-only flags."""
    pid = INFERENCE["phoneme_ids"]["jsonl"]
    assert (
        pid["empty_error"],
        pid["negative_error"],
        pid["at_or_above_upper_bound_error"],
    ) == ("empty", "out-of-range", "out-of-range")
    config = json.loads(
        (FIXTURE_DIR / "legacy-upstream-multispeaker.onnx.json").read_text("utf-8")
    )
    bound = config["num_symbols"]
    assert bound == max(max(v) for v in config["phoneme_id_map"].values()) + 1
    assert BY_ID["pid-at-num-symbols"]["expect"]["code"] == "out-of-range"
    assert bound in json.loads(BY_ID["pid-at-num-symbols"]["jsonl_text"])["phoneme_ids"]
    assert (
        bound - 1
        in json.loads(BY_ID["pid-below-num-symbols"]["jsonl_text"])["phoneme_ids"]
    )
    assert BY_ID["pid-below-num-symbols"]["expect"]["exit"] == 0
    assert BY_ID["pid-beyond-map-no-num-symbols"]["config_drop"] == ["num_symbols"]
    assert json.loads(BY_ID["pid-empty"]["jsonl_text"]) == {"phoneme_ids": []}
    assert -1 in json.loads(BY_ID["pid-negative"]["jsonl_text"])["phoneme_ids"]
    prosody = json.loads(BY_ID["prosody-2p63"]["jsonl_text"])["prosody_features"]
    assert prosody[0]["a1"] == 2**63
    assert len(prosody) == len(
        json.loads(BY_ID["prosody-2p63"]["jsonl_text"])["phoneme_ids"]
    )
    assert "out-of-range" in _codes("prosody_features")
    assert BY_ID["model-invalid-onnx"]["model_file"] == "not-onnx"
    assert BY_ID["model-missing"]["model_file"] == "nonexistent"
    assert BY_ID["model-missing"]["expect"]["code"] == "missing"
    assert (
        BY_ID["model-missing"]["applies_to"]
        == BY_ID["model-invalid-onnx"]["applies_to"]
    )
    assert set(INFERENCE["model_file"]["applies_to"]) == {
        r.replace("_", "-") for r in BY_ID["model-invalid-onnx"]["applies_to"]
    }
    for case_id, field in (
        ("speaker-audio-missing", "speaker_audio"),
        ("speaker-encoder-missing", "speaker_encoder"),
    ):
        case = BY_ID[case_id]
        assert set(INFERENCE[field]["applies_to"]) == {
            r.replace("_", "-") for r in case["applies_to"]
        }
        assert "cpp" in case["not_applies"]
    assert BY_ID["speaker-audio-missing"]["flags"]["speaker_encoder"] == "exists"
    assert BY_ID["speaker-encoder-missing"]["flags"]["speaker_audio"] == "file"
    assert INFERENCE["speaker_audio"]["checked_before"] == "speaker_encoder"
    ranges = CLI_FLAGS["canonical_flag_ranges"]
    canonical_only = [c for c in CLI_CASES if c["rule"] == "canonical_flags"]
    assert sorted(
        (c["expect"]["field"], c["expect"]["code"]) for c in canonical_only
    ) == [
        ("sample-rate", ranges["error_code"]),
        ("scales", "length-scale-out-of-range"),
        ("scales", "noise-scale-out-of-range"),
        ("scales", "noise-w-out-of-range"),
    ]
    assert "sample-rate" in ranges and "noise_scale" not in ranges
    for case in canonical_only:
        assert case["applies_to"] == ["python_train"]
        assert set(case["not_applies"]) == set(FIXTURE["runtimes"]["cli"]) - {
            "python_train",
            "docker",
        }
        if case["expect"]["field"] == "scales":
            assert INFERENCE["scales"]["range_cases"] in case["not_applies"]["rust"]
    missing_field = BY_ID["config-missing-field"]
    assert missing_field["entry"] == "text" and missing_field["config_drop"] == [
        "phoneme_id_map"
    ]
    assert INFERENCE["config_file"]["missing_field"]["fields"] == ["phoneme_id_map"]
    assert INFERENCE["jsonl"]["line_number"].startswith("physical stdin line")
    assert BY_ID["jsonl-invalid-json-after-blank-lines"]["expect"]["jsonl_line"] == 3


def test_follow_up_error_rules():
    """The sid bound on a graph without sid, and a line without phoneme_ids."""
    case = BY_ID["sid-line-at-num-speakers-zero-shot"]
    config = json.loads(
        (FIXTURE_DIR / f"{case['model']}.onnx.json").read_text(encoding="utf-8")
    )
    assert config["num_speakers"] == json.loads(case["jsonl_text"])["speaker_id"] == 2
    model = next(c for c in CASES_JSON["cases"] if c["name"] == case["model"])
    assert "sid" not in model["expected_feed"]["with_embedding"]  # no sid in the graph
    assert case["expect"]["code"] == "out-of-range"
    assert "out-of-range" in _codes("speaker_id")
    line = json.loads(BY_ID["pid-missing"]["jsonl_text"])
    assert "phoneme_ids" not in line
    assert BY_ID["pid-missing"]["expect"]["code"] == "missing"
    # null is the missing key; a null element is still a wrong type.
    assert json.loads(BY_ID["pid-null"]["jsonl_text"]) == {"phoneme_ids": None}
    assert BY_ID["pid-null"]["expect"]["code"] == "missing"
    assert BY_ID["pid-null-element"]["expect"]["code"] == "wrong-dtype"
    pid = INFERENCE["phoneme_ids"]["jsonl"]
    assert (pid["missing_key_error"], pid["null_error"], pid["null_element_error"]) == (
        "missing",
        "missing",
        "wrong-dtype",
    )
    jsonl = INFERENCE["jsonl"]
    assert jsonl["error_codes"]["prefix"] == "piper-plus: jsonl: "
    assert (jsonl["not_json_error"], jsonl["not_object_error"]) == (
        "invalid-json",
        "wrong-dtype",
    )
    assert jsonl["fixture"] == FIXTURE_REL


def test_rules_of_the_successful_cases():
    """The fed values follow the rules, read without the generator."""
    # D3: the line's embedding wins over the flag's (alternate vs caller).
    feed = _feed("emb-line-over-flag")
    assert math.isclose(_fill(feed["speaker_embedding"]), -CALLER, rel_tol=1e-6)
    assert _fill(feed["speaker_embedding_mask"]) == 1
    # D3: null takes the flag.
    feed = _feed("emb-null-with-flag")
    assert math.isclose(_fill(feed["speaker_embedding"]), CALLER, rel_tol=1e-6)
    assert _fill(feed["speaker_embedding_mask"]) == 1
    # D3: the line's speaker_id wins over --speaker 0.
    assert _fill(_feed("sid-line-over-flag")["sid"]) == 1
    # D4: --speaker 1 with --speaker-embedding feeds both.
    for case_id in ("sid-flag-with-embedding", "sid-flag-with-embedding-text"):
        feed = _feed(case_id)
        assert _fill(feed["sid"]) == 1
        assert math.isclose(_fill(feed["speaker_embedding"]), CALLER, rel_tol=1e-6)
        assert _fill(feed["speaker_embedding_mask"]) == 1
    # D5: num_speakers 1 sets no upper bound.
    assert _fill(_feed("sid-line-single-speaker")["sid"]) == 1
    assert _fill(_feed("sid-flag-single-speaker")["sid"]) == 1
    # D2: a well-typed embedding on a graph without the input is not fed.
    assert set(_feed("emb-ok-on-undeclared")) == {"sid"}


def test_derived_cases_take_the_cli_outcome():
    status = FEED["http"]
    assert FIXTURE["http_status"] == {
        "input_error": status["input_error_status"],
        "model_error": status["model_error_status"],
    }
    for case in (*API_CASES, *HTTP_CASES):
        base = BY_ID[case["derived_from"]]["expect"]
        expect = case["expect"]
        if base["exit"] == 0:
            assert expect.get("feed") == base.get("feed"), case["id"]
            continue
        for key in ("field", "code", "line_prefix"):
            assert expect[key] == base[key], (case["id"], key)
        if case in HTTP_CASES:
            want = (
                status["model_error_status"]
                if base["field"] in MODEL_FIELDS
                else status["input_error_status"]
            )
            assert expect["status"] == want, case["id"]


def test_c_api_keeps_minus_one_as_not_given():
    """D6: -1 is "not given" in the C API, -2 is out-of-range."""
    by_id = {c["id"]: c for c in API_CASES}
    assert INFERENCE["speaker_id"]["c_api_not_given"] == -1
    assert by_id["c-api-sid-minus-1"]["expect"]["exit"] == 0
    assert by_id["c-api-sid-minus-2"]["expect"]["code"] == "out-of-range"
    assert "c_api" in by_id["api-emb-empty"]["not_applies"]
    rows = INFERENCE["speaker_embedding"]["known_differences"]
    assert "c-api-dim-0-means-no-embedding" in [r["id"] for r in rows]


# ---------------------------------------------------- contracts and ledger


def test_contracts_name_the_fixture():
    assert CLI_FLAGS["speaker_resolution"]["fixture"] == FIXTURE_REL
    assert INFERENCE["speaker_id"]["fixture"] == FIXTURE_REL
    assert INFERENCE["phoneme_ids"]["jsonl"]["fixture"] == FIXTURE_REL
    assert INFERENCE["config_file"]["fixture"] == FIXTURE_REL


def _ledger_row() -> dict:
    rows = [
        f for f in MATRIX["feature"] if f["key"] == FEED["invalid_input"]["feature"]
    ]
    assert len(rows) == 1
    return rows[0]


def test_implemented_ledger_cells_read_the_fixture():
    """A runtime marked implemented runs the shared cases: its refs name the
    fixture (check_feature_matrix.py then checks the tests reference it), and
    the fixture must come from the canonical (no pending case)."""
    row = _ledger_row()
    implemented = {
        label: cell
        for label, cell in row["cells"].items()
        if cell["status"] == "implemented" and "via" not in cell
    }
    for label, cell in implemented.items():
        names = {Path(ref).name for ref in cell.get("refs", [])}
        assert "invalid_input_cases.json" in names, label
    if implemented:
        assert "pending_canonical" not in FIXTURE, (
            "regenerate invalid_input_cases.json from the tightened canonical"
        )


# ------------------------------------------------------- neighbour fixtures


_COMBINED_CASES = [c for c in CASES_JSON["cases"] if "expected_feed" in c]


@pytest.mark.parametrize("case", _COMBINED_CASES, ids=lambda c: c["name"])
def test_expected_feed_combined_is_embedding_with_speaker_id_1(case):
    """[speaker_resolution] speaker_with_embedding = both-fed."""
    scenarios = case["expected_feed"]
    combined = case.get("expected_feed_combined")
    assert (combined is not None) == ("with_embedding" in scenarios), case["name"]
    if combined is None:
        return
    feed = combined["with_embedding_and_speaker_id_1"]
    want = dict(scenarios["with_embedding"])
    if "sid" in want:
        want["sid"] = scenarios["with_speaker_id_1"]["sid"]
    assert feed == want, case["name"]


def test_jsonl_language_id_errors_carry_the_coded_line():
    """D9: the error line is the same in every runtime: an id outside the
    language set is out-of-range, a code the map lacks is
    unknown-language-code (B-3, cli-flag-contract.toml [language_resolution])."""
    errors = [c for c in LANGUAGE_ID_CASES["cases"] if c["expect"]["result"] == "error"]
    assert errors
    for case in errors:
        line = case["jsonl"]
        code = "unknown-language-code" if "language_id" not in line else "out-of-range"
        assert case["expect"]["line_prefix"] == f"piper-plus: language_id: {code}", (
            case["id"]
        )
    assert "each runtime's own" not in LANGUAGE_ID_CASES["description"]
