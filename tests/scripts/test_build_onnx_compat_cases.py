"""The ONNX compatibility fixture and its generator (#1442).

``tests/fixtures/audio-corpus/parity/onnx_compat_cases.json`` holds every
case the cross-runtime comparison synthesizes: six languages from fixed
phoneme IDs, a short input, prosody, a length scale, the onnx_io_kinds
models, the zero-shot test model, streaming, the optimisation cache and the
six-language text (E2E) cases, plus the sensitivity controls. The IDs come
from the training-side Python (``piper_train.preprocess``'s steps), never
from a runtime's output; ``scripts/build_onnx_compat_cases.py --check``
fails when the file drifts from what the generator writes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "build_onnx_compat_cases.py"
FIXTURE = REPO_ROOT / "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json"
DETERMINISTIC = (
    REPO_ROOT / "tests/fixtures/audio-corpus/parity/deterministic_phoneme_ids.jsonl"
)
KINDS = REPO_ROOT / "tests/fixtures/onnx_io_kinds/cases.json"
MANIFEST = REPO_ROOT / "tests/fixtures/audio-corpus/manifest.json"
SHORT_TEXT = REPO_ROOT / "docs/spec/short-text-contract.toml"
SIX = ["ja", "en", "zh", "es", "fr", "pt"]
GROUPS = {
    "lang",
    "short",
    "prosody",
    "length",
    "kinds",
    "zero-shot",
    "streaming",
    "cache",
    "e2e",
}


def _load_script():
    spec = importlib.util.spec_from_file_location("build_onnx_compat_cases", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cases(fixture) -> dict[str, dict]:
    return {case["key"]: case for case in fixture["cases"]}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _min_phoneme_ids() -> int:
    data = tomllib.loads(SHORT_TEXT.read_text(encoding="utf-8"))
    return int(data["padding"]["min_phoneme_ids"])


def test_fixture_header(fixture):
    assert fixture["schema_version"] == 1
    assert fixture["generated_by"] == "scripts/build_onnx_compat_cases.py"
    assert fixture["contract"] == "docs/spec/audio-parity-contract.toml"
    assert fixture["matrix"] == "docs/spec/onnx-compat-matrix.toml"
    defaults = fixture["defaults"]
    assert defaults["scales"] == {
        "noise_scale": 0.0,
        "noise_w": 0.0,
        "length_scale": 1.0,
    }
    assert defaults["sentence_silence"] == 0.0
    assert defaults["env"] == {
        "PIPER_PLUS_DISABLE_WARMUP": "1",
        "PIPER_PLUS_DISABLE_CACHE": "1",
    }


def test_every_group_is_present(fixture):
    assert {case["group"] for case in fixture["cases"]} == GROUPS


def test_case_keys_are_unique_and_file_safe(fixture):
    keys = [case["key"] for case in fixture["cases"]]
    assert len(keys) == len(set(keys))
    for key in keys:
        assert key and all(c.isascii() and (c.isalnum() or c in "._-") for c in key)
        assert key == key.lower()


def test_six_languages_from_fixed_ids(cases):
    for language in SIX:
        case = cases[f"lang-{language}"]
        assert case["layer"] == "fixed_ids"
        assert case["model"] == "multilingual-test-medium"
        assert case["language"] == language
        assert case["input"]["language_id"] == SIX.index(language)
        assert case["cells"] == ["fixed_ids"]
        assert case["compare"] == {"cross_runtime": True, "same_runtime_as": None}


def test_lang_ja_is_the_runtime_parity_deep_input(cases):
    """The 70 IDs runtime-parity-deep.yml has compared since #1068."""
    line = json.loads(DETERMINISTIC.read_text(encoding="utf-8").splitlines()[0])
    assert cases["lang-ja"]["input"]["phoneme_ids"] == line["phoneme_ids"]
    assert cases["lang-ja"]["input"]["language_id"] == line["language_id"]


def test_fixed_id_cases_skip_short_text_padding_except_short(fixture):
    minimum = _min_phoneme_ids()
    for case in fixture["cases"]:
        if case["layer"] != "fixed_ids" or case["model"] != "multilingual-test-medium":
            continue
        ids = case["input"]["phoneme_ids"]
        if case["group"] == "short":
            assert len(ids) < minimum, case["key"]
        else:
            assert len(ids) >= minimum, case["key"]


def test_kinds_ids_skip_short_text_padding(fixture):
    minimum = _min_phoneme_ids()
    for case in fixture["cases"]:
        if case["group"] == "kinds":
            assert len(case["input"]["phoneme_ids"]) >= minimum, case["key"]


def test_every_case_is_deterministic(fixture):
    for case in fixture["cases"]:
        scales = case["scales"]
        assert scales["noise_scale"] == 0.0, case["key"]
        assert scales["noise_w"] == 0.0, case["key"]
        if case["group"] == "length":
            assert scales["length_scale"] == 1.3
        else:
            assert scales["length_scale"] == 1.0, case["key"]


def test_prosody_case_has_one_row_per_id(cases):
    case = cases["prosody-ja"]
    ids = case["input"]["phoneme_ids"]
    prosody = case["input"]["prosody_features"]
    assert ids == cases["lang-ja"]["input"]["phoneme_ids"]
    assert len(prosody) == len(ids)
    assert all(isinstance(row, list) and len(row) == 3 for row in prosody)
    assert any(any(row) for row in prosody)  # not all zero: it changes the audio
    assert cases["lang-ja"]["input"]["prosody_features"] is None
    assert case["cells"] == ["prosody"]


def test_length_and_short_cases(cases):
    assert cases["length-ja"]["input"] == cases["lang-ja"]["input"]
    assert cases["length-ja"]["cells"] == ["length"]
    assert cases["short-ja"]["cells"] == ["short"]
    assert cases["short-ja"]["input"]["language_id"] == 0


def test_streaming_and_cache_compare_with_the_batch_case(cases):
    for language in ("ja", "en"):
        case = cases[f"streaming-{language}"]
        assert case["mode"] == "streaming"
        assert case["cells"] == ["streaming"]
        twin = case["compare"]["same_runtime_as"]
        assert twin == f"lang-{language}"
        assert case["input"] == cases[twin]["input"]
    cache = cases["cache-ja"]
    assert cache["cells"] == ["cache"]
    assert cache["env"] == {"PIPER_PLUS_DISABLE_CACHE": None}
    assert cache["warm_cache_runs"] == 1
    assert cache["compare"]["same_runtime_as"] == "lang-ja"
    assert cache["input"] == cases["lang-ja"]["input"]
    for case in cases.values():
        if case["key"] != "cache-ja":
            assert case["warm_cache_runs"] == 0, case["key"]
            assert "PIPER_PLUS_DISABLE_CACHE" not in case["env"], case["key"]


def test_e2e_cases_are_the_manifest_long_texts(cases):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    texts = {
        sample["language"]: sample["text"]
        for sample in manifest["samples"]
        if sample["id"].endswith("-long-001")
    }
    for language in SIX:
        case = cases[f"e2e-{language}"]
        assert case["layer"] == "e2e"
        assert case["input"] == {"text": texts[language], "language": language}
        assert case["timing"] is True
        assert case["cells"] == ["e2e", "timing"]
    for case in cases.values():
        if case["layer"] != "e2e":
            assert case["timing"] is False, case["key"]


def test_kinds_cases_follow_the_onnx_io_kinds_scenarios(fixture):
    kinds = json.loads(KINDS.read_text(encoding="utf-8"))
    expected = set()
    for kind in kinds["cases"]:
        if kind["expect"] != "audio":
            continue
        for scenario in kind["expected_feed"]:
            expected.add((f"kinds/{kind['name']}", scenario))
    got = {
        (case["model"], case["scenario"])
        for case in fixture["cases"]
        if case["group"] == "kinds" and case.get("scenario")
    }
    assert got == expected
    for case in fixture["cases"]:
        if case["group"] != "kinds" or not case.get("scenario"):
            continue
        cells = {"default": ["load", "fixed_ids"]}.get(case["scenario"], ["speaker"])
        assert case["cells"] == cells, case["key"]


def test_kinds_inputs_match_the_declared_feed(fixture):
    kinds = {
        f"kinds/{k['name']}": k
        for k in json.loads(KINDS.read_text(encoding="utf-8"))["cases"]
    }
    for case in fixture["cases"]:
        if case["group"] != "kinds" or not case.get("scenario"):
            continue
        kind = kinds[case["model"]]
        feed = kind["expected_feed"][case["scenario"]]
        given = case["input"]
        if "lid" in feed:
            assert given["language_id"] == feed["lid"]["fill"], case["key"]
        else:
            assert given["language_id"] is None, case["key"]
        if case["scenario"] == "with_speaker_id_1":
            assert given["speaker_id"] == 1
        else:
            assert given["speaker_id"] is None, case["key"]
        if case["scenario"] == "with_embedding":
            width = kind["speaker_embedding_width"]
            assert len(given["speaker_embedding"]) == width
            assert (
                given["speaker_embedding"]
                == [feed["speaker_embedding"]["fill"]] * width
            )
        else:
            assert given["speaker_embedding"] is None, case["key"]


def test_zero_shot_cases_use_the_test_speaker(cases):
    import numpy as np

    embedding = np.load(REPO_ROOT / "test/models/test_speaker.npy").tolist()
    plain = cases["zero-shot-speaker"]
    negated = cases["zero-shot-speaker-negated"]
    assert plain["model"] == negated["model"] == "zero-shot-test"
    assert plain["input"]["speaker_embedding"] == pytest.approx(embedding)
    assert negated["input"]["speaker_embedding"] == pytest.approx(
        [-x for x in embedding]
    )
    assert plain["input"]["language_id"] is None  # the graph has no lid
    assert plain["cells"] == ["fixed_ids", "speaker"]


def test_models_are_pinned_by_hash(fixture):
    for key, model in fixture["models"].items():
        assert model["model_sha256"] == _sha256(REPO_ROOT / model["model"]), key
        assert model["config_sha256"] == _sha256(REPO_ROOT / model["config"]), key
        config = json.loads((REPO_ROOT / model["config"]).read_text(encoding="utf-8"))
        assert model["sample_rate"] == config["audio"]["sample_rate"], key
    used = {case["model"] for case in fixture["cases"]}
    assert used == set(fixture["models"])


def test_sources_are_pinned_by_hash(fixture):
    assert fixture["sources"]
    for path, digest in fixture["sources"].items():
        assert digest == _sha256(REPO_ROOT / path), path


def test_ids_fit_their_model(fixture):
    for case in fixture["cases"]:
        if case["layer"] != "fixed_ids":
            continue
        model = fixture["models"][case["model"]]
        config = json.loads((REPO_ROOT / model["config"]).read_text(encoding="utf-8"))
        ids = case["input"]["phoneme_ids"]
        assert ids[0] == 1 and ids[-1] in (2, 3), case["key"]  # BOS ... EOS
        assert max(ids) < config["num_symbols"], case["key"]


def test_controls_reference_cases_of_their_model(fixture, cases):
    inputs = {"lid", "sid", "speaker_embedding", "prosody"}
    assert fixture["controls"]
    for control in fixture["controls"]:
        assert control["input"] in inputs
        assert control["check"] == f"sensitivity:{control['input']}"
        assert control["expect"] in {"differs", "identical"}
        assert control["reason"]
        a, b = cases[control["a"]], cases[control["b"]]
        assert a["model"] == b["model"] == control["model"], control["key"]
        assert a["input"] != b["input"], control["key"]


def test_controls_cover_the_plan(fixture):
    got = {(c["model"], c["input"], c["expect"]) for c in fixture["controls"]}
    assert ("kinds/zero-shot-multilingual-prosody", "lid", "differs") in got
    assert ("multilingual-test-medium", "lid", "identical") in got
    assert ("kinds/multilingual-prosody", "lid", "identical") in got
    assert (
        "kinds/zero-shot-multilingual-prosody",
        "speaker_embedding",
        "differs",
    ) in got
    assert ("zero-shot-test", "speaker_embedding", "differs") in got
    assert ("kinds/legacy-upstream-multispeaker", "sid", "differs") in got
    assert ("kinds/fixture-426-sid-mask", "sid", "differs") in got
    assert ("multilingual-test-medium", "prosody", "differs") in got


def test_control_only_cases_feed_no_cell(fixture):
    referenced = {c["a"] for c in fixture["controls"]} | {
        c["b"] for c in fixture["controls"]
    }
    for case in fixture["cases"]:
        if not case["cells"]:
            assert case["key"] in referenced, case["key"]


def test_generator_check_passes_on_the_committed_fixture():
    pytest.importorskip("pyopenjtalk")
    pytest.importorskip("pypinyin")
    pytest.importorskip("numpy")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_generator_check_fails_on_drift(tmp_path):
    pytest.importorskip("pyopenjtalk")
    pytest.importorskip("pypinyin")
    data = json.loads(FIXTURE.read_text(encoding="utf-8"))
    data["cases"][0]["input"]["phoneme_ids"][3] += 1
    drifted = tmp_path / "onnx_compat_cases.json"
    drifted.write_text(json.dumps(data), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check", "--output", str(drifted)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert result.returncode == 1
    assert "build_onnx_compat_cases.py" in result.stdout + result.stderr


def test_generator_rejects_an_unknown_phoneme():
    pytest.importorskip("pyopenjtalk")
    module = _load_script()
    with pytest.raises(KeyError):
        module.training_ids("Hello.", "en", {"_": [0], "^": [1], "$": [2]})


def test_training_ids_match_the_training_side_encoder():
    """The generator's helper is piper_train.preprocess's steps."""
    pytest.importorskip("pyopenjtalk")
    module = _load_script()
    config = json.loads(
        (REPO_ROOT / "test/models/multilingual-test-medium.onnx.json").read_text(
            encoding="utf-8"
        )
    )
    ids, prosody = module.training_ids(
        "こんにちは、今日はいい天気ですね。", "ja", config["phoneme_id_map"]
    )
    line = json.loads(DETERMINISTIC.read_text(encoding="utf-8").splitlines()[0])
    assert ids == line["phoneme_ids"]
    assert len(prosody) == len(ids)
