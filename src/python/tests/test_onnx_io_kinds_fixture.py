"""tests/fixtures/onnx_io_kinds/ agrees with docs/spec/onnx-io-signature.toml.

The runtimes' tests synthesize every case of cases.json to check that they
feed exactly the inputs each kind declares ([runtime_feed]). These tests make
sure the fixture they read says what the models are: each model matches its
spec kind (or deviates from it in exactly the stated way), cases.json lists
the inputs / outputs the graph declares, expected_feed follows the rules, and
the configs carry the quirks the cases name.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit

onnx = pytest.importorskip("onnx")

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds"
CASES = json.loads((FIXTURE_DIR / "cases.json").read_text(encoding="utf-8"))
SPEC = tomllib.loads(
    (REPO_ROOT / "docs" / "spec" / "onnx-io-signature.toml").read_text(encoding="utf-8")
)
VARIANTS = {v["name"]: v for v in SPEC["variants"]}


def _load_checker():
    path = REPO_ROOT / "scripts" / "check_onnx_inputs.py"
    spec = importlib.util.spec_from_file_location("check_onnx_inputs_kinds", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_onnx_inputs_kinds"] = module
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


def test_spec_points_at_this_fixture():
    feed = SPEC["runtime_feed"]
    assert feed["fixture"] == "tests/fixtures/onnx_io_kinds/cases.json"
    assert (REPO_ROOT / feed["fixture_builder"]).is_file()
    assert CASES["generated_by"] == feed["fixture_builder"]
    assert feed["audio_dtype_error"].startswith("piper-plus: output: ")


def test_case_names_are_unique():
    names = [case["name"] for case in CASES["cases"]]
    assert len(names) == len(set(names))


def test_extra_repository_models_match_their_kind():
    for kind, path in CASES["extra_cases_in_repo"].items():
        ok, msg = checker.check_signature(REPO_ROOT / path, variant=kind)
        assert ok, msg


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda c: c["name"])
def test_case_describes_its_model(case):
    model_path = REPO_ROOT / case["model"]
    assert model_path.is_file(), case["model"]
    assert model_path.stat().st_size <= 2048 * 1024, case["model"]
    assert (REPO_ROOT / case["config"]).is_file(), case["config"]
    sig = checker.read_signature(model_path)
    assert {k: {"dtype": d, "shape": s} for k, (d, s) in sig["inputs"].items()} == case[
        "inputs"
    ]
    assert {
        k: {"dtype": d, "shape": s} for k, (d, s) in sig["outputs"].items()
    } == case["outputs"]
    model = onnx.load(str(model_path), load_external_data=False)
    assert [v.name for v in model.graph.output] == case["output_order"]

    emb = case["inputs"].get("speaker_embedding")
    assert case["speaker_embedding_dim"] == (emb["shape"][1] if emb else None)
    config = json.loads((REPO_ROOT / case["config"]).read_text(encoding="utf-8"))
    config_dim = config.get("speaker_embedding_dim")
    assert case.get("config_speaker_embedding_dim") == config_dim
    if emb:
        # [speaker_embedding.resolution] (PR #1418): the graph's static
        # width, else config.json speaker_embedding_dim, else the load fails
        # (dim-unknown); no width is assumed.
        declared = emb["shape"][1]
        width = declared if isinstance(declared, int) else config_dim
        assert case["speaker_embedding_width"] == width
        if width is None:
            assert case["expect"] == "load-error"
            assert case["error"] == "speaker-embedding-dim-unknown"
            assert "wrong_dim_width" not in case
        else:
            assert case["wrong_dim_width"] != width
    else:
        assert case["speaker_embedding_width"] is None
    assert (case["language_id"] is not None) == ("lid" in case["inputs"])

    if case["kind"] is not None:
        ok, msg = checker.check_signature(model_path, variant=case["kind"])
        assert ok, msg
        assert set(case["inputs"]) == set(VARIANTS[case["kind"]]["inputs"])
        assert case["base_kind"] is None
    else:
        # One deviation from a real kind; the checker must refuse the model.
        assert case["base_kind"] in VARIANTS
        assert case["deviation"]
        ok, _ = checker.check_signature(model_path, variant=case["base_kind"])
        assert not ok
    if case["expect"] in ("error", "load-error"):
        assert case["error"] in CASES["errors"]
    else:
        assert case["expect"] == "audio"
        assert "error" not in case
    # A load-error case has nothing to feed: the voice does not load.
    assert ("expected_feed" in case) == (case["expect"] != "load-error")


def test_error_messages_match_the_contract():
    feed = SPEC["runtime_feed"]
    assert CASES["errors"]["output-dtype"] == feed["audio_dtype_error"]
    assert CASES["errors"]["output-missing"] == feed["audio_missing_error"]
    assert (
        CASES["errors"]["speaker-embedding-wrong-dim"]
        == feed["speaker_embedding_width_error"]
    )
    assert CASES["warnings"]["durations-dtype"] == feed["durations_dtype_warning"]
    assert (
        CASES["errors"]["speaker-embedding-dim-unknown"]
        == "piper-plus: speaker_embedding: dim-unknown"
    )
    inference = tomllib.loads(
        (REPO_ROOT / "docs" / "spec" / "inference-input-contract.toml").read_text(
            encoding="utf-8"
        )
    )
    codes = inference["speaker_embedding"]["error_codes"]
    assert feed["speaker_embedding_width_error"] == codes["prefix"] + "wrong-dim"
    assert "wrong-dim" in codes["codes"]


def _fed(desc: dict):
    np = pytest.importorskip("numpy")
    if "fill" in desc:
        return np.full(desc["shape"], desc["fill"], dtype=desc["dtype"])
    return np.array(desc["values"], dtype=desc["dtype"]).reshape(desc["shape"])


_FEED_CASES = [c for c in CASES["cases"] if c["expect"] != "load-error"]
_LOAD_ERROR_CASES = [c for c in CASES["cases"] if c["expect"] == "load-error"]


@pytest.mark.parametrize("case", _FEED_CASES, ids=lambda c: c["name"])
def test_expected_feed_follows_the_rules(case):
    """expected_feed agrees with [runtime_feed], independent of ort_utils."""
    inputs = case["inputs"]
    conditioning = {"sid", "lid", "speaker_embedding", "speaker_embedding_mask"}
    width = case["speaker_embedding_width"]
    scenarios = case["expected_feed"]
    assert ("with_embedding" in scenarios) == ("speaker_embedding" in inputs)
    assert ("with_speaker_id_1" in scenarios) == ("sid" in inputs)
    for scenario, feed in scenarios.items():
        assert set(feed) == conditioning & set(inputs), scenario
        for name, desc in feed.items():
            assert desc["dtype"] == inputs[name]["dtype"], (scenario, name)
        if "sid" in feed:
            sid = 1 if scenario == "with_speaker_id_1" else 0
            assert _fed(feed["sid"]).tolist() == [sid]
        if "lid" in feed:
            assert _fed(feed["lid"]).tolist() == [case["language_id"]]
        if "speaker_embedding" in feed:
            emb = _fed(feed["speaker_embedding"])
            assert emb.shape == (1, width)
            if scenario == "with_embedding":
                assert abs(float((emb**2).sum()) - 1.0) < 1e-5
            else:
                assert not emb.any()
        if "speaker_embedding_mask" in feed:
            mask = 1 if scenario == "with_embedding" else 0
            assert _fed(feed["speaker_embedding_mask"]).tolist() == [[mask]]


def test_config_quirks_are_in_the_configs():
    by_name = {case["name"]: case for case in CASES["cases"]}
    for case in CASES["cases"]:
        config = json.loads((REPO_ROOT / case["config"]).read_text(encoding="utf-8"))
        assert config["num_speakers"] == case["config_num_speakers"]
        assert ("language_id_map" in config) == case["config_has_language_id_map"]
        assert ("num_languages" in config) == case["config_has_language_id_map"]
    single = by_name["sid-single-speaker-config"]
    assert single["config_num_speakers"] == 1 and "sid" in single["inputs"]
    no_map = by_name["lid-without-language-map"]
    assert not no_map["config_has_language_id_map"] and "lid" in no_map["inputs"]
    assert no_map["language"] is None and no_map["language_id"] == 0


def test_fixture_covers_the_kinds_runtimes_disagreed_on():
    """Mask-less zero-shot, 256 + mask, sid + mask, lid-only, legacy sid, fp16,
    reversed outputs, config gates, symbolic width, int64 durations, no output."""
    by_name = {case["name"]: case for case in CASES["cases"]}
    zs = by_name["zero-shot-multilingual-prosody"]["inputs"]
    assert "speaker_embedding" in zs and "speaker_embedding_mask" not in zs
    assert "lid" in zs
    assert (
        by_name["v1.12-voice-cloning-multilingual-prosody"]["speaker_embedding_dim"]
        == 256
    )
    sid_mask = by_name["fixture-426-sid-mask"]["inputs"]
    assert {"sid", "speaker_embedding", "speaker_embedding_mask"} <= set(sid_mask)
    upstream = by_name["legacy-upstream-multispeaker"]
    assert "durations" not in upstream["outputs"]
    assert upstream["inputs"]["sid"]["shape"] == [1]
    assert by_name["fp16-output"]["outputs"]["output"]["dtype"] == "float16"
    assert by_name["fp16-output"]["error"] == "output-dtype"
    assert by_name["reversed-output-order"]["output_order"] == ["durations", "output"]
    assert isinstance(by_name["symbolic-embedding-width"]["speaker_embedding_dim"], str)
    assert by_name["symbolic-embedding-width"]["speaker_embedding_width"] == 192
    assert by_name["symbolic-embedding-width"]["config_speaker_embedding_dim"] == 192
    no_dim = by_name["symbolic-embedding-width-no-config-dim"]
    assert no_dim["inputs"] == by_name["symbolic-embedding-width"]["inputs"]
    assert no_dim["speaker_embedding_width"] is None
    assert no_dim["expect"] == "load-error"
    durations = by_name["int64-durations"]
    assert durations["outputs"]["durations"]["dtype"] == "int64"
    assert durations["expect"] == "audio" and durations["durations"] == "absent"
    assert durations["warning"] == "durations-dtype"
    missing = by_name["missing-output"]
    assert "output" not in missing["outputs"] and missing["error"] == "output-missing"


@pytest.mark.inference
@pytest.mark.parametrize("case", _LOAD_ERROR_CASES, ids=lambda c: c["name"])
def test_load_error_case_is_refused_by_the_reference(case):
    """The training-side reference (piper_train.ort_utils, the rule every
    runtime follows) refuses the model when it loads; the graph itself runs
    with the width it was exported with (192), so the refusal comes from the
    missing config.json key, not from the model."""
    np = pytest.importorskip("numpy")
    ort = pytest.importorskip("onnxruntime")
    from piper_train import ort_utils  # noqa: PLC0415

    session = ort.InferenceSession(
        str(REPO_ROOT / case["model"]), providers=["CPUExecutionProvider"]
    )
    config = json.loads((REPO_ROOT / case["config"]).read_text(encoding="utf-8"))
    with pytest.raises(ValueError) as excinfo:
        ort_utils.resolve_session_speaker_embedding_dim(session, config)
    assert str(excinfo.value).startswith(CASES["errors"][case["error"]])
    ids = CASES["phoneme_ids"]
    feed = {
        "input": np.array([ids], dtype=np.int64),
        "input_lengths": np.array([len(ids)], dtype=np.int64),
        "scales": np.array([0.667, 1.0, 0.8], dtype=np.float32),
        "speaker_embedding": np.zeros((1, 192), dtype=np.float32),
        "lid": np.array([case["language_id"]], dtype=np.int64),
        "prosody_features": np.zeros((1, len(ids), 3), dtype=np.int64),
    }
    assert set(feed) == set(case["inputs"])
    assert session.run(None, feed)[0].size > 0


@pytest.mark.inference
@pytest.mark.parametrize("case", _FEED_CASES, ids=lambda c: c["name"])
def test_case_runs_with_the_declared_feed(case):
    """Feeding exactly expected_feed runs; the reference for runtimes."""
    np = pytest.importorskip("numpy")
    ort = pytest.importorskip("onnxruntime")
    session = ort.InferenceSession(
        str(REPO_ROOT / case["model"]), providers=["CPUExecutionProvider"]
    )
    ids = CASES["phoneme_ids"]
    base = {
        "input": np.array([ids], dtype=np.int64),
        "input_lengths": np.array([len(ids)], dtype=np.int64),
        "scales": np.array([0.667, 1.0, 0.8], dtype=np.float32),
    }
    if "prosody_features" in case["inputs"]:
        base["prosody_features"] = np.zeros((1, len(ids), 3), dtype=np.int64)
    for scenario, conditioning in case["expected_feed"].items():
        feed = {**base, **{k: _fed(v) for k, v in conditioning.items()}}
        outputs = dict(zip(case["output_order"], session.run(None, feed), strict=True))
        if case.get("error") == "output-missing":
            assert "output" not in outputs
            continue
        audio = outputs["output"]
        assert audio.size > 0, scenario
        assert audio.dtype == np.dtype(case["outputs"]["output"]["dtype"])
        if "durations" in outputs:
            expected = case["outputs"]["durations"]["dtype"]
            assert outputs["durations"].dtype == np.dtype(expected)
    inputs = case["inputs"]
    feed = {**base, **{k: _fed(v) for k, v in case["expected_feed"]["default"].items()}}
    if "speaker_embedding_mask" not in inputs and "speaker_embedding" in inputs:
        # A mask fed to a graph that does not declare it is an error: what
        # the runtimes did before (onnx-io-signature.toml [runtime_feed]).
        with pytest.raises(Exception, match="speaker_embedding_mask"):
            session.run(
                None, {**feed, "speaker_embedding_mask": np.zeros((1, 1), np.int64)}
            )
    if case["name"] == "symbolic-embedding-width":
        # The symbolic axis does not mean any width works: the graph needs 192.
        with pytest.raises(Exception):  # noqa: B017 - onnxruntime error types vary
            session.run(
                None, {**feed, "speaker_embedding": np.zeros((1, 256), np.float32)}
            )
