"""The ONNX graphs piper-plus ships match docs/spec/onnx-io-signature.toml.

Issue #1442. The spec pins, per model kind, the input / output names, dtype,
rank, dynamic axes and opset. These tests check that

* the spec is self-consistent and agrees with onnx-export-contract.toml and
  ``export_onnx.OPSET_VERSION``;
* ``export_onnx.py`` -- run end to end on a tiny checkpoint, FP16 on as by
  default -- writes the kind the spec says for each configuration;
* the ONNX files in ``test/models/`` and the Issue #426 fixture builder match
  the kind the spec says they are;
* every kind that claims evidence really is exercised here.
"""

from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit

onnx = pytest.importorskip("onnx")

REPO_ROOT = Path(__file__).resolve().parents[3]
SPEC_PATH = REPO_ROOT / "docs" / "spec" / "onnx-io-signature.toml"
EXPORT_CONTRACT = REPO_ROOT / "docs" / "spec" / "onnx-export-contract.toml"
SPEC = tomllib.loads(SPEC_PATH.read_text(encoding="utf-8"))
VARIANTS = {v["name"]: v for v in SPEC["variants"]}


def _load_checker():
    path = REPO_ROOT / "scripts" / "check_onnx_inputs.py"
    spec = importlib.util.spec_from_file_location("check_onnx_inputs", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_onnx_inputs"] = module
    spec.loader.exec_module(module)
    return module


checker = _load_checker()


# export_onnx.py configurations -> the kind the spec says they export.
# VitsModel keyword arguments on top of _TINY.
EXPORT_CONFIGS = {
    "single-speaker": {"num_speakers": 1, "num_languages": 1, "prosody_dim": 0},
    "single-speaker-prosody": {
        "num_speakers": 1,
        "num_languages": 1,
        "prosody_dim": 16,
    },
    "multilingual": {"num_speakers": 1, "num_languages": 2, "prosody_dim": 0},
    "multilingual-prosody": {"num_speakers": 1, "num_languages": 2, "prosody_dim": 16},
    "zero-shot": {"num_speakers": 2, "num_languages": 1, "prosody_dim": 0},
    "zero-shot-prosody": {"num_speakers": 2, "num_languages": 1, "prosody_dim": 16},
    "zero-shot-multilingual": {"num_speakers": 2, "num_languages": 2, "prosody_dim": 0},
    "zero-shot-multilingual-prosody": {
        "num_speakers": 2,
        "num_languages": 2,
        "prosody_dim": 16,
    },
}

_TINY = {
    "num_symbols": 40,
    "dataset": None,
    "upsample_rates": (4, 4),
    "upsample_initial_channel": 32,
    "upsample_kernel_sizes": (16, 16),
    "hidden_channels": 32,
    "inter_channels": 32,
    "filter_channels": 64,
    "n_layers": 1,
    "gin_channels": 32,
    "use_wavlm_discriminator": False,
}


def _evidence(kind: str) -> dict[str, str]:
    """``{evidence: variant}`` for every verified_by entry starting with kind:."""
    found = {}
    for variant in SPEC["variants"]:
        for entry in variant.get("verified_by", []):
            prefix, _, value = entry.partition(":")
            if prefix == kind:
                found[value] = variant["name"]
    return found


def _manifest_files() -> set[str]:
    """``<model>/<filename>`` of docs/spec/model-sha256-manifest.toml."""
    manifest = tomllib.loads(
        (REPO_ROOT / "docs/spec/model-sha256-manifest.toml").read_text(encoding="utf-8")
    )
    return {
        f"{model['name']}/{artifact['filename']}"
        for model in manifest["models"]
        for artifact in model.get("artifacts", [])
    }


# --------------------------------------------------------------------------
# The spec itself
# --------------------------------------------------------------------------


class TestSpec:
    def test_opset_agrees_with_export_contract_and_exporter(self):
        contract = tomllib.loads(EXPORT_CONTRACT.read_text(encoding="utf-8"))
        assert SPEC["graph"]["opset"] == contract["opset"]["main_tts_model"]
        source = (REPO_ROOT / "src/python/piper_train/export_onnx.py").read_text(
            encoding="utf-8"
        )
        assert f"OPSET_VERSION = {SPEC['graph']['opset']}\n" in source

    def test_kinds_name_defined_tensors(self):
        for variant in SPEC["variants"]:
            names = set(variant["inputs"]) | set(variant["outputs"])
            assert names <= set(SPEC["tensors"]), variant["name"]
            assert set(variant.get("overrides", {})) <= names, variant["name"]
            assert len(variant["inputs"]) == len(set(variant["inputs"]))

    def test_tensor_entries_are_well_formed(self):
        for name, tensor in SPEC["tensors"].items():
            assert tensor["dtype"] in checker.DTYPE_NAMES.values(), name
            assert tensor["shape"], name
            for axis in tensor["shape"]:
                assert isinstance(axis, (int, str)) and not isinstance(axis, bool)

    def test_kind_names_are_unique(self):
        assert len(VARIANTS) == len(SPEC["variants"])

    def test_no_two_kinds_are_identical(self):
        seen = {}
        for variant in SPEC["variants"]:
            key = repr(checker.expected_signature(SPEC, variant))
            assert key not in seen, f"{variant['name']} == {seen.get(key)}"
            seen[key] = variant["name"]

    def test_every_kind_has_evidence_or_says_why_not(self):
        for variant in SPEC["variants"]:
            name = variant["name"]
            status = variant["status"]
            assert status in {"verified", "manual", "unverified"}, name
            if status == "verified":
                assert variant.get("verified_by"), name
            else:
                assert not variant.get("verified_by"), name
            if status == "manual":
                assert variant.get("checked"), name
            if status == "unverified":
                assert variant.get("reason"), name
                assert not variant.get("checked"), name
            for entry in variant.get("checked", []):
                if entry.startswith("manifest:"):
                    ref = entry.removeprefix("manifest:").split(" ", 1)[0]
                    assert ref in _manifest_files(), entry
                else:
                    assert entry.startswith("https://") and "sha256=" in entry, entry
            for entry in variant.get("verified_by", []):
                assert entry.partition(":")[0] in {
                    "export",
                    "artifact",
                    "fixture",
                    "ci",
                }, entry

    def test_ci_evidence_runs_the_checker_on_that_kind(self):
        """A ci:<workflow> claim means the workflow checks the kind and
        re-runs when the spec or the checker changes."""
        claims = [
            (entry.partition(":")[2], variant["name"])
            for variant in SPEC["variants"]
            for entry in variant.get("verified_by", [])
            if entry.startswith("ci:")
        ]
        assert claims
        for workflow, kind in claims:
            text = (REPO_ROOT / workflow).read_text(encoding="utf-8")
            assert "scripts/check_onnx_inputs.py" in text, workflow
            assert f"--variant {kind}" in text, (workflow, kind)
            for path in (
                "docs/spec/onnx-io-signature.toml",
                "scripts/check_onnx_inputs.py",
            ):
                assert f"'{path}'" in text, (workflow, path)

    def test_export_evidence_is_exactly_what_these_tests_export(self):
        claimed = _evidence("export")
        assert claimed == {name: name for name in EXPORT_CONFIGS}

    def test_artifact_and_fixture_evidence_exists(self):
        for path in [*_evidence("artifact"), *_evidence("fixture")]:
            assert (REPO_ROOT / path).is_file(), path

    def test_export_contract_prose_uses_the_spec_dtypes(self):
        """onnx-export-contract.toml [tensor_names] states the same dtypes."""
        contract = tomllib.loads(EXPORT_CONTRACT.read_text(encoding="utf-8"))
        prose = {
            **contract["tensor_names"]["inputs"],
            **contract["tensor_names"]["outputs"],
        }
        for name, text in prose.items():
            dtype = SPEC["tensors"][name]["dtype"]
            assert f"({dtype}" in text, f"{name}: {text!r} does not say {dtype}"


# --------------------------------------------------------------------------
# Real graphs
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "kind"), sorted(_evidence("artifact").items()), ids=str
)
def test_repository_model_matches_its_kind(path, kind):
    onnx_path = REPO_ROOT / path
    ok, msg = checker.check_signature(onnx_path, variant=kind)
    assert ok, msg
    ok, msg = checker.check_signature(onnx_path)
    assert ok, msg
    assert f"'{kind}'" in msg, msg


def _export(tmp_path: Path, config: dict, *extra: str) -> Path:
    torch = pytest.importorskip("torch")
    pl = pytest.importorskip("pytorch_lightning")
    from piper_train import export_onnx
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(0)
    model = VitsModel(**_TINY, **config)
    checkpoint = tmp_path / "model.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
        },
        checkpoint,
    )
    output = tmp_path / "model.onnx"
    argv = sys.argv
    sys.argv = ["export_onnx", str(checkpoint), str(output), *extra]
    try:
        export_onnx.main()
    finally:
        sys.argv = argv
    assert output.is_file(), "export_onnx.main() wrote no model"
    return output


@pytest.mark.inference
@pytest.mark.parametrize("kind", sorted(EXPORT_CONFIGS))
def test_export_writes_the_kind_the_spec_names(tmp_path, kind):
    """export_onnx.py with its defaults (stochastic, FP16) for each config."""
    onnx_path = _export(tmp_path, EXPORT_CONFIGS[kind])
    model = onnx.load(str(onnx_path))
    # FP16 really ran: the weights are half precision, the I/O is not.
    assert any(
        init.data_type == onnx.TensorProto.FLOAT16 for init in model.graph.initializer
    )
    ok, msg = checker.check_signature(onnx_path)
    assert ok, msg
    assert f"'{kind}'" in msg, msg


@pytest.mark.inference
def test_fp32_deterministic_export_has_the_same_signature(tmp_path):
    onnx_path = _export(
        tmp_path,
        EXPORT_CONFIGS["multilingual-prosody"],
        "--no-fp16",
        "--no-stochastic",
    )
    model = onnx.load(str(onnx_path))
    assert not any(
        init.data_type == onnx.TensorProto.FLOAT16 for init in model.graph.initializer
    )
    ok, msg = checker.check_signature(onnx_path, variant="multilingual-prosody")
    assert ok, msg


@pytest.mark.inference
@pytest.mark.parametrize(
    ("script", "kind"), sorted(_evidence("fixture").items()), ids=str
)
def test_fixture_builder_writes_its_kind(tmp_path, script, kind):
    pytest.importorskip("torch")
    path = REPO_ROOT / script
    spec = importlib.util.spec_from_file_location("onnx_fixture_builder", path)
    assert spec and spec.loader
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    onnx_path = builder.build_speaker_embedding_fixture(tmp_path / "model.onnx")
    ok, msg = checker.check_signature(onnx_path, variant=kind)
    assert ok, msg
