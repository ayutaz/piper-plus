"""The ONNX graphs piper-plus ships match docs/spec/onnx-io-signature.toml.

Issue #1442. The spec pins, per model kind, the input / output names, dtype,
rank, dynamic axes and opset. These tests check that

* the spec is self-consistent and agrees with onnx-export-contract.toml and
  ``export_onnx.OPSET_VERSION``;
* ``export_onnx.py`` -- run end to end on a tiny checkpoint, FP16 on as by
  default -- writes the kind the spec says for each configuration;
* the ONNX files in ``test/models/`` and the Issue #426 fixture builder match
  the kind the spec says they are;
* every kind that claims evidence really is exercised here;
* the kind-independent graph rules ([graph] operators, domains, IR version;
  [precision]) are exactly what the exporters write, and the streaming
  encoder / decoder of ``export_onnx_streaming.py`` match their kinds.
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

# export_onnx_streaming.py configurations (the encoder's optional inputs and
# g, the decoder's g). Values are EXPORT_CONFIGS keys.
STREAMING_EXPORT_CONFIGS = (
    "single-speaker",
    "single-speaker-prosody",
    "multilingual",
    "zero-shot-multilingual-prosody",
)

EVIDENCE_PREFIXES = {"export", "export-streaming", "artifact", "fixture", "ci"}
PRECISION_STATUSES = {"supported", "unsupported", "untested", "n/a"}
RUNTIMES = ["python-runtime", "rust", "go", "csharp", "cpp", "wasm"]
CASES = REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds" / "cases.json"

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
            names = (
                set(variant["inputs"])
                | set(variant["outputs"])
                | set(variant.get("optional_inputs", []))
                | set(variant.get("optional_outputs", []))
            )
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
                assert entry.partition(":")[0] in EVIDENCE_PREFIXES, entry

    def test_ci_evidence_runs_the_checker_on_that_kind(self):
        """A ci:<workflow> claim means the workflow checks the kind and
        re-runs when the spec or the checker changes. The kind is named in
        the workflow (``--variant <kind>``) or printed by
        ``public_base_runtime.py variants`` that the workflow loops over."""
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
            looped = (
                _public_base_variants()
                if "scripts/public_base_runtime.py variants" in text
                and '--variant "$variant"' in text
                else set()
            )
            assert f"--variant {kind}" in text or kind in looped, (workflow, kind)
            for path in (
                "docs/spec/onnx-io-signature.toml",
                "scripts/check_onnx_inputs.py",
            ):
                assert f"'{path}'" in text, (workflow, path)

    def test_export_evidence_is_exactly_what_these_tests_export(self):
        claimed = _evidence("export")
        assert claimed == {name: name for name in EXPORT_CONFIGS}

    def test_streaming_evidence_is_exactly_what_these_tests_export(self):
        for kind in ("streaming-encoder", "streaming-decoder"):
            claimed = [
                e.partition(":")[2]
                for e in VARIANTS[kind]["verified_by"]
                if e.startswith("export-streaming:")
            ]
            assert sorted(claimed) == sorted(STREAMING_EXPORT_CONFIGS), kind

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

    # ---- kinds that optional inputs / outputs, and the streaming ABI ----

    def test_kind_abi_and_optional_tensors(self):
        for variant in SPEC["variants"]:
            name = variant["name"]
            abi = variant.get("abi", "tts")
            assert abi in {"tts", "streaming-encoder", "streaming-decoder"}, name
            optional_in = variant.get("optional_inputs", [])
            optional_out = variant.get("optional_outputs", [])
            assert set(optional_in) <= set(SPEC["tensors"]), name
            assert set(optional_out) <= set(SPEC["tensors"]), name
            assert not set(optional_in) & set(variant["inputs"]), name
            assert not set(optional_out) & set(variant["outputs"]), name
            # Only the streaming graphs have optional tensors: a TTS kind is
            # one exact name set, which the runtimes' feeds depend on.
            if abi == "tts":
                assert not optional_in and not optional_out, name
                assert not variant.get("declared_iff_any"), name
            for output, inputs in variant.get("declared_iff_any", {}).items():
                assert output in optional_out, name
                assert set(inputs) <= set(optional_in), name
            assert set(variant.get("default_inputs", [])) <= set(variant["inputs"])

    def test_streaming_kinds_are_the_two_graphs(self):
        streaming = {
            v["name"]: v["abi"]
            for v in SPEC["variants"]
            if v.get("abi", "tts") != "tts"
        }
        # abi names the graph (the kind name may change; the role does not).
        assert streaming == {
            "streaming-encoder": "streaming-encoder",
            "streaming-decoder": "streaming-decoder",
        }

    def test_runtimes_never_load_a_streaming_kind(self):
        """cases.json (the runtimes' fixture) holds TTS kinds only."""
        import json

        cases = json.loads(CASES.read_text(encoding="utf-8"))
        for case in cases["cases"]:
            for key in ("kind", "base_kind"):
                if case.get(key):
                    assert VARIANTS[case[key]].get("abi", "tts") == "tts", case

    def test_fixed_axis_labels(self):
        """'fixed:<label>' marks a fixed axis whose size the model decides."""
        for name, tensor in SPEC["tensors"].items():
            for axis in tensor["shape"]:
                if isinstance(axis, str) and axis.startswith("fixed:"):
                    assert axis.removeprefix("fixed:"), name

    # ---- [graph]: operators, domains, IR version ----

    def test_graph_rule_lists_are_well_formed(self):
        graph = SPEC["graph"]
        for key in ("ops", "legacy_ops"):
            ops = graph[key]
            assert ops == sorted(ops) and len(ops) == len(set(ops)), key
        assert not set(graph["ops"]) & set(graph["legacy_ops"])
        assert graph["domains"] == ["ai.onnx"]
        assert isinstance(graph["ir_version_max"], int)
        assert graph["ir_version_max"] >= 4

    def test_no_quantization_operator_is_allowed(self):
        quant = set(SPEC["precision"]["quantization_ops"])
        assert quant
        assert not quant & (
            set(SPEC["graph"]["ops"]) | set(SPEC["graph"]["legacy_ops"])
        )

    def test_legacy_ops_are_in_a_repository_model(self):
        """Each legacy op is in a checked-in older export, so the list does
        not keep ops nothing uses."""
        seen = set()
        for path in _evidence("artifact"):
            seen |= _default_domain_ops(REPO_ROOT / path)
        assert set(SPEC["graph"]["legacy_ops"]) <= seen

    # ---- [precision] ----

    def test_precision_table_is_well_formed(self):
        precision = SPEC["precision"]
        assert precision["runtimes"] == RUNTIMES
        names = [form["name"] for form in precision["forms"]]
        assert len(names) == len(set(names))
        for form in precision["forms"]:
            name = form["name"]
            assert set(form["runtimes"]) == set(RUNTIMES), name
            assert set(form["runtimes"].values()) <= PRECISION_STATUSES, name
            assert form["checker"] in {"accept", "reject"}, name
            statuses = set(form["runtimes"].values())
            if form["checker"] == "accept":
                # The checker passes it: no runtime may be known to fail it.
                assert "unsupported" not in statuses, name
                assert "supported" in statuses, name
            else:
                assert "supported" not in statuses, name
                assert form.get("reason"), name
            if statuses - {"supported"}:
                assert form.get("reason"), name
            assert form.get("evidence") or form["checker"] == "reject", name
            for dtype in [*form["weights"], form["io"]]:
                assert dtype in checker.DTYPE_NAMES.values(), (name, dtype)

    def test_precision_evidence_exists(self):
        import json

        case_names = {
            c["name"] for c in json.loads(CASES.read_text(encoding="utf-8"))["cases"]
        }
        for form in SPEC["precision"]["forms"]:
            for entry in form.get("evidence", []):
                prefix, _, value = entry.partition(":")
                value = value.split(" ", 1)[0]
                if prefix in {"artifact", "fixture", "ci"}:
                    assert (REPO_ROOT / value).is_file(), entry
                elif prefix == "case":
                    assert value in case_names, entry
                elif prefix == "export":
                    assert value in EXPORT_CONFIGS, entry
                else:
                    raise AssertionError(f"unknown evidence {entry}")

    def test_precision_forms_cover_the_export_and_the_rejections(self):
        forms = {f["name"]: f for f in SPEC["precision"]["forms"]}
        # FP32 and the FP16-weight export default are accepted.
        assert forms["fp32"]["checker"] == "accept"
        assert forms["fp16-weights"]["checker"] == "accept"
        assert forms["fp16-weights"]["weights"] == ["float16"]
        assert forms["fp16-weights"]["io"] == "float32"
        # FP16 graph I/O: every runtime refuses the float16 audio.
        assert forms["fp16-io"]["checker"] == "reject"
        assert set(forms["fp16-io"]["runtimes"].values()) == {"unsupported"}
        # Quantised models: nothing implements them.
        assert forms["int8"]["checker"] == "reject"
        assert set(forms["int8"]["runtimes"].values()) == {"n/a"}

    def test_checker_reads_the_precision_table(self):
        io, weights = checker.accepted_precision(SPEC)
        assert io == {"float32"}
        assert weights == {"float32", "float16"}


def _public_base_variants() -> set[str]:
    """Kinds ``scripts/public_base_runtime.py variants`` prints when every
    pinned public model was fetched (a dispatch or a push to dev)."""
    import contextlib
    import io
    import json
    import tempfile

    path = REPO_ROOT / "scripts" / "public_base_runtime.py"
    spec = importlib.util.spec_from_file_location("_public_base_runtime", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        record = {"public_models": {name: {} for name in module.PUBLIC_MODELS}}
        (workspace / "inputs.json").write_text(json.dumps(record), encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            module.variants(workspace)
    return {line.split("\t", 1)[0] for line in out.getvalue().splitlines() if line}


def _default_domain_ops(path: Path) -> set[str]:
    """op_type of every default-domain node, subgraphs included."""
    model = onnx.load(str(path), load_external_data=False)
    found = set()

    def walk(graph):
        for node in graph.node:
            if node.domain in ("", "ai.onnx"):
                found.add(node.op_type)
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    walk(attr.g)
                for sub in attr.graphs:
                    walk(sub)

    walk(model.graph)
    return found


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


def _checkpoint(tmp_path: Path, config: dict) -> Path:
    torch = pytest.importorskip("torch")
    pl = pytest.importorskip("pytorch_lightning")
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
    return checkpoint


def _run_main(module, *argv: str) -> None:
    saved = sys.argv
    sys.argv = [module.__name__, *argv]
    try:
        module.main()
    finally:
        sys.argv = saved


def _export(tmp_path: Path, config: dict, *extra: str) -> Path:
    from piper_train import export_onnx

    checkpoint = _checkpoint(tmp_path, config)
    output = tmp_path / "model.onnx"
    _run_main(export_onnx, str(checkpoint), str(output), *extra)
    assert output.is_file(), "export_onnx.main() wrote no model"
    return output


def _export_streaming(tmp_path: Path, config: dict) -> tuple[Path, Path]:
    from piper_train import export_onnx_streaming

    checkpoint = _checkpoint(tmp_path, config)
    out_dir = tmp_path / "streaming"
    _run_main(export_onnx_streaming, str(checkpoint), str(out_dir))
    encoder, decoder = out_dir / "encoder.onnx", out_dir / "decoder.onnx"
    assert encoder.is_file() and decoder.is_file()
    return encoder, decoder


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    """Exports made once per module: ``exports(kind)`` (export_onnx.py
    defaults), ``exports(kind, "fp32")`` (--no-fp16 --no-stochastic),
    ``exports(kind, "streaming")`` ((encoder, decoder))."""
    cache: dict = {}

    def get(kind: str, how: str = "default"):
        key = (kind, how)
        if key not in cache:
            tmp = tmp_path_factory.mktemp(f"{kind}-{how}")
            config = EXPORT_CONFIGS[kind]
            if how == "default":
                cache[key] = _export(tmp, config)
            elif how == "fp32":
                cache[key] = _export(tmp, config, "--no-fp16", "--no-stochastic")
            elif how == "streaming":
                cache[key] = _export_streaming(tmp, config)
            else:
                raise ValueError(how)
        return cache[key]

    return get


@pytest.mark.inference
@pytest.mark.parametrize("kind", sorted(EXPORT_CONFIGS))
def test_export_writes_the_kind_the_spec_names(exports, kind):
    """export_onnx.py with its defaults (stochastic, FP16) for each config."""
    onnx_path = exports(kind)
    model = onnx.load(str(onnx_path))
    # FP16 really ran: the weights are half precision, the I/O is not.
    assert any(
        init.data_type == onnx.TensorProto.FLOAT16 for init in model.graph.initializer
    )
    ok, msg = checker.check_signature(onnx_path)
    assert ok, msg
    assert f"'{kind}'" in msg, msg


@pytest.mark.inference
def test_fp32_deterministic_export_has_the_same_signature(exports):
    onnx_path = exports("multilingual-prosody", "fp32")
    model = onnx.load(str(onnx_path))
    assert not any(
        init.data_type == onnx.TensorProto.FLOAT16 for init in model.graph.initializer
    )
    ok, msg = checker.check_signature(onnx_path, variant="multilingual-prosody")
    assert ok, msg


@pytest.mark.inference
@pytest.mark.parametrize("kind", STREAMING_EXPORT_CONFIGS)
def test_streaming_export_writes_the_streaming_kinds(exports, kind):
    """export_onnx_streaming.py: encoder.onnx and decoder.onnx (FP32; the
    streaming export has no FP16 step)."""
    encoder, decoder = exports(kind, "streaming")
    for path, variant in (
        (encoder, "streaming-encoder"),
        (decoder, "streaming-decoder"),
    ):
        ok, msg = checker.check_signature(path, variant=variant)
        assert ok, msg
        ok, msg = checker.check_signature(path)
        assert ok, msg
        assert f"'{variant}'" in msg, msg
    # The encoder declares the same conditioning inputs as the regular
    # export of this config, and g exactly when it has conditioning.
    regular = set(VARIANTS[kind]["inputs"])
    enc = checker.read_signature(encoder)
    dec = checker.read_signature(decoder)
    assert set(enc["inputs"]) == regular
    has_g = bool(regular & {"speaker_embedding", "lid"})
    assert ("g" in enc["outputs"]) is has_g
    assert ("g" in dec["inputs"]) is has_g


@pytest.mark.inference
def test_export_operators_are_the_spec_operators(exports):
    """[graph] ops is exactly what the exporters write today: every FP16 kind,
    the FP32 deterministic export and the streaming graphs. A new operator
    fails here until it is added to the spec (and run on every runtime);
    an operator the exporters stopped writing moves to legacy_ops."""
    paths = [exports(kind) for kind in EXPORT_CONFIGS]
    paths.append(exports("multilingual-prosody", "fp32"))
    for kind in STREAMING_EXPORT_CONFIGS:
        paths.extend(exports(kind, "streaming"))
    written = set()
    for path in paths:
        written |= _default_domain_ops(path)
        model = onnx.load(str(path), load_external_data=False)
        assert model.ir_version == SPEC["graph"]["ir_version_max"], path
        assert {o.domain for o in model.opset_import} <= {"", "ai.onnx"}, path
    assert sorted(written) == SPEC["graph"]["ops"]
    assert not written & set(SPEC["graph"]["legacy_ops"])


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
