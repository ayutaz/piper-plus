"""Tests for ``piper_train.tools.detect_pqmf_variant`` (issue #1444).

The PQMF filter bank was fixed in 2026-08, but checkpoints trained before the
fix restore their legacy (buggy) coefficients through ``state_dict`` and keep
exporting them. Neither the checkpoint nor ``config.json`` records which bank a
model carries, so the tool tells them apart by the coefficient values:

* checkpoints: the ``*pqmf.{analysis,synthesis,updown}_filter`` buffers
  (``model_g.dec.pqmf.*`` and ``pqmf.*`` in a Lightning checkpoint);
* ONNX: the constant-folded synthesis filter ``(1, 4, 63)`` and the
  up-sampling filter ``(4, 1, 4)``, found by shape and value, not by the
  exporter's automatic node names.

Reports one of ``legacy`` / ``canonical`` / ``unknown`` / ``absent``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import subprocess
import sys
import types

import numpy as np
import onnx
import pytest
import torch
from onnx import helper, numpy_helper

from piper_train.tools import detect_pqmf_variant as det
from piper_train.vits.mb_istft import PQMF, MBiSTFTGenerator, legacy_pqmf_coefficients


SRC_PYTHON = pathlib.Path(__file__).resolve().parents[1]

_FILTERS = ("analysis_filter", "synthesis_filter", "updown_filter")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _bank(variant: str) -> dict[str, torch.Tensor]:
    """PQMF buffers of the given variant, built from the library code."""
    if variant == "canonical":
        return {k: v.clone() for k, v in PQMF(subbands=4).state_dict().items()}
    ana, syn, ud = legacy_pqmf_coefficients()
    return {"analysis_filter": ana, "synthesis_filter": syn, "updown_filter": ud}


def _lightning_ckpt(dec_variant: str, top_variant: str | None = None) -> dict:
    """A Lightning-shaped checkpoint with both PQMF key sets."""
    top_variant = top_variant or dec_variant
    sd = {"model_g.dec.conv_pre.bias": torch.zeros(8)}
    for name, value in _bank(dec_variant).items():
        sd[f"model_g.dec.pqmf.{name}"] = value
    for name, value in _bank(top_variant).items():
        sd[f"pqmf.{name}"] = value.clone()
    return {"state_dict": sd, "hyper_parameters": {}, "epoch": 0}


def _save(tmp_path, obj, name="model.ckpt") -> pathlib.Path:
    path = tmp_path / name
    torch.save(obj, path)
    return path


def _tiny_generator(variant: str) -> MBiSTFTGenerator:
    torch.manual_seed(0)
    gen = MBiSTFTGenerator(
        initial_channel=8,
        resblock="2",
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 2),),
        upsample_rates=(4, 4),
        upsample_initial_channel=16,
        upsample_kernel_sizes=(16, 16),
    )
    if variant == "legacy":
        gen.pqmf.load_state_dict(_bank("legacy"))
    gen.eval()
    gen.remove_weight_norm()
    gen.onnx_export_mode = True
    return gen


def _export_generator(gen, path, *, opset=15, fold=True, dynamic=True) -> pathlib.Path:
    torch.onnx.export(
        gen,
        (torch.randn(1, 8, 12),),
        str(path),
        opset_version=opset,
        input_names=["z"],
        output_names=["output"],
        dynamic_axes=(
            {"z": {0: "b", 2: "t"}, "output": {0: "b", 2: "n"}} if dynamic else None
        ),
        do_constant_folding=fold,
        dynamo=False,
    )
    return path


def _pqmf_initializers(model: onnx.ModelProto) -> list[onnx.TensorProto]:
    shapes = {(1, 4, 63), (4, 1, 63), (4, 63), (4, 1, 4)}
    return [i for i in model.graph.initializer if tuple(i.dims) in shapes]


# ---------------------------------------------------------------------------
# Reference banks come from the code, not from copied numbers
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_reference_banks_are_built_from_library_code():
    refs = det.reference_banks()
    assert set(refs) == {"legacy", "canonical"}
    for variant in ("legacy", "canonical"):
        for name in _FILTERS:
            np.testing.assert_array_equal(
                refs[variant][name], _bank(variant)[name].numpy()
            )


# Spot values of both banks, computed at dev 113925e9 from the original
# `_legacy_buggy_coefficients` fixture of tests/test_pqmf.py and from PQMF().
# They pin the references independently of the code that builds them: if
# `legacy_pqmf_coefficients` were "fixed", every real legacy model (e.g. the
# public zs-v1 base.onnx, within 6.4e-5 of these) would turn `unknown` while
# tests built from the same function still passed.
_GOLDEN_INDEX = [(0, 0, 31), (1, 0, 10), (2, 0, 40), (3, 0, 5)]
_GOLDEN = {
    "legacy": {
        "analysis_filter": [
            0.11480502784252167,
            0.0014944004360586405,
            -0.030940212309360504,
            6.60389123368077e-05,
        ],
        "synthesis_filter": [
            0.11480502784252167,
            0.001056700712069869,
            0.0,
            -0.00015943203470669687,
        ],
        "updown_rows": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    },
    "canonical": {
        "analysis_filter": [
            0.20081833004951477,
            0.00017188044148497283,
            -0.03477610647678375,
            0.0004598950035870075,
        ],
        "synthesis_filter": [
            0.20081833004951477,
            7.119520887499675e-05,
            0.01440473459661007,
            0.0,
        ],
        "updown_rows": [[1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
    },
}


@pytest.mark.unit
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
def test_reference_banks_match_golden_values(variant):
    refs = det.reference_banks()[variant]
    for name in ("analysis_filter", "synthesis_filter"):
        got = [float(refs[name][i]) for i in _GOLDEN_INDEX]
        np.testing.assert_allclose(got, _GOLDEN[variant][name], rtol=0, atol=1e-7)
    np.testing.assert_array_equal(
        refs["updown_filter"][:, 0, :], _GOLDEN[variant]["updown_rows"]
    )


@pytest.mark.unit
def test_reference_banks_are_far_apart_compared_with_the_tolerance():
    """The two banks must be separable by orders of magnitude more than atol."""
    refs = det.reference_banks()
    for name in _FILTERS:
        gap = np.abs(refs["legacy"][name] - refs["canonical"][name]).max()
        assert gap > 100 * det.DEFAULT_ATOL, name


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
def test_checkpoint_variant_detected(tmp_path, variant):
    report = det.detect(_save(tmp_path, _lightning_ckpt(variant)))
    assert report["format"] == "checkpoint"
    assert report["variant"] == variant, report
    prefixes = {g["prefix"] for g in report["groups"]}
    assert prefixes == {"model_g.dec.pqmf.", "pqmf."}


@pytest.mark.unit
def test_real_vits_model_state_dict_is_canonical(tmp_path, make_vits_model):
    """A freshly constructed VitsModel saves the shared PQMF under both keys."""
    model = make_vits_model()
    path = _save(tmp_path, {"state_dict": model.state_dict()})
    report = det.detect(path)
    assert report["variant"] == "canonical", report
    assert {g["prefix"] for g in report["groups"]} == {"model_g.dec.pqmf.", "pqmf."}


@pytest.mark.unit
def test_real_vits_model_with_legacy_restore_is_legacy(tmp_path, make_vits_model):
    model = make_vits_model()
    model.pqmf.load_state_dict(_bank("legacy"))  # shared with model_g.dec.pqmf
    path = _save(tmp_path, {"state_dict": model.state_dict()})
    assert det.detect(path)["variant"] == "legacy"


@pytest.mark.unit
def test_disagreeing_key_sets_are_unknown_with_reason(tmp_path):
    report = det.detect(_save(tmp_path, _lightning_ckpt("legacy", "canonical")))
    assert report["variant"] == "unknown"
    text = " ".join(report["reasons"])
    assert "model_g.dec.pqmf." in text and "pqmf." in text
    assert "legacy" in text and "canonical" in text


@pytest.mark.unit
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
def test_checkpoint_in_reduced_or_double_precision(tmp_path, variant, dtype):
    ckpt = _lightning_ckpt(variant)
    ckpt["state_dict"] = {k: v.to(dtype) for k, v in ckpt["state_dict"].items()}
    assert det.detect(_save(tmp_path, ckpt))["variant"] == variant


@pytest.mark.unit
def test_raw_generator_state_dict_without_lightning_wrapper(tmp_path):
    sd = {f"dec.pqmf.{k}": v for k, v in _bank("legacy").items()}
    report = det.detect(_save(tmp_path, sd, "gen.pt"))
    assert report["variant"] == "legacy"
    assert [g["prefix"] for g in report["groups"]] == ["dec.pqmf."]


def _perturbed(delta, variant="canonical"):
    bank = _bank(variant)
    syn = bank["synthesis_filter"].clone()
    syn[1, 0, 31] += delta
    bank["synthesis_filter"] = syn
    return bank


def _cutoff_015_with_phase():
    """Phase-correct bank at the legacy cutoff: only ~1.3e-2 from canonical."""
    return {
        k: v.clone()
        for k, v in PQMF(subbands=4, cutoff_ratio=0.15).state_dict().items()
    }


def _beta8():
    """Kaiser beta 8 instead of 9: ~2.2e-3 from canonical."""
    return {k: v.clone() for k, v in PQMF(subbands=4, beta=8.0).state_dict().items()}


def _legacy_formula(**kwargs):
    """The legacy (phase-less) formula with one parameter changed.

    Beta 8 is ~2.1e-3 from the legacy bank and the canonical cutoff 0.142 is
    ~1.5e-2: close to a published legacy checkpoint, yet not its bank.
    """
    ana, syn, ud = legacy_pqmf_coefficients(**kwargs)
    return {"analysis_filter": ana, "synthesis_filter": syn, "updown_filter": ud}


def _legacy_filters_with_canonical_updown():
    """One group mixing banks: legacy filters, canonical (identity) updown."""
    bank = _bank("legacy")
    bank["updown_filter"] = _bank("canonical")["updown_filter"]
    return bank


def _random_bank():
    g = torch.Generator().manual_seed(0)
    return {
        "analysis_filter": torch.randn(4, 1, 63, generator=g) * 0.1,
        "synthesis_filter": torch.randn(4, 1, 63, generator=g) * 0.1,
        "updown_filter": torch.randn(4, 1, 4, generator=g),
    }


def _eight_band_bank():
    return {k: v.clone() for k, v in PQMF(subbands=8).state_dict().items()}


@pytest.mark.unit
@pytest.mark.parametrize(
    "make_bank",
    [
        lambda: _perturbed(2e-3),
        _cutoff_015_with_phase,
        _beta8,
        _random_bank,
        _eight_band_bank,
        lambda: _perturbed(2e-3, "legacy"),
        lambda: _legacy_formula(beta=8.0),
        lambda: _legacy_formula(cutoff_ratio=0.142),
        _legacy_filters_with_canonical_updown,
    ],
    ids=[
        "perturbed-2e-3",
        "cutoff-0.15-phase",
        "beta-8",
        "random",
        "8-bands",
        "legacy-perturbed-2e-3",
        "legacy-beta-8",
        "legacy-cutoff-0.142",
        "legacy-filters-canonical-updown",
    ],
)
def test_near_miss_or_foreign_coefficients_are_unknown(tmp_path, make_bank):
    bank = make_bank()
    sd = {f"model_g.dec.pqmf.{k}": v for k, v in bank.items()}
    sd.update({f"pqmf.{k}": v.clone() for k, v in bank.items()})
    report = det.detect(_save(tmp_path, {"state_dict": sd}))
    assert report["variant"] == "unknown", report
    assert report["reasons"]


@pytest.mark.unit
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
def test_perturbation_within_fp16_rounding_still_matches(tmp_path, variant):
    """A shift the size of FP16 rounding (~1e-4) must not flip the verdict."""
    bank = _perturbed(1e-4, variant)
    sd = {f"pqmf.{k}": v for k, v in bank.items()}
    assert det.detect(_save(tmp_path, {"state_dict": sd}))["variant"] == variant


@pytest.mark.unit
def test_incomplete_group_is_unknown(tmp_path):
    bank = _bank("canonical")
    del bank["analysis_filter"]
    sd = {f"pqmf.{k}": v for k, v in bank.items()}
    report = det.detect(_save(tmp_path, {"state_dict": sd}))
    assert report["variant"] == "unknown"
    assert "analysis_filter" in " ".join(report["reasons"])


@pytest.mark.unit
def test_checkpoint_without_pqmf_is_absent(tmp_path):
    sd = {
        "model_g.dec.conv_post.weight": torch.zeros(1, 32, 7),
        "model_g.dec.ups.0.weight": torch.zeros(512, 256, 16),
    }
    report = det.detect(_save(tmp_path, {"state_dict": sd}))
    assert report["variant"] == "absent"


@pytest.mark.unit
def test_ema_shadow_pqmf_keys_do_not_change_the_verdict(tmp_path):
    """EMA only copies parameters into the decoder; PQMF filters are buffers.

    A stray PQMF entry in the EMA state therefore cannot reach an export, and
    must not override what the state_dict says -- but it is reported.
    """
    ckpt = _lightning_ckpt("canonical")
    ckpt["ema_generator_state"] = {
        "shadow_params": {f"pqmf.{k}": v for k, v in _bank("legacy").items()}
    }
    report = det.detect(_save(tmp_path, ckpt))
    assert report["variant"] == "canonical"
    assert any("ema" in r.lower() for r in report["reasons"])


@pytest.mark.unit
def test_pickled_metadata_requires_explicit_trust(tmp_path):
    """Lightning stores the dataset path as a Path; unknown pickles need opt-in."""

    ckpt = _lightning_ckpt("legacy")
    ckpt["hyper_parameters"] = {"args": argparse.Namespace(lr=1e-4)}
    path = _save(tmp_path, ckpt)
    with pytest.raises(det.DetectionError, match="--trust-checkpoint"):
        det.detect(path)
    assert det.detect(path, trust_checkpoint=True)["variant"] == "legacy"


@contextlib.contextmanager
def _pickled_as(module_name, class_name):
    """Make pickle record a pure path under ``module_name.class_name``."""
    base = (
        pathlib.PureWindowsPath
        if class_name == "WindowsPath"
        else pathlib.PurePosixPath
    )

    class _Spelled(base):
        pass

    _Spelled.__module__ = module_name
    _Spelled.__qualname__ = _Spelled.__name__ = class_name
    module = sys.modules.get(module_name)
    created = module is None
    if created:  # pathlib._local does not exist before Python 3.13
        module = types.ModuleType(module_name)
        sys.modules[module_name] = module
    previous = getattr(module, class_name, None)
    setattr(module, class_name, _Spelled)
    try:
        yield _Spelled
    finally:
        if created:
            sys.modules.pop(module_name, None)
        elif previous is not None:
            setattr(module, class_name, previous)


def _ckpt_with_path(tmp_path, module_name, class_name):
    with _pickled_as(module_name, class_name) as cls:
        ckpt = _lightning_ckpt("legacy")
        ckpt["hyper_parameters"] = {"dataset": [cls("/var/data/dataset.jsonl")]}
        return _save(tmp_path, ckpt)


@pytest.mark.unit
@pytest.mark.parametrize("module_name", ["pathlib", "pathlib._local"])
def test_posix_path_metadata_loads_without_trust(tmp_path, module_name):
    """Lightning pickles the dataset path; Python < 3.13 spells it
    ``pathlib.PosixPath`` and 3.13+ ``pathlib._local.PosixPath``. Both load
    through the pathlib names ``piper_train._compat`` registers."""
    path = _ckpt_with_path(tmp_path, module_name, "PosixPath")
    assert det.detect(path)["variant"] == "legacy"


@pytest.mark.unit
def test_windows_path_metadata(tmp_path):
    """A WindowsPath loads on Windows; elsewhere it needs --trust-checkpoint
    (checkpoint_io maps it to pathlib.Path), and the error says so."""
    path = _ckpt_with_path(tmp_path, "pathlib", "WindowsPath")
    try:
        assert det.detect(path)["variant"] == "legacy"
    except det.DetectionError as exc:
        assert "--trust-checkpoint" in str(exc)
    assert det.detect(path, trust_checkpoint=True)["variant"] == "legacy"


@pytest.mark.unit
def test_pickled_module_from_export_generator(tmp_path):
    """export_generator.py saves the whole generator with torch.save."""
    path = _save(tmp_path, _tiny_generator("legacy"), "generator.pt")
    with pytest.raises(det.DetectionError, match="--trust-checkpoint"):
        det.detect(path)
    report = det.detect(path, trust_checkpoint=True)
    assert report["variant"] == "legacy", report
    assert [g["prefix"] for g in report["groups"]] == ["pqmf."]


@pytest.mark.unit
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
def test_torchscript_archive(tmp_path, variant):
    """export_torchscript.py output: read with torch.jit.load, no trust needed."""
    traced = torch.jit.trace(_tiny_generator(variant), (torch.randn(1, 8, 12),))
    path = tmp_path / "model.pt"
    traced.save(str(path))
    assert det.detect(path)["variant"] == variant


@pytest.mark.unit
@pytest.mark.parametrize(
    "wrap",
    [lambda sd: {"model": sd}, lambda sd: {"state_dict": {"model_g": sd}}],
    ids=["model-key", "nested-state-dict"],
)
def test_nested_state_dicts_are_searched(tmp_path, wrap):
    sd = {f"dec.pqmf.{k}": v for k, v in _bank("legacy").items()}
    report = det.detect(_save(tmp_path, wrap(sd)))
    assert report["variant"] == "legacy", report


@pytest.mark.unit
def test_disagreement_reason_names_the_group_a_load_keeps():
    """The reason says a load keeps `pqmf.*`; pin that against VitsModel."""
    from piper_train.vits.lightning import VitsModel

    model = VitsModel(
        num_symbols=20,
        num_speakers=1,
        num_languages=1,
        dataset=None,
        hidden_channels=16,
        inter_channels=16,
        filter_channels=32,
        n_layers=1,
        upsample_initial_channel=32,
        resblock="2",
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 2),),
        use_wavlm_discriminator=False,
        use_sdp=False,
    )
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    legacy = _bank("legacy")
    for name, value in legacy.items():
        sd[f"model_g.dec.pqmf.{name}"] = value.clone()  # pqmf.* stays canonical
    model.load_state_dict(sd)
    assert torch.equal(
        model.model_g.dec.pqmf.updown_filter, _bank("canonical")["updown_filter"]
    )

    report = det.detect_state_dict(sd)
    assert report["variant"] == "unknown"
    assert "keeps the `pqmf.*` values" in " ".join(report["reasons"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_cli_prints_json_and_exit_code_zero_for_known(tmp_path, capsys):
    legacy = _save(tmp_path, _lightning_ckpt("legacy"), "legacy.ckpt")
    canonical = _save(tmp_path, _lightning_ckpt("canonical"), "canonical.ckpt")
    assert det.main([str(legacy), str(canonical)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["variant"] for r in out] == ["legacy", "canonical"]
    assert out[0]["path"] == str(legacy)
    assert out[0]["atol"] == det.DEFAULT_ATOL


@pytest.mark.unit
def test_cli_exit_code_one_when_any_unknown(tmp_path, capsys):
    good = _save(tmp_path, _lightning_ckpt("legacy"), "good.ckpt")
    bad = _save(tmp_path, _lightning_ckpt("legacy", "canonical"), "bad.ckpt")
    assert det.main([str(good), str(bad)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert [r["variant"] for r in out] == ["legacy", "unknown"]


@pytest.mark.unit
def test_cli_exit_code_two_for_unreadable_input(tmp_path, capsys):
    assert det.main([str(tmp_path / "missing.ckpt")]) == 2
    assert "missing.ckpt" in capsys.readouterr().err


@pytest.mark.unit
@pytest.mark.parametrize(
    "content",
    [b"", b"PK\x03\x04truncated", b"\x80\x02garbage", b"not a model at all"],
    ids=["empty", "truncated-zip", "broken-pickle", "random-bytes"],
)
def test_cli_unreadable_input_is_exit_two_and_keeps_other_results(
    tmp_path, capsys, content
):
    good = _save(tmp_path, _lightning_ckpt("legacy"), "good.ckpt")
    bad = tmp_path / "bad.ckpt"
    bad.write_bytes(content)
    unknown = _save(tmp_path, _lightning_ckpt("legacy", "canonical"), "u.ckpt")
    assert det.main([str(good), str(bad), str(unknown)]) == 2
    out = json.loads(capsys.readouterr().out)
    assert [r.get("variant") for r in out] == ["legacy", None, "unknown"]
    assert out[1]["path"] == str(bad) and out[1]["error"]


@pytest.mark.unit
def test_non_pickle_input_does_not_suggest_trust(tmp_path):
    bad = tmp_path / "model.ckpt"
    bad.write_bytes(b'{"json": true}')
    with pytest.raises(det.DetectionError) as excinfo:
        det.detect(bad)
    assert "--trust-checkpoint" not in str(excinfo.value)


@pytest.mark.unit
def test_onnx_detected_by_content_not_extension(tmp_path):
    """export_onnx writes `model.onnx.fp16_tmp` before renaming it."""
    import onnx as onnx_mod

    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "g",
            [helper.make_tensor_value_info("x", onnx_mod.TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", onnx_mod.TensorProto.FLOAT, [1])],
        )
    )
    path = tmp_path / "model.onnx.fp16_tmp"
    onnx_mod.save(model, path)
    report = det.detect(path)
    assert report["format"] == "onnx" and report["variant"] == "absent"


@pytest.mark.unit
@pytest.mark.parametrize("atol", ["nan", "-1e-3", "inf"])
def test_cli_rejects_invalid_atol(tmp_path, atol):
    path = _save(tmp_path, _lightning_ckpt("legacy"))
    with pytest.raises(SystemExit) as excinfo:
        det.main([str(path), "--atol", atol])
    assert excinfo.value.code == 2


@pytest.mark.unit
def test_cli_absent_is_a_known_result(tmp_path, capsys):
    path = _save(tmp_path, {"state_dict": {"x.weight": torch.zeros(2)}})
    assert det.main([str(path)]) == 0
    assert json.loads(capsys.readouterr().out)[0]["variant"] == "absent"


@pytest.mark.unit
def test_module_entry_point(tmp_path):
    path = _save(tmp_path, _lightning_ckpt("legacy"))
    proc = subprocess.run(
        [sys.executable, "-m", "piper_train.tools.detect_pqmf_variant", str(path)],
        cwd=SRC_PYTHON,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)[0]["variant"] == "legacy"


# ---------------------------------------------------------------------------
# ONNX
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
def test_onnx_fp32_and_fp16(tmp_path, variant):
    from piper_train.tools.convert_fp16 import convert_fp16

    fp32 = _export_generator(_tiny_generator(variant), tmp_path / "fp32.onnx")
    report = det.detect(fp32)
    assert report["format"] == "onnx"
    assert report["variant"] == variant, report
    shapes = sorted(tuple(t["shape"]) for t in report["tensors"])
    assert shapes == [(1, 4, 63), (4, 1, 4)]

    fp16 = tmp_path / "fp16.onnx"
    convert_fp16(fp32, fp16)
    report16 = det.detect(fp16)
    assert report16["variant"] == variant, report16
    assert {t["dtype"] for t in report16["tensors"]} == {"float16"}


@pytest.mark.integration
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
@pytest.mark.parametrize(
    "opset,fold", [(17, True), (15, False)], ids=["opset17", "no-folding"]
)
def test_onnx_other_opsets_and_unfolded_graphs(tmp_path, variant, opset, fold):
    path = _export_generator(
        _tiny_generator(variant), tmp_path / "m.onnx", opset=opset, fold=fold
    )
    assert det.detect(path)["variant"] == variant


@pytest.mark.integration
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
def test_onnx_after_simplify(tmp_path, variant):
    from piper_train.export_onnx import simplify_onnx_model

    # onnxsim cannot check a graph with dynamic input sizes without explicit
    # test shapes, so this graph is exported with static shapes.
    path = _export_generator(
        _tiny_generator(variant), tmp_path / "m.onnx", dynamic=False
    )
    assert simplify_onnx_model(path)
    assert det.detect(path)["variant"] == variant


@pytest.mark.integration
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
def test_onnx_constants_as_constant_nodes(tmp_path, variant):
    """Some exporters keep weights in Constant nodes instead of initializers."""
    path = _export_generator(_tiny_generator(variant), tmp_path / "m.onnx")
    model = onnx.load(path)
    moved = _pqmf_initializers(model)
    assert len(moved) == 2
    for init in moved:
        model.graph.initializer.remove(init)
        node = helper.make_node("Constant", [], [init.name], value=init)
        model.graph.node.insert(0, node)
    onnx.checker.check_model(model)
    out = tmp_path / "const.onnx"
    onnx.save(model, out)
    report = det.detect(out)
    assert report["variant"] == variant, report
    assert all(t["location"].startswith("Constant") for t in report["tensors"])


@pytest.mark.integration
def test_onnx_streaming_decoder_export(tmp_path):
    from piper_train.export_onnx import set_export_mode
    from piper_train.export_onnx_streaming import VitsDecoder
    from piper_train.vits.models import SynthesizerTrn

    torch.manual_seed(0)
    model_g = SynthesizerTrn(
        n_vocab=20,
        spec_channels=513,
        segment_size=32,
        inter_channels=16,
        hidden_channels=16,
        filter_channels=32,
        n_heads=2,
        n_layers=1,
        kernel_size=3,
        p_dropout=0.0,
        resblock="2",
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 2),),
        upsample_rates=(4, 4),
        upsample_initial_channel=16,
        upsample_kernel_sizes=(16, 16),
        n_speakers=1,
        gin_channels=0,
        use_sdp=False,
    )
    model_g.dec.pqmf.load_state_dict(_bank("legacy"))
    model_g.eval()
    model_g.dec.remove_weight_norm()
    set_export_mode(model_g, True)
    path = tmp_path / "decoder.onnx"
    torch.onnx.export(
        VitsDecoder(model_g),
        (torch.randn(1, 16, 10), torch.ones(1, 1, 10)),
        str(path),
        opset_version=15,
        input_names=["z", "y_mask"],
        output_names=["output"],
        dynamo=False,
    )
    assert det.detect(path)["variant"] == "legacy"


def _rewrite_initializer(path, out, shape, fn):
    model = onnx.load(path)
    for init in model.graph.initializer:
        if tuple(init.dims) == shape:
            arr = fn(numpy_helper.to_array(init).copy())
            init.CopyFrom(numpy_helper.from_array(arr.astype(np.float32), init.name))
    onnx.save(model, out)
    return out


@pytest.mark.integration
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
def test_onnx_perturbed_synthesis_filter_is_unknown(tmp_path, variant):
    path = _export_generator(_tiny_generator(variant), tmp_path / "m.onnx")
    assert det.detect(path)["variant"] == variant  # the shift, not the export

    def shift(a):
        a[0, 2, 31] += 2e-3
        return a

    out = _rewrite_initializer(path, tmp_path / "p.onnx", (1, 4, 63), shift)
    report = det.detect(out)
    assert report["variant"] == "unknown"
    assert "(1, 4, 63)" in " ".join(report["reasons"])


@pytest.mark.integration
def test_onnx_random_synthesis_filter_is_unknown(tmp_path):
    path = _export_generator(_tiny_generator("legacy"), tmp_path / "m.onnx")
    rng = np.random.default_rng(0)
    out = _rewrite_initializer(
        path, tmp_path / "r.onnx", (1, 4, 63), lambda a: rng.normal(size=a.shape)
    )
    assert det.detect(out)["variant"] == "unknown"


@pytest.mark.integration
def test_onnx_mixed_banks_are_unknown(tmp_path):
    """Legacy synthesis filter with a canonical updown filter."""
    legacy = onnx.load(
        _export_generator(_tiny_generator("legacy"), tmp_path / "l.onnx")
    )
    canonical = onnx.load(
        _export_generator(_tiny_generator("canonical"), tmp_path / "c.onnx")
    )
    canon_updown = next(
        i for i in canonical.graph.initializer if tuple(i.dims) == (4, 1, 4)
    )
    for init in legacy.graph.initializer:
        if tuple(init.dims) == (4, 1, 4):
            init.raw_data = canon_updown.raw_data
    out = tmp_path / "mixed.onnx"
    onnx.save(legacy, out)
    report = det.detect(out)
    assert report["variant"] == "unknown"
    assert "legacy" in " ".join(report["reasons"])


class _NoPqmf(torch.nn.Module):
    """HiFi-GAN-style tail: upsample + 1-channel conv_post, no PQMF."""

    def __init__(self, extra_updown_shaped=False):
        super().__init__()
        self.up = torch.nn.ConvTranspose1d(8, 4, 16, 8, padding=4)
        self.post = torch.nn.Conv1d(4, 1, 7, padding=3)
        self.extra = (
            torch.nn.ConvTranspose1d(4, 4, 4, 4, groups=4, bias=False)
            if extra_updown_shaped
            else None
        )

    def forward(self, x):
        x = self.up(x)
        if self.extra is not None:
            x = self.extra(x)
        return torch.tanh(self.post(x))


def _export_plain(module, path):
    torch.manual_seed(0)
    torch.onnx.export(
        module.eval(),
        (torch.randn(1, 8, 10),),
        str(path),
        opset_version=15,
        input_names=["x"],
        output_names=["y"],
        dynamo=False,
    )
    return path


@pytest.mark.integration
def test_onnx_without_pqmf_is_absent(tmp_path):
    torch.manual_seed(0)
    path = _export_plain(_NoPqmf(), tmp_path / "hifigan.onnx")
    report = det.detect(path)
    assert report["variant"] == "absent", report


@pytest.mark.integration
def test_onnx_with_unrelated_pqmf_shaped_tensor_is_unknown_not_absent(tmp_path):
    """A (4, 1, 4) weight that is not a PQMF bank must not be called absent."""
    torch.manual_seed(0)
    path = _export_plain(_NoPqmf(extra_updown_shaped=True), tmp_path / "x.onnx")
    assert det.detect(path)["variant"] == "unknown"


# ---------------------------------------------------------------------------
# Production export keeps the checkpoint's bank (no automatic replacement)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("variant", ["legacy", "canonical"])
def test_export_onnx_main_keeps_checkpoint_bank(tmp_path, monkeypatch, variant):
    """piper_train.export_onnx (FP16 default) must carry the bank through.

    The fix never rewrites a legacy checkpoint's coefficients: the exported
    ONNX of a legacy checkpoint is still legacy. The tool reports it; it does
    not replace it.
    """
    import pytorch_lightning as pl

    from piper_train import export_onnx
    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(0)
    model = VitsModel(
        num_symbols=20,
        num_speakers=1,
        num_languages=1,
        dataset=None,
        hidden_channels=16,
        inter_channels=16,
        filter_channels=32,
        n_layers=1,
        upsample_initial_channel=32,
        resblock="2",
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 2),),
        use_wavlm_discriminator=False,
        use_sdp=False,
    )
    if variant == "legacy":
        model.pqmf.load_state_dict(_bank("legacy"))
    sd = {k: v for k, v in model.state_dict().items() if not k.startswith("model_d.")}
    ckpt_path = _save(
        tmp_path,
        {
            "state_dict": sd,
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
        },
    )
    assert det.detect(ckpt_path)["variant"] == variant

    out = tmp_path / "model.onnx"
    monkeypatch.setattr(sys, "argv", ["export_onnx", str(ckpt_path), str(out)])
    export_onnx.main()
    report = det.detect(out)
    assert report["variant"] == variant, report
    assert {t["dtype"] for t in report["tensors"]} == {"float16"}


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_contract_table_matches_the_tool():
    """docs/spec/checkpoint-compat-contract.toml [pqmf_variant] == the tool."""
    import tomllib

    contract_path = (
        SRC_PYTHON.parents[1] / "docs" / "spec" / "checkpoint-compat-contract.toml"
    )
    table = tomllib.loads(contract_path.read_text(encoding="utf-8"))["pqmf_variant"]

    repo = SRC_PYTHON.parents[1]
    assert (repo / table["tool"]).resolve() == pathlib.Path(det.__file__).resolve()
    assert (repo / table["tests"]).resolve() == pathlib.Path(__file__).resolve()
    assert table["verdicts"] == [*det.VARIANTS, "unknown", "absent"]
    assert table["atol"] == det.DEFAULT_ATOL
    assert tuple(table["checkpoint_filters"]) == det.FILTERS
    as_shapes = lambda items: {tuple(int(d) for d in s.split("x")) for s in items}  # noqa: E731
    assert as_shapes(table["onnx_filter_shapes"]) == det._FILTER_SHAPES
    assert as_shapes(table["onnx_updown_shapes"]) == det._UPDOWN_SHAPES
    assert table["auto_replace"] is False
    assert table["exit_codes"] == {"known": 0, "unknown": 1, "unreadable": 2}

    # The recorded bank (--pqmf-bank, issue #1444).
    from piper_train.vits import mb_istft

    assert table["explicit_switch_flag"] == "--pqmf-bank"
    assert tuple(table["explicit_switch_choices"]) == mb_istft.PQMF_BANK_OPTIONS
    assert det.record_keys() == (
        table["record_checkpoint_key"],
        table["record_onnx_metadata_key"],
    )
    assert tuple(table["record_fields"]) == det._RECORD_FIELDS
    assert table["record_contradiction"] == "unknown"

    module, _, name = table["reference_legacy"].rpartition(".")
    assert (
        getattr(__import__(module, fromlist=[name]), name) is legacy_pqmf_coefficients
    )
    module, _, name = table["reference_canonical"].rpartition(".")
    assert getattr(__import__(module, fromlist=[name]), name) is PQMF

    # The key groups the contract names are the ones a real Lightning
    # checkpoint (shape snapshot in the same file) carries.
    snapshot = tomllib.loads(contract_path.read_text(encoding="utf-8"))
    shapes = snapshot["checkpoints"][0]["state_dict_shapes"]
    groups = {
        key[: -len(f)] for key in shapes for f in det.FILTERS if key.endswith("." + f)
    }
    assert groups == set(table["checkpoint_key_groups"])
