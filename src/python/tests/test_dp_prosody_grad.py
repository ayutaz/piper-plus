"""Duration loss must train ``prosody_proj`` (Issue #1445).

``SynthesizerTrn`` concatenates the projected A1/A2/A3 prosody features
(``prosody_proj``) onto the text-encoder output and feeds the result to the
duration predictor. Both duration predictors used to start with
``x = torch.detach(x)``, which cut the *whole* input, so the only loss that
reads ``prosody_proj`` (the duration loss) never reached it and the
projection stayed at its random initialisation.

Contract pinned here:

* Scratch training (``freeze_dp`` off): the duration loss reaches
  ``prosody_proj`` for SDP and DP, and an optimizer step moves it.
* The existing gradient cuts stay: the duration loss still does not reach the
  text encoder (``enc_p``), the language embedding (``emb_lang``) or the
  speaker projection (``spk_proj``).
* Languages outside ``prosody_language_ids`` have their features zeroed before
  the projection, so for a batch of only such languages the *weight* gradient
  is exactly zero. The *bias* still gets a gradient: it is a constant offset
  shared by every language (documented behaviour, not a leak).
* Padding positions do not change the gradient.
* ``freeze_dp`` (fine-tuning; auto-enabled by
  ``--resume-from-multispeaker-checkpoint``) keeps today's behaviour exactly:
  ``prosody_proj`` gets no gradient from the duration loss.
* Inference and export are unchanged: same values, same ``state_dict`` keys,
  same ONNX input / output names.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys

import pytest


torch = pytest.importorskip("torch", reason="torch required")

from piper_train.vits.models import (  # noqa: E402
    DurationPredictor,
    StochasticDurationPredictor,
    SynthesizerTrn,
)


pytestmark = pytest.mark.unit

N_VOCAB = 50
SPEC_CHANNELS = 513
B, T, T_Y = 3, 7, 40
SPK_DIM = 192


def _make_model(
    use_sdp: bool,
    *,
    prosody_dim: int = 16,
    n_speakers: int = 1,
    n_languages: int = 2,
    seed: int = 0,
) -> SynthesizerTrn:
    torch.manual_seed(seed)
    model = SynthesizerTrn(
        n_vocab=N_VOCAB,
        spec_channels=SPEC_CHANNELS,
        segment_size=8,
        inter_channels=32,
        hidden_channels=32,
        filter_channels=64,
        n_heads=2,
        n_layers=2,
        kernel_size=3,
        p_dropout=0.0,
        resblock="1",
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 3, 5),),
        upsample_rates=(4, 4),
        upsample_initial_channel=64,
        upsample_kernel_sizes=(16, 16),
        n_speakers=n_speakers,
        n_languages=n_languages,
        gin_channels=16,
        use_sdp=use_sdp,
        prosody_dim=prosody_dim,
    )
    # ConvFlow.proj starts at exactly 0 (modules.ConvFlow), so the SDP input
    # gradient is exactly 0 right after init. Perturb it so the test measures
    # the wiring rather than that initialisation.
    with torch.no_grad():
        for name, param in model.dp.named_parameters():
            if "flows" in name and ".proj." in name:
                param.normal_(0.0, 0.05)
    model.train()
    return model


def _batch(lid, seed: int = 1, n_speakers: int = 1):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randint(1, N_VOCAB, (B, T), generator=gen)
    x_lengths = torch.tensor([T, 5, T])
    y = torch.randn(B, SPEC_CHANNELS, T_Y, generator=gen)
    y_lengths = torch.tensor([T_Y, 30, T_Y])
    # A1/A2/A3 are small signed integers in the dataset.
    prosody = torch.randint(-3, 4, (B, T, 3), generator=gen)
    spk = torch.randn(B, SPK_DIM, generator=gen) if n_speakers > 1 else None
    return {
        "x": x,
        "x_lengths": x_lengths,
        "y": y,
        "y_lengths": y_lengths,
        "lid": torch.tensor(lid),
        "prosody_features": prosody,
        "speaker_embeddings": spk,
    }


def _duration_backward(model, batch, *, seed: int = 123):
    """Production entry point: ``SynthesizerTrn.forward``, duration loss only."""
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)  # SDP noise, posterior sampling, DP dropout
    out = model(
        batch["x"],
        batch["x_lengths"],
        batch["y"],
        batch["y_lengths"],
        lid=batch["lid"],
        prosody_features=batch["prosody_features"],
        speaker_embeddings=batch["speaker_embeddings"],
    )
    loss = out.duration_loss.sum()
    loss.backward()
    return out, loss


SDP_AND_DP = pytest.mark.parametrize("use_sdp", [True, False], ids=["sdp", "dp"])


@SDP_AND_DP
def test_duration_loss_reaches_prosody_proj(use_sdp):
    model = _make_model(use_sdp)
    _duration_backward(model, _batch([0, 0, 0]))

    for pname in ("weight", "bias"):
        grad = getattr(model.prosody_proj, pname).grad
        assert grad is not None, f"prosody_proj.{pname}.grad is None"
        assert torch.isfinite(grad).all()
        assert grad.abs().sum() > 0, f"prosody_proj.{pname}.grad is all zero"


@SDP_AND_DP
def test_optimizer_step_updates_prosody_proj(use_sdp):
    model = _make_model(use_sdp)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.prosody_proj.weight.detach().clone()

    _duration_backward(model, _batch([0, 0, 0]))
    opt.step()

    assert not torch.equal(before, model.prosody_proj.weight.detach())


@SDP_AND_DP
def test_duration_loss_keeps_encoder_and_conditioning_cut(use_sdp):
    model = _make_model(use_sdp, n_speakers=2)
    _duration_backward(model, _batch([0, 1, 0], n_speakers=2))

    leaked = [
        name
        for name, param in model.named_parameters()
        if param.grad is not None and not name.startswith(("dp.", "prosody_proj."))
    ]
    assert leaked == [], f"duration loss leaked into {leaked}"
    # Spelled out for the three modules the issue calls out.
    assert all(p.grad is None for p in model.enc_p.parameters())
    assert model.emb_lang.weight.grad is None
    assert all(p.grad is None for p in model.spk_proj.parameters())
    # ...while the DP itself still learns.
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in model.dp.parameters()
    )


@SDP_AND_DP
def test_non_prosody_language_gives_zero_weight_grad(use_sdp):
    """EN (lid=1) features are zeroed before the projection: weight grad == 0.

    The bias is a constant offset shared by every language, so it still
    receives a gradient from non-prosody languages. That is by design.
    """
    model = _make_model(use_sdp)
    _duration_backward(model, _batch([1, 1, 1]))

    w_grad = model.prosody_proj.weight.grad
    b_grad = model.prosody_proj.bias.grad
    assert w_grad is not None and b_grad is not None
    assert torch.count_nonzero(w_grad) == 0
    assert b_grad.abs().sum() > 0


@SDP_AND_DP
def test_padding_positions_do_not_change_grad(use_sdp):
    model = _make_model(use_sdp)
    batch = _batch([0, 0, 0])
    _duration_backward(model, batch)
    grad_ref = model.prosody_proj.weight.grad
    assert grad_ref is not None
    grad_ref = grad_ref.clone()

    # Sample 1 has length 5: rewrite its padded tail.
    batch["prosody_features"] = batch["prosody_features"].clone()
    batch["prosody_features"][1, 5:, :] = 99
    _duration_backward(model, batch)
    torch.testing.assert_close(model.prosody_proj.weight.grad, grad_ref)


@SDP_AND_DP
def test_without_prosody_features_runs(use_sdp):
    model = _make_model(use_sdp)
    batch = _batch([0, 0, 0])
    batch["prosody_features"] = None
    _, loss = _duration_backward(model, batch)
    assert torch.isfinite(loss)
    # The zeros branch does not touch the projection at all.
    assert model.prosody_proj.weight.grad is None


@SDP_AND_DP
def test_prosody_dim_zero_runs(use_sdp):
    model = _make_model(use_sdp, prosody_dim=0)
    assert model.prosody_proj is None
    _, loss = _duration_backward(model, _batch([0, 0, 0]))
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in model.enc_p.parameters())


@SDP_AND_DP
def test_freeze_dp_keeps_prosody_proj_without_grad(use_sdp):
    """Fine-tuning (``freeze_dp``) keeps today's behaviour exactly."""
    model = _make_model(use_sdp)
    model.freeze_dp = True
    _duration_backward(model, _batch([0, 0, 0]))
    assert model.prosody_proj.weight.grad is None
    assert model.prosody_proj.bias.grad is None
    assert all(p.grad is None for p in model.enc_p.parameters())


@SDP_AND_DP
def test_freeze_flag_does_not_change_forward_values(use_sdp):
    """Detaching changes only gradients, never the loss value."""
    model = _make_model(use_sdp)
    batch = _batch([0, 1, 0])
    model.freeze_dp = False
    _, loss_train = _duration_backward(model, batch)
    model.freeze_dp = True
    _, loss_frozen = _duration_backward(model, batch)
    assert torch.equal(loss_train.detach(), loss_frozen.detach())


@pytest.mark.parametrize(
    "returncode,expected",
    [
        (0, "pass"),
        (-4, "skip"),  # POSIX SIGILL
        (3221225501, "skip"),  # Windows STATUS_ILLEGAL_INSTRUCTION (0xC000001D)
        (-1073741795, "skip"),  # the same status read as a signed 32-bit int
        (1, "fail"),  # assert failure or exception in the child
        (2, "fail"),
        (-11, "fail"),  # SIGSEGV is a real crash, not a missing instruction
        (3221225477, "fail"),  # Windows access violation (0xC0000005)
    ],
)
def test_bf16_child_outcome(returncode, expected):
    assert _bf16_child_outcome(returncode) == expected


# How a process that hit an illegal instruction ends: SIGILL on POSIX
# (subprocess reports -signum), STATUS_ILLEGAL_INSTRUCTION (0xC000001D) on
# Windows, which can also come back as the signed 32-bit value.
_WINDOWS_ILLEGAL_INSTRUCTION = 0xC000001D
_ILLEGAL_INSTRUCTION_RETURNCODES = frozenset(
    {
        -int(signal.SIGILL),
        _WINDOWS_ILLEGAL_INSTRUCTION,
        _WINDOWS_ILLEGAL_INSTRUCTION - (1 << 32),
    }
)


def _bf16_child_outcome(returncode: int) -> str:
    """Map the bf16 child's exit code to ``"pass"``, ``"skip"`` or ``"fail"``.

    Only an illegal instruction is a skip: the CPU cannot run torch's bf16
    kernels. Any other non-zero exit (assert failure, exception, other
    crash) is a failure.
    """
    if returncode == 0:
        return "pass"
    if returncode in _ILLEGAL_INSTRUCTION_RETURNCODES:
        return "skip"
    return "fail"


def _bf16_autocast_check(use_sdp: bool) -> None:
    """Runs in the child process started by ``test_bf16_autocast_grad_is_finite``."""
    model = _make_model(use_sdp)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _duration_backward(model, _batch([0, 0, 0]))
    grad = model.prosody_proj.weight.grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


_BF16_CHILD_CODE = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("_dp_prosody_bf16_child", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module._bf16_autocast_check(sys.argv[2] == "sdp")
"""


@SDP_AND_DP
def test_bf16_autocast_grad_is_finite(use_sdp):
    """bf16 autocast still trains ``prosody_proj`` with finite gradients.

    Runs in a child process: on some CI runners (seen on windows-latest) the
    CPU advertises bf16 support that it does not execute, and torch's bf16
    kernels kill the process with an illegal instruction (0xC000001D), which
    would take the whole pytest run down with it. Asking torch whether the CPU
    supports bf16 does not help, because that answer comes from the same
    CPUID report. Only that exit becomes a skip; every other failure fails.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _BF16_CHILD_CODE,
            os.path.abspath(__file__),
            "sdp" if use_sdp else "dp",
        ],
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        check=False,
    )
    outcome = _bf16_child_outcome(proc.returncode)
    if outcome == "skip":
        pytest.skip(
            "bf16 autocast on CPU died with an illegal instruction "
            f"(exit code {proc.returncode}); this CPU does not execute "
            "torch's bf16 kernels"
        )
    if outcome == "fail":
        pytest.fail(
            f"bf16 autocast child exited with {proc.returncode}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}",
            pytrace=False,
        )


@pytest.mark.parametrize(
    "dp_cls,kwargs",
    [
        (StochasticDurationPredictor, {"w": None}),
        (DurationPredictor, {}),
    ],
    ids=["sdp", "dp"],
)
def test_duration_predictor_detaches_input_by_default(dp_cls, kwargs):
    """Direct callers (inference, export, research code) keep the old cut."""
    torch.manual_seed(0)
    if dp_cls is StochasticDurationPredictor:
        dp = dp_cls(8, 8, 3, 0.0, 4, gin_channels=4)
    else:
        dp = dp_cls(8, 16, 3, 0.0, gin_channels=4)
    x = torch.randn(1, 8, 5, requires_grad=True)
    g = torch.randn(1, 4, 1, requires_grad=True)
    mask = torch.ones(1, 1, 5)
    if dp_cls is StochasticDurationPredictor:
        out = dp(x, mask, w=torch.ones(1, 1, 5), g=g)
    else:
        out = dp(x, mask, g=g)
    out.sum().backward()
    assert x.grad is None
    assert g.grad is None


@pytest.mark.parametrize(
    "dp_cls", [StochasticDurationPredictor, DurationPredictor], ids=["sdp", "dp"]
)
def test_duration_predictor_detach_input_false_keeps_g_cut(dp_cls):
    torch.manual_seed(0)
    if dp_cls is StochasticDurationPredictor:
        dp = dp_cls(8, 8, 3, 0.0, 4, gin_channels=4)
        with torch.no_grad():
            for name, param in dp.named_parameters():
                if "flows" in name and ".proj." in name:
                    param.normal_(0.0, 0.05)
    else:
        dp = dp_cls(8, 16, 3, 0.0, gin_channels=4)
    x = torch.randn(1, 8, 5, requires_grad=True)
    g = torch.randn(1, 4, 1, requires_grad=True)
    mask = torch.ones(1, 1, 5)
    if dp_cls is StochasticDurationPredictor:
        out = dp(x, mask, w=torch.ones(1, 1, 5) * 2, g=g, detach_input=False)
    else:
        out = dp(x, mask, g=g, detach_input=False)
    out.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert g.grad is None


@SDP_AND_DP
def test_infer_is_unaffected(use_sdp):
    """``infer`` neither depends on the training flag nor changes keys."""
    model = _make_model(use_sdp)
    model.eval()
    batch = _batch([0, 1, 0])
    keys_before = list(model.state_dict().keys())

    outs = []
    for freeze in (False, True):
        model.freeze_dp = freeze
        torch.manual_seed(7)
        with torch.no_grad():
            res = model.infer(
                batch["x"],
                batch["x_lengths"],
                lid=batch["lid"],
                prosody_features=batch["prosody_features"],
                noise_scale=0.0,
                noise_scale_w=0.0,
            )
        outs.append(res)
    assert torch.equal(outs[0].audio, outs[1].audio)
    assert torch.equal(outs[0].durations, outs[1].durations)
    assert list(model.state_dict().keys()) == keys_before
    assert not any("freeze" in k or "detach" in k for k in keys_before)


def test_onnx_export_io_names_unchanged(tmp_path):
    onnx = pytest.importorskip("onnx")
    from piper_train.export_onnx import build_infer_forward

    model = _make_model(True)
    model.eval()
    model.dec.remove_weight_norm()
    model.forward = build_infer_forward(model, stochastic=False)

    x = torch.randint(1, N_VOCAB, (1, T))
    args = (
        x,
        torch.LongTensor([T]),
        torch.FloatTensor([0.667, 1.0, 0.8]),
        None,
        torch.LongTensor([0]),
        torch.zeros(1, T, 3, dtype=torch.long),
    )
    path = tmp_path / "dp_prosody.onnx"
    input_names = ["input", "input_lengths", "scales", "lid", "prosody_features"]
    output_names = ["output", "durations"]
    torch.onnx.export(
        model,
        args,
        str(path),
        opset_version=15,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes={
            "input": {0: "batch_size", 1: "phonemes"},
            "input_lengths": {0: "batch_size"},
            "prosody_features": {0: "batch_size", 1: "phonemes"},
            "output": {0: "batch_size", 2: "time"},
            "durations": {0: "batch_size", 1: "phonemes"},
        },
        dynamo=False,
    )
    graph = onnx.load(str(path)).graph
    assert [i.name for i in graph.input] == input_names
    assert [o.name for o in graph.output] == output_names


# ---------------------------------------------------------------------------
# Production training step: VitsModel.training_step_g + configure_optimizers.
# ---------------------------------------------------------------------------


def _make_vits(freeze_dp: bool, use_sdp: bool):
    try:
        from piper_train.vits.lightning import VitsModel
    except ImportError as e:  # pragma: no cover - train extra missing
        pytest.skip(f"Training dependencies not available: {e}")

    torch.manual_seed(0)
    model = VitsModel(
        num_symbols=60,
        num_speakers=1,
        num_languages=2,
        dataset=None,
        batch_size=2,
        learning_rate=1e-3,
        use_wavlm_discriminator=False,
        freeze_dp=freeze_dp,
        use_sdp=use_sdp,
        hidden_channels=64,
        inter_channels=64,
        filter_channels=128,
        upsample_rates=(4, 4),
        upsample_kernel_sizes=(16, 16),
        upsample_initial_channel=128,
    )
    with torch.no_grad():
        for name, param in model.model_g.dp.named_parameters():
            if "flows" in name and ".proj." in name:
                param.normal_(0.0, 0.05)
    model.train()
    model._log_with_batch_info = lambda *a, **k: None  # no Trainer attached
    return model


def _vits_batch():
    from piper_train.vits.dataset import Batch

    gen = torch.Generator().manual_seed(1)
    n, t, frames, hop = 2, 9, 48, 256
    return Batch(
        phoneme_ids=torch.randint(1, 60, (n, t), generator=gen),
        phoneme_lengths=torch.tensor([t, 6]),
        spectrograms=torch.randn(n, 513, frames, generator=gen).abs(),
        spectrogram_lengths=torch.tensor([frames, 40]),
        audios=torch.randn(n, 1, frames * hop, generator=gen) * 0.1,
        audio_lengths=torch.tensor([frames * hop, 40 * hop]),
        language_ids=torch.tensor([0, 0]),
        prosody_features=torch.randint(-3, 10, (n, t, 3), generator=gen),
        speaker_embeddings=None,
    )


def _train_step(model, opt_g):
    loss = model.training_step_g(_vits_batch())
    opt_g.zero_grad()
    loss.backward()
    opt_g.step()


@SDP_AND_DP
@pytest.mark.parametrize("freeze_dp", [False, True], ids=["scratch", "freeze"])
def test_training_step_updates_prosody_proj_unless_frozen(use_sdp, freeze_dp):
    model = _make_vits(freeze_dp, use_sdp)
    (opt_g, _opt_d), _ = model.configure_optimizers()
    before = {n: p.detach().clone() for n, p in model.model_g.named_parameters()}

    _train_step(model, opt_g)

    proj = model.model_g.prosody_proj.weight
    proj_moved = not torch.equal(before["prosody_proj.weight"], proj.detach())
    dp_moved = any(
        not torch.equal(before[n], p.detach())
        for n, p in model.model_g.named_parameters()
        if n.startswith("dp.")
    )
    if freeze_dp:
        assert proj.grad is None
        assert not proj_moved
        assert not dp_moved
    else:
        assert proj.grad is not None and torch.isfinite(proj.grad).all()
        assert proj_moved
        assert dp_moved


@SDP_AND_DP
def test_resume_optimizer_state_saved_before_the_fix(use_sdp):
    """A scratch run checkpointed before #1445 resumes with its optimizer.

    Before the fix ``prosody_proj`` never had a gradient, so AdamW holds no
    state for it. Loading that optimizer state must still work; the
    projection then gets fresh moments while the other parameters continue.
    ``freeze_dp=True`` reproduces the pre-fix forward exactly (the whole DP
    input is detached), which stands in for the old code here.
    """
    import io

    old = _make_vits(False, use_sdp)
    (old_opt, _), _ = old.configure_optimizers()
    old.model_g.freeze_dp = True  # pre-#1445 forward
    for _ in range(2):
        _train_step(old, old_opt)

    params = [p for g in old_opt.param_groups for p in g["params"]]
    names = {id(p): n for n, p in old.model_g.named_parameters()}
    proj_idx = [
        i for i, p in enumerate(params) if names[id(p)].startswith("prosody_proj.")
    ]
    assert len(proj_idx) == 2
    assert not any(i in old_opt.state_dict()["state"] for i in proj_idx)

    buf = io.BytesIO()
    torch.save({"model": old.state_dict(), "opt": old_opt.state_dict()}, buf)
    buf.seek(0)
    ckpt = torch.load(buf, weights_only=False)

    new = _make_vits(False, use_sdp)
    new.load_state_dict(ckpt["model"])
    (new_opt, _), _ = new.configure_optimizers()
    new_opt.load_state_dict(ckpt["opt"])
    w0 = new.model_g.prosody_proj.weight.detach().clone()

    _train_step(new, new_opt)

    state = new_opt.state_dict()["state"]
    assert not torch.equal(w0, new.model_g.prosody_proj.weight.detach())
    assert all(float(state[i]["step"]) == 1.0 for i in proj_idx)
    other = next(i for i in range(len(params)) if i not in proj_idx)
    assert float(state[other]["step"]) == 3.0
