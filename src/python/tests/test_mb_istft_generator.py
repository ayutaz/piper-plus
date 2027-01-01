"""Tests for MBiSTFTGenerator (Multi-Band iSTFT decoder).

This module tests:
1. Output shapes in training and ONNX export modes
2. Speaker conditioning (gin_channels)
3. Weight norm removal
4. Internal layer channel dimensions
"""

import signal
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="torch required")


def _make_generator(**overrides):
    """Helper to build MBiSTFTGenerator with sensible defaults."""
    from piper_train.vits.mb_istft import MBiSTFTGenerator

    defaults = dict(
        initial_channel=192,
        resblock="2",
        resblock_kernel_sizes=(3, 5, 7),
        resblock_dilation_sizes=((1, 2), (2, 6), (3, 12)),
        upsample_rates=(4, 4),
        upsample_initial_channel=256,
        upsample_kernel_sizes=(16, 16),
    )
    defaults.update(overrides)
    return MBiSTFTGenerator(**defaults)


@pytest.mark.unit
def test_generator_output_shape_training():
    """Training mode returns (fullband, subbands) with correct shapes.

    Output length exceeds simple hop*frames because iSTFT + PQMF synthesis
    adds filter-bank padding.  The exact value is deterministic for a given
    set of hyperparameters.
    """
    gen = _make_generator()
    x = torch.randn(2, 192, 32)
    fullband, subbands = gen(x)
    assert fullband.shape == (2, 1, 8192)
    assert subbands.shape == (2, 4, 2048)


@pytest.mark.unit
def test_generator_output_shape_onnx_mode():
    """ONNX export mode returns a single fullband tensor."""
    gen = _make_generator()
    gen.onnx_export_mode = True
    x = torch.randn(2, 192, 32)
    out = gen(x)
    assert isinstance(out, torch.Tensor)  # not a tuple
    assert out.shape == (2, 1, 8192)


@pytest.mark.unit
def test_generator_speaker_conditioning():
    """Speaker conditioning via gin_channels produces valid output."""
    gen = _make_generator(gin_channels=512)
    assert hasattr(gen, "cond")
    x = torch.randn(2, 192, 32)
    g = torch.randn(2, 512, 1)
    fullband, subbands = gen(x, g=g)
    assert fullband.shape == (2, 1, 8192)


@pytest.mark.unit
def test_generator_no_speaker_conditioning():
    """gin_channels=0 means no cond layer is created."""
    gen = _make_generator(gin_channels=0)
    assert not hasattr(gen, "cond")
    x = torch.randn(1, 192, 32)
    fullband, subbands = gen(x)
    assert fullband.shape[0] == 1


@pytest.mark.unit
def test_generator_remove_weight_norm():
    """remove_weight_norm completes without error and inference still works."""
    gen = _make_generator()
    gen.remove_weight_norm()
    x = torch.randn(1, 192, 32)
    fullband, _ = gen(x)
    assert fullband.shape == (1, 1, 8192)


@pytest.mark.unit
def test_subband_conv_post_channels():
    """subband_conv_post has expected in/out channels."""
    gen = _make_generator()
    expected_in = 256 // (2**2)  # = 64
    assert gen.subband_conv_post.in_channels == expected_in
    assert gen.subband_conv_post.out_channels == 4 * (16 + 2)  # = 72


@pytest.mark.unit
def test_generator_pqmf_injection():
    """MBiSTFTGenerator accepts external PQMF instance."""
    from piper_train.vits.mb_istft import PQMF, MBiSTFTGenerator

    pqmf = PQMF(subbands=4)
    gen = _make_generator(pqmf=pqmf)
    assert gen.pqmf is pqmf
    x = torch.randn(1, 192, 32)
    fullband, subbands = gen(x)
    assert fullband.shape == (1, 1, 8192)


@pytest.mark.unit
def test_generator_resblock1():
    """MBiSTFTGenerator works with ResBlock1."""
    gen = _make_generator(
        resblock="1",
        resblock_dilation_sizes=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
    )
    x = torch.randn(1, 192, 32)
    fullband, _ = gen(x)
    assert fullband.shape == (1, 1, 8192)


@pytest.mark.unit
def test_generator_speaker_cond_batch1():
    """MB-iSTFT with speaker conditioning and batch_size=1."""
    gen = _make_generator(gin_channels=512)
    x = torch.randn(1, 192, 32)
    g = torch.randn(1, 512, 1)
    fullband, subbands = gen(x, g=g)
    assert fullband.shape == (1, 1, 8192)
    assert subbands.shape == (1, 4, 2048)


# --- bf16-mixed: the spectral tail stays in fp32 -----------------------------
#
# Under ``--precision bf16-mixed`` Lightning runs the generator inside
# ``torch.autocast(dtype=bfloat16)``. The tail after the conv stack
# (``subband_conv_post`` -> exp / sin -> iSTFT -> PQMF synthesis) then works
# on bf16 log-magnitudes and phases, so the decoder cannot render silence:
# with the zs-v1 base the mel L1 on silent frames rises from 2.08 to 2.76 for
# the same latent, and the gradient into the latent there shrinks to 0.44x
# (cosine 0.70 to the fp32 one). In a fine-tune from the zs-v1 base the
# posterior and the text encoder then drift, and the frozen duration
# predictor shortens pauses to about 0.2x of the recording; running only the
# tail in fp32 keeps them (vast.ai ablation, 100 epochs).


# Windows fatal exception 0xc000001d (illegal instruction) on one GitHub
# Windows runner (python-tests windows-latest 3.14, run 53054485643): the
# bf16 conv kernels oneDNN picks there use an instruction that runner's CPU
# lacks, and the crash takes the whole pytest process down. The same tests
# passed on other Windows runners, and every Linux / macOS run covers them.
# Run the forward once in a child process and skip the bf16 tests where it
# dies of an illegal instruction; any other failure still fails the tests.
_ILLEGAL_INSTRUCTION = (0xC000001D, -signal.SIGILL)
_BF16_PROBE = """
import torch
from piper_train.vits.mb_istft import MBiSTFTGenerator
gen = MBiSTFTGenerator(
    initial_channel=192, resblock="2", resblock_kernel_sizes=(3, 5, 7),
    resblock_dilation_sizes=((1, 2), (2, 6), (3, 12)), upsample_rates=(4, 4),
    upsample_initial_channel=256, upsample_kernel_sizes=(16, 16), gin_channels=512,
).eval()
with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
    gen(torch.randn(2, 192, 32), torch.randn(2, 512, 1))
"""


def _bf16_probe_verdict(returncode: int) -> str:
    """'ok', 'skip' (the CPU lacks an instruction) or 'fail' for the probe."""
    if returncode == 0:
        return "ok"
    if returncode in _ILLEGAL_INSTRUCTION:
        return "skip"
    return "fail"


@pytest.fixture(scope="module")
def cpu_bf16_generator():
    """Skip when a bf16-autocast forward of the generator crashes this CPU."""
    proc = subprocess.run(
        [sys.executable, "-c", _BF16_PROBE],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    verdict = _bf16_probe_verdict(proc.returncode)
    if verdict == "skip":
        pytest.skip(
            "bf16 autocast generator forward dies of an illegal instruction "
            f"on this CPU (exit code {proc.returncode:#x})"
        )
    if verdict == "fail":
        pytest.fail(
            f"bf16 autocast generator probe failed (exit code {proc.returncode}):\n"
            f"{proc.stderr[-2000:]}"
        )


@pytest.mark.unit
@pytest.mark.parametrize(
    ("returncode", "verdict"),
    [
        (0, "ok"),
        (0xC000001D, "skip"),
        (-signal.SIGILL, "skip"),
        (1, "fail"),
        (-signal.SIGSEGV, "fail"),
    ],
)
def test_bf16_probe_skips_only_an_illegal_instruction(returncode, verdict):
    assert _bf16_probe_verdict(returncode) == verdict


def _capture_tail_input(gen, x, g, *, autocast):
    """Run ``gen`` and return (input of subband_conv_post, outputs)."""
    seen = {}

    def grab(_module, args):
        seen["feat"] = args[0].detach().clone()

    handle = gen.subband_conv_post.register_forward_pre_hook(grab)
    try:
        with (
            torch.no_grad(),
            torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast),
        ):
            out = gen(x, g)
    finally:
        handle.remove()
    return seen["feat"], out


@pytest.mark.unit
def test_generator_tail_is_fp32_under_bf16_autocast(cpu_bf16_generator):
    """iSTFT inputs and both outputs are fp32 under bf16 autocast."""
    torch.manual_seed(0)
    gen = _make_generator(gin_channels=512).eval()
    seen = {}

    def grab_istft(_module, args):
        seen["istft"] = tuple(a.dtype for a in args)

    handle = gen.istft.register_forward_pre_hook(grab_istft)
    try:
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            fullband, subbands = gen(torch.randn(2, 192, 32), torch.randn(2, 512, 1))
    finally:
        handle.remove()
    assert seen["istft"] == (torch.float32, torch.float32)
    assert fullband.dtype == torch.float32
    assert subbands.dtype == torch.float32


@pytest.mark.unit
def test_generator_tail_matches_fp32_tail_on_same_features(cpu_bf16_generator):
    """Same conv-stack features -> bit-identical waveform with or without autocast.

    The conv stack still runs in bf16 under autocast (that is where bf16-mixed
    saves its time); only the tail is pinned. Feed the features the autocast
    run produced into an fp32 run and compare the outputs bit for bit.
    """
    torch.manual_seed(0)
    gen = _make_generator(gin_channels=512).eval()
    x, g = torch.randn(2, 192, 32), torch.randn(2, 512, 1)
    feat, (fb_ac, sb_ac) = _capture_tail_input(gen, x, g, autocast=True)

    def replace(_module, _args):
        return (feat.float(),)

    handle = gen.subband_conv_post.register_forward_pre_hook(replace)
    try:
        with torch.no_grad():
            fb_ref, sb_ref = gen(x, g)
    finally:
        handle.remove()
    assert torch.equal(fb_ac, fb_ref)
    assert torch.equal(sb_ac, sb_ref)


@pytest.mark.unit
def test_generator_conv_stack_still_uses_autocast(cpu_bf16_generator):
    """The fix must not turn the whole decoder into fp32 (bf16-mixed speed)."""
    torch.manual_seed(0)
    gen = _make_generator(gin_channels=512).eval()
    seen = {}

    def grab(_module, _args, output):
        seen["up"] = output.dtype

    handle = gen.ups[-1].register_forward_hook(grab)
    try:
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            gen(torch.randn(2, 192, 32), torch.randn(2, 512, 1))
    finally:
        handle.remove()
    assert seen["up"] == torch.bfloat16
