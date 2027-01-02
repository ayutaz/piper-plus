"""Tests for --resume-from-multispeaker-checkpoint transfer logic in __main__.py.

Covers:
1. freeze_dp is auto-enabled when multispeaker checkpoint is specified
2. freeze_dp is set *before* model creation (order matters for save_hyperparameters)
3. gin_channels is correctly set for single-speaker + multilingual models
4. --no-freeze-dp opts out of the automatic freeze (Issue #1447)

``freeze_dp=None`` is what the parser gives when neither ``--freeze-dp`` nor
``--no-freeze-dp`` is passed; ``False`` is an explicit ``--no-freeze-dp``.

All tests call the extracted ``apply_transfer_defaults()`` function directly
instead of duplicating the production logic.
"""

import argparse

import pytest

torch = pytest.importorskip("torch")

from piper_train.__main__ import apply_transfer_defaults  # noqa: E402


# ---------------------------------------------------------------------------
# Test 1: multispeaker checkpoint enables freeze_dp
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_multispeaker_checkpoint_enables_freeze_dp():
    """--resume-from-multispeaker-checkpoint sets freeze_dp=True."""
    args = argparse.Namespace(
        resume_from_multispeaker_checkpoint="/fake/path.ckpt",
        freeze_dp=None,
        gin_channels=0,
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.freeze_dp is True


@pytest.mark.unit
def test_multispeaker_checkpoint_no_override_when_already_true():
    """freeze_dp stays True if already set."""
    args = argparse.Namespace(
        resume_from_multispeaker_checkpoint="/fake/path.ckpt",
        freeze_dp=True,
        gin_channels=0,
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.freeze_dp is True


@pytest.mark.unit
def test_no_multispeaker_checkpoint_leaves_freeze_dp_false():
    """freeze_dp remains False when no multispeaker checkpoint."""
    args = argparse.Namespace(
        resume_from_multispeaker_checkpoint=None,
        freeze_dp=None,
        gin_channels=0,
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.freeze_dp is False


@pytest.mark.unit
@pytest.mark.parametrize("saved", [True, False])
def test_resume_keeps_the_checkpoint_freeze_dp(tmp_path, saved):
    """Resuming a run restores its optimizer, which only fits the same params.

    A fine-tuning run (freeze_dp auto-enabled) resumed with
    --resume_from_checkpoint alone put the DP parameters back into the
    optimizer, and Lightning stopped: "loaded state dict contains a parameter
    group that doesn't match the size of optimizer's group".
    """
    checkpoint = tmp_path / "last.ckpt"
    torch.save({"hyper_parameters": {"freeze_dp": saved}, "state_dict": {}}, checkpoint)
    args = argparse.Namespace(
        resume_from_checkpoint=str(checkpoint),
        resume_from_multispeaker_checkpoint=None,
        freeze_dp=None,
        gin_channels=0,
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.freeze_dp is saved


# ---------------------------------------------------------------------------
# Test 2: freeze_dp is set before model creation (order verification)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_freeze_dp_set_before_model_creation():
    """freeze_dp must be True in both args and vars(args) after apply_transfer_defaults.

    This is a regression test for the timing bug where args.freeze_dp = True
    was set *after* model creation, causing save_hyperparameters() to capture
    freeze_dp=False.
    """
    args = argparse.Namespace(
        resume_from_multispeaker_checkpoint="/fake/path.ckpt",
        freeze_dp=None,
        gin_channels=0,
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    # At the point where VitsModel(**vars(args)) would be called, freeze_dp must be True
    dict_args = vars(args)
    assert dict_args["freeze_dp"] is True
    assert args.freeze_dp is True


# ---------------------------------------------------------------------------
# Test 3: gin_channels set for single-speaker + multilingual
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_gin_channels_set_for_single_speaker_multilingual():
    """gin_channels auto-sets to 512 when num_speakers=1 but num_languages>1.

    Regression test for the bug where gin_channels condition only checked
    num_speakers > 1, ignoring multilingual single-speaker models.
    """
    args = argparse.Namespace(
        resume_from_multispeaker_checkpoint=None,
        freeze_dp=False,
        gin_channels=0,
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=6)
    assert vars(args)["gin_channels"] == 512


@pytest.mark.unit
def test_gin_channels_not_set_for_single_speaker_single_language():
    """gin_channels stays 0 for single-speaker, single-language models."""
    args = argparse.Namespace(
        resume_from_multispeaker_checkpoint=None,
        freeze_dp=False,
        gin_channels=0,
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert vars(args)["gin_channels"] == 0


@pytest.mark.unit
def test_gin_channels_auto_512_for_multispeaker():
    """gin_channels must auto-set to 512 when num_speakers > 1 and not explicitly set.

    Regression test for bug where argparse default value (0) in dict_args
    caused 'gin_channels not in dict_args' to always be False.
    """
    args = argparse.Namespace(
        resume_from_multispeaker_checkpoint=None,
        freeze_dp=False,
        gin_channels=0,
    )
    apply_transfer_defaults(args, num_speakers=80, num_languages=1)
    assert vars(args)["gin_channels"] == 512, (
        f"gin_channels should be 512 for 80 speakers, got {vars(args)['gin_channels']}"
    )


@pytest.mark.unit
def test_gin_channels_respects_explicit_value():
    """gin_channels should not be overridden when explicitly set."""
    args = argparse.Namespace(
        resume_from_multispeaker_checkpoint=None,
        freeze_dp=False,
        gin_channels=256,
    )
    apply_transfer_defaults(args, num_speakers=80, num_languages=1)
    assert vars(args)["gin_channels"] == 256, (
        "gin_channels should remain 256 when explicitly set"
    )


# ---------------------------------------------------------------------------
# Test 4: --freeze-dp / --no-freeze-dp through the parser (Issue #1447)
# ---------------------------------------------------------------------------

_BASE_ARGS = ["--dataset-dir", "/tmp/test", "--batch-size", "4"]


def _parse(*flags):
    from piper_train.__main__ import create_parser

    return create_parser().parse_args([*_BASE_ARGS, *flags])


@pytest.mark.unit
@pytest.mark.parametrize(
    "flags, expected",
    [([], None), (["--freeze-dp"], True), (["--no-freeze-dp"], False)],
    ids=["unset", "freeze", "no-freeze"],
)
def test_parser_keeps_whether_freeze_dp_was_given(flags, expected):
    assert _parse(*flags).freeze_dp is expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "flags, expected",
    [([], True), (["--freeze-dp"], True), (["--no-freeze-dp"], False)],
    ids=["auto", "freeze", "no-freeze"],
)
def test_multispeaker_transfer_freezes_unless_no_freeze_dp(flags, expected):
    """The automatic freeze stays the default; only --no-freeze-dp skips it."""
    args = _parse("--resume-from-multispeaker-checkpoint", "/fake/path.ckpt", *flags)
    apply_transfer_defaults(args, num_speakers=1, num_languages=6)
    assert args.freeze_dp is expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "flags, expected",
    [([], False), (["--freeze-dp"], True), (["--no-freeze-dp"], False)],
    ids=["unset", "freeze", "no-freeze"],
)
def test_freeze_dp_is_a_bool_after_the_defaults(flags, expected):
    """VitsModel saves a bool in its hparams, never the parser's None."""
    args = _parse(*flags)
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.freeze_dp is expected


def _resumable(tmp_path, freeze_dp, *, optimizer_state=True):
    checkpoint = tmp_path / "last.ckpt"
    state = {"hyper_parameters": {"freeze_dp": freeze_dp}, "state_dict": {}}
    if optimizer_state:
        state["optimizer_states"] = [{"state": {}, "param_groups": []}]
        state["lr_schedulers"] = [{}]
    torch.save(state, checkpoint)
    return checkpoint


@pytest.mark.unit
@pytest.mark.parametrize("saved", [True, False])
def test_resume_without_the_flag_keeps_the_checkpoint_freeze_dp(tmp_path, saved):
    args = _parse("--resume_from_checkpoint", str(_resumable(tmp_path, saved)))
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.freeze_dp is saved


@pytest.mark.unit
@pytest.mark.parametrize(
    "saved, flag",
    [(True, "--no-freeze-dp"), (False, "--freeze-dp")],
    ids=["frozen-run", "unfrozen-run"],
)
def test_resume_refuses_a_flag_that_contradicts_the_optimizer_state(
    tmp_path, saved, flag
):
    """The optimizer state only fits the parameters the run was trained with.

    Lightning would stop later with "loaded state dict contains a parameter
    group that doesn't match the size of optimizer's group", after the data
    and model are loaded; refuse it before.
    """
    args = _parse("--resume_from_checkpoint", str(_resumable(tmp_path, saved)), flag)
    with pytest.raises(ValueError, match="--freeze-dp"):
        apply_transfer_defaults(args, num_speakers=1, num_languages=1)


@pytest.mark.unit
@pytest.mark.parametrize(
    "saved, flag, expected",
    [(True, "--no-freeze-dp", False), (False, "--freeze-dp", True)],
    ids=["frozen-run", "unfrozen-run"],
)
def test_weights_only_resume_follows_the_flag(tmp_path, saved, flag, expected):
    """Without an optimizer state nothing has to match: the flag wins."""
    checkpoint = _resumable(tmp_path, saved, optimizer_state=False)
    args = _parse("--resume_from_checkpoint", str(checkpoint), flag)
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    assert args.freeze_dp is expected
