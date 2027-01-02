"""Opt-in pitch-spread and pause losses for training (Issue #1449).

* ``--aux-pitch-spread``: per utterance, the standard deviation of log F0
  over the voiced frames, predicted (the ``--aux-f0`` head of #1448) against
  recorded. Short utterances, unvoiced frames, frames without F0 data and
  padding are masked; the value stays finite with 0 or 1 voiced frames.
* ``--pause-loss``: pause candidates are the gaps between two phonemes that
  hold a punctuation / word-boundary symbol or a real pause (two PAD tokens
  in a row; one PAD between phonemes is only the interleaved padding). BOS,
  EOS and the gaps before the first and after the last phoneme are never
  candidates. The teacher marks a pause present or absent from the silent
  frames of the gap (ambiguous gaps are missing labels) and gives the gap's
  length from the monotonic alignment. The prediction is the duration
  predictor's log durations summed over the gap.
* Off (default), nothing changes: loss, logs, parameter groups, optimizer
  parameters, checkpoint keys and the exported ONNX.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest


torch = pytest.importorskip("torch", reason="torch required")
pytest.importorskip("pytorch_lightning", reason="pytorch_lightning required")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_prosody_aux as aux_tests  # noqa: E402

from piper_train.vits.losses import pitch_spread_loss  # noqa: E402
from piper_train.vits.pitch_pause import (  # noqa: E402
    TOKEN_BOUNDARY,
    TOKEN_MARK,
    TOKEN_PAD,
    TOKEN_PAUSE,
    TOKEN_PHONE,
    build_token_classes,
    group_log_durations,
    pause_loss,
    pause_targets,
)


pytestmark = [pytest.mark.unit, pytest.mark.training]

# _ ^ $ ? are 0..3 as in the 6lang config; 4..9 phonemes; 10.. symbols.
ID_MAP = {
    "_": [0],
    "^": [1],
    "$": [2],
    "?": [3],
    "a": [4],
    "b": [5],
    "c": [6],
    "d": [7],
    "e": [8],
    "f": [9],
    ",": [10],
    " ": [11],
    ".": [12],
    "#": [13],
    "]": [14],
    "\ue016": [15],  # "?!" question marker (EOS in Japanese)
}
NUM_SYMBOLS = 20
PAD, BOS, EOS, Q = 0, 1, 2, 3
A, B, C, D, E, F = 4, 5, 6, 7, 8, 9
COMMA, SPACE, PERIOD, HASH, DOWN, QMARK = 10, 11, 12, 13, 14, 15


# ---------------------------------------------------------------------------
# Pitch spread
# ---------------------------------------------------------------------------


def _contour(frames=40, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(1, 1, frames, generator=gen) * 0.8 + 0.3


def test_pitch_spread_is_zero_when_prediction_matches():
    target = _contour()
    mask = torch.ones_like(target)
    loss = pitch_spread_loss(target.clone(), target, mask)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_pitch_spread_grows_for_flat_and_exaggerated_contours():
    target = _contour()
    mask = torch.ones_like(target)
    mean = target.mean()

    def at(scale, offset=0.0):
        pred = mean + scale * (target - mean) + offset
        return pitch_spread_loss(pred, target, mask).item()

    exact = at(1.0)
    assert at(0.5) > exact and at(0.0) > at(0.5)  # flattened
    assert at(2.0) > exact and at(3.0) > at(2.0)  # exaggerated
    # The spread ignores a constant offset (the L1 of --aux-f0 handles that).
    assert at(1.0, offset=0.7) == pytest.approx(exact, abs=1e-6)


def test_pitch_spread_ignores_masked_frames():
    target = _contour(frames=30)
    pred = _contour(frames=30, seed=1)
    mask = torch.ones_like(target)
    mask[..., 20:] = 0
    base = pitch_spread_loss(pred, target, mask).item()

    garbage_pred, garbage_target = pred.clone(), target.clone()
    garbage_pred[..., 20:] = torch.tensor([1e6, float("nan"), float("inf")]).repeat(4)[
        :10
    ]
    garbage_target[..., 20:] = -1e6
    assert pitch_spread_loss(
        garbage_pred, garbage_target, mask
    ).item() == pytest.approx(base, abs=1e-6)


@pytest.mark.parametrize("voiced_frames", [0, 1])
def test_pitch_spread_is_finite_with_zero_or_one_voiced_frame(voiced_frames):
    target = _contour(frames=12)
    pred = _contour(frames=12, seed=3).requires_grad_(True)
    mask = torch.zeros_like(target)
    mask[..., :voiced_frames] = 1
    loss = pitch_spread_loss(pred, target, mask, min_frames=1)
    assert torch.isfinite(loss) and loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(pred.grad).all()


def test_pitch_spread_skips_short_utterances_and_averages_the_rest():
    target = torch.cat([_contour(frames=30), _contour(frames=30, seed=5)])
    pred = torch.cat([_contour(frames=30, seed=7), _contour(frames=30, seed=8)])
    mask = torch.ones_like(target)
    mask[1, :, 5:] = 0  # 5 voiced frames: shorter than min_frames
    both = pitch_spread_loss(pred, target, mask, min_frames=10)
    first = pitch_spread_loss(pred[:1], target[:1], mask[:1], min_frames=10)
    assert both.item() == pytest.approx(first.item(), abs=1e-6)


def test_pitch_spread_gradient_is_finite_on_a_flat_prediction():
    target = _contour()
    pred = torch.zeros_like(target, requires_grad=True)
    loss = pitch_spread_loss(pred, target, torch.ones_like(target))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(pred.grad).all()


# ---------------------------------------------------------------------------
# Pause candidates and teacher
# ---------------------------------------------------------------------------


def test_token_classes_from_the_phoneme_id_map():
    classes = build_token_classes(ID_MAP, NUM_SYMBOLS)
    assert classes[PAD] == TOKEN_PAD
    assert classes[BOS] == classes[EOS] == classes[QMARK] == TOKEN_BOUNDARY
    for sym in (COMMA, SPACE, PERIOD, HASH, Q):
        assert classes[sym] == TOKEN_PAUSE
    assert classes[DOWN] == TOKEN_MARK
    for ph in (A, B, C, D, E, F):
        assert classes[ph] == TOKEN_PHONE
    # Ids the map does not name are phonemes too (no pause is guessed).
    assert classes[19] == TOKEN_PHONE


def test_token_classes_need_a_pad_symbol():
    with pytest.raises(ValueError, match="phoneme_id_map"):
        build_token_classes({"a": [1]}, 4)


def _alignment(durations: list[int]) -> torch.Tensor:
    """Hard monotonic alignment ``[1, 1, frames, tokens]`` from token durations."""
    frames = sum(durations)
    attn = torch.zeros(1, 1, frames, len(durations))
    t = 0
    for i, d in enumerate(durations):
        attn[0, 0, t : t + d, i] = 1
        t += d
    return attn


def _spec_with_silence(durations, silent_tokens, *, loud=1.0, quiet=1e-4):
    """Linear spectrogram ``[1, 8, frames]``: silent on the frames of ``silent_tokens``."""
    frames = sum(durations)
    level = torch.full((frames,), loud)
    t = 0
    for i, d in enumerate(durations):
        if i in silent_tokens:
            level[t : t + d] = quiet
        t += d
    return level.view(1, 1, -1).expand(1, 8, frames).clone()


def _targets(ids, durations, silent_tokens=(), **kwargs):
    x = torch.tensor([ids])
    attn = _alignment(durations)
    spec = _spec_with_silence(durations, set(silent_tokens))
    kwargs.setdefault("min_pause_frames", 4)
    return pause_targets(
        x,
        torch.ones(1, 1, len(ids)),
        attn,
        spec,
        torch.ones(1, 1, attn.size(2)),
        build_token_classes(ID_MAP, NUM_SYMBOLS),
        silence_db=40.0,
        **kwargs,
    )


def _gaps(targets):
    """``{gap: (labeled, present, frames)}`` for the candidate gaps."""
    out = {}
    for g in torch.nonzero(targets.candidate[0]).flatten().tolist():
        out[g] = (
            bool(targets.labeled[0, g]),
            bool(targets.present[0, g]),
            int(targets.frames[0, g]),
        )
    return out


def test_interleaved_pad_bos_and_eos_are_not_candidates():
    # ^ _ a _ b _ c _ $ : only interleaved padding between the phonemes.
    ids = [BOS, PAD, A, PAD, B, PAD, C, PAD, EOS]
    targets = _targets(ids, [3, 2, 5, 2, 5, 2, 5, 2, 3], silent_tokens={0, 1, 7, 8})
    assert _gaps(targets) == {}


def test_double_pad_is_a_real_pause():
    # Japanese pau is "_": a b pau c  ->  ^ _ a _ b _ _ c _ $
    ids = [BOS, PAD, A, PAD, B, PAD, PAD, C, PAD, EOS]
    durations = [3, 2, 5, 2, 5, 1, 6, 5, 2, 3]
    targets = _targets(ids, durations, silent_tokens={6})
    # Gap index counts the phonemes before it: the pau sits after a and b.
    assert _gaps(targets) == {2: (True, True, 7)}
    gap_of = targets.gap_index[0].tolist()
    assert gap_of[5] == gap_of[6] == 2
    assert gap_of[3] != 2  # the padding between a and b is its own gap


def test_punctuation_and_word_boundary_candidates_get_present_or_absent():
    # a , b <space> c d . $   (a pause after the comma, none at the space)
    ids = [BOS, PAD, A, PAD, COMMA, PAD, B, PAD, SPACE, PAD, C, PAD, D, PAD, PERIOD]
    ids += [PAD, EOS]
    durations = [2, 1, 5, 1, 6, 1, 5, 1, 1, 1, 5, 1, 5, 1, 4, 1, 2]
    targets = _targets(ids, durations, silent_tokens={4})
    gaps = _gaps(targets)
    assert gaps == {1: (True, True, 8), 2: (True, False, 3)}
    # Sentence-final punctuation (no phoneme after it) is not a candidate:
    # its pause length is set by the trimming, not by the speaker.
    assert 4 not in gaps


def test_ambiguous_silence_is_a_missing_label():
    ids = [BOS, PAD, A, PAD, COMMA, PAD, B, PAD, EOS]
    # 2 silent frames: more than an absent gap allows (1), fewer than a pause (4).
    durations = [2, 1, 5, 1, 2, 1, 5, 1, 2]
    targets = _targets(ids, durations, silent_tokens={4})
    assert _gaps(targets) == {1: (False, False, 4)}


def test_boundary_token_inside_a_gap_makes_it_missing():
    ids = [BOS, PAD, A, PAD, COMMA, EOS, PAD, B, PAD, EOS]
    targets = _targets(ids, [2, 1, 5, 1, 6, 1, 1, 5, 1, 2], silent_tokens={4})
    assert _gaps(targets) == {1: (False, True, 9)}


def test_question_marker_eos_is_not_a_pause():
    # Japanese question: ... b ?! with the marker as EOS.
    ids = [BOS, PAD, A, PAD, B, PAD, QMARK]
    targets = _targets(ids, [2, 1, 5, 1, 5, 1, 3], silent_tokens={6})
    assert _gaps(targets) == {}


def test_padding_tokens_and_frames_are_ignored():
    ids = [BOS, PAD, A, PAD, COMMA, PAD, B, PAD, EOS]
    durations = [2, 1, 5, 1, 6, 1, 5, 1, 2]
    one = _targets(ids, durations, silent_tokens={4})

    classes = build_token_classes(ID_MAP, NUM_SYMBOLS)
    x = torch.tensor([ids + [COMMA, PAD, COMMA]])
    x_mask = torch.ones(1, 1, x.size(1))
    x_mask[..., len(ids) :] = 0
    attn = torch.zeros(1, 1, sum(durations) + 7, x.size(1))
    attn[..., : sum(durations), : len(ids)] = _alignment(durations)
    spec = torch.ones(1, 8, attn.size(2)) * 1e-4  # padded frames are "silent"
    spec[..., : sum(durations)] = _spec_with_silence(durations, {4})
    y_mask = torch.ones(1, 1, attn.size(2))
    y_mask[..., sum(durations) :] = 0
    padded = pause_targets(
        x, x_mask, attn, spec, y_mask, classes, silence_db=40.0, min_pause_frames=4
    )
    assert _gaps(padded) == _gaps(one)


# ---------------------------------------------------------------------------
# Pause loss
# ---------------------------------------------------------------------------


def _pause_case():
    ids = [BOS, PAD, A, PAD, COMMA, PAD, B, PAD, SPACE, PAD, C, PAD, PAD, D, PAD, EOS]
    durations = [2, 1, 5, 1, 6, 1, 5, 1, 1, 1, 5, 1, 2, 5, 1, 2]
    # comma: pause; space: no pause; double PAD: 2 silent frames (missing).
    return ids, durations, _targets(ids, durations, silent_tokens={4, 12})


def test_pause_loss_is_zero_when_durations_match_the_alignment():
    ids, durations, targets = _pause_case()
    log_w = torch.log(torch.tensor(durations, dtype=torch.float)).view(1, 1, -1)
    loss = pause_loss(log_w, torch.ones(1, 1, len(ids)), targets)
    assert loss.item() == pytest.approx(0.0, abs=1e-5)


def test_pause_loss_grows_for_too_short_and_too_long_pauses():
    ids, durations, targets = _pause_case()
    x_mask = torch.ones(1, 1, len(ids))
    log_w = torch.log(torch.tensor(durations, dtype=torch.float)).view(1, 1, -1)
    exact = pause_loss(log_w, x_mask, targets).item()
    for delta in (-1.5, 1.5):
        shifted = log_w.clone()
        shifted[..., 4] += delta  # the comma
        assert pause_loss(shifted, x_mask, targets).item() > exact + 0.1


def test_missing_and_non_candidate_tokens_do_not_change_the_loss():
    ids, durations, targets = _pause_case()
    x_mask = torch.ones(1, 1, len(ids))
    log_w = torch.log(torch.tensor(durations, dtype=torch.float)).view(1, 1, -1)
    log_w = log_w + 0.3  # some error everywhere
    base = pause_loss(log_w, x_mask, targets).item()
    changed = log_w.clone()
    changed[..., 11:13] += 5.0  # the double PAD (missing label)
    changed[..., 2] += 5.0  # phoneme a
    changed[..., 0] += 5.0  # BOS
    changed[..., 15] += 5.0  # EOS
    assert pause_loss(changed, x_mask, targets).item() == pytest.approx(base, abs=1e-6)


def test_pause_loss_without_labels_is_zero_and_finite():
    ids = [BOS, PAD, A, PAD, B, PAD, EOS]
    targets = _targets(ids, [2, 1, 5, 1, 5, 1, 2])
    log_w = torch.zeros(1, 1, len(ids), requires_grad=True)
    loss = pause_loss(log_w, torch.ones(1, 1, len(ids)), targets)
    assert torch.isfinite(loss) and loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(log_w.grad).all()


def test_group_log_durations_are_stable_for_large_values():
    log_w = torch.tensor([[[80.0, 80.0, -50.0]]])
    gap_index = torch.tensor([[0, 0, 1]])
    out = group_log_durations(log_w, gap_index, num_gaps=2)
    assert torch.isfinite(out).all()
    assert out[0, 0].item() == pytest.approx(80.0 + math.log(2.0), abs=1e-4)
    assert out[0, 1].item() == pytest.approx(0.0, abs=1e-6)  # log(1 + e^-50)


# ---------------------------------------------------------------------------
# Model wiring
# ---------------------------------------------------------------------------

TINY_MAP = {"_": [0], "^": [1], "$": [2], ",": [3], " ": [4]}
SPREAD = {"aux_f0": True, "aux_pitch_spread": True}
PAUSE = {"pause_loss": True, "phoneme_id_map": TINY_MAP}


def _make_model(**overrides):
    return aux_tests._make_model(**overrides)


def _batch(tmp_path, *, with_f0=True):
    """Two utterances with a comma (id 3) and a word boundary (id 4)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    rows = [
        aux_tests._write_utterance(tmp_path, "a", 48, seed=1),
        aux_tests._write_utterance(tmp_path, "b", 40, seed=2),
    ]
    rows[0]["phoneme_ids"] = [1, 0, 5, 0, 3, 0, 6, 0, 4, 0, 7, 0, 8, 0, 2]
    rows[1]["phoneme_ids"] = [1, 0, 9, 0, 0, 10, 0, 4, 0, 11, 0, 2]
    dataset = aux_tests.PiperDataset(
        [aux_tests._write_dataset(tmp_path, rows)], load_f0=with_f0
    )
    collate = aux_tests.UtteranceCollate(False, segment_size=8192, with_f0=with_f0)
    return collate([dataset[0], dataset[1]])


CONFIGS = {
    "off": {},
    "spread": SPREAD,
    "pause": {"aux_f0": True, **PAUSE},
    "both": {**SPREAD, **PAUSE},
}


def test_disabled_losses_change_nothing(tmp_path):
    plain = _make_model(aux_f0=True)
    off = _make_model(
        aux_f0=True,
        aux_pitch_spread=False,
        pause_loss=False,
        c_aux_pitch_spread=5.0,
        c_pause=5.0,
        pause_silence_db=10.0,
        pause_min_ms=500.0,
    )
    plain_sd, off_sd = plain.state_dict(), off.state_dict()
    assert list(plain_sd) == list(off_sd)
    assert all(torch.equal(plain_sd[k], off_sd[k]) for k in plain_sd)
    assert not hasattr(off, "pause_loss_fn") or off.pause_loss_fn is None

    plain_opts, _ = plain.configure_optimizers()
    off_opts, _ = off.configure_optimizers()
    for a, b in zip(plain_opts, off_opts, strict=True):
        assert len(a.param_groups) == len(b.param_groups)
        assert [p.shape for g in a.param_groups for p in g["params"]] == [
            p.shape for g in b.param_groups for p in g["params"]
        ]

    batch = _batch(tmp_path / "b")
    plain_loss, plain_logs = aux_tests._run_generator_step(plain, batch)
    off_loss, off_logs = aux_tests._run_generator_step(off, batch)
    assert plain_loss.item() == off_loss.item()
    assert plain_logs == off_logs
    assert not any("spread" in k or "pause" in k for k in off_logs)


def test_enabling_the_losses_adds_no_parameters_or_checkpoint_keys():
    plain = _make_model(aux_f0=True)
    both = _make_model(**CONFIGS["both"])
    plain_sd, both_sd = plain.state_dict(), both.state_dict()
    assert list(plain_sd) == list(both_sd)
    assert all(torch.equal(plain_sd[k], both_sd[k]) for k in plain_sd)
    assert [n for n, _ in plain._generator_named_params()] == [
        n for n, _ in both._generator_named_params()
    ]


@pytest.mark.parametrize("name", list(CONFIGS))
def test_each_configuration_runs_a_training_step(tmp_path, name):
    model = _make_model(**CONFIGS[name])
    loss, logged = aux_tests._run_generator_step(model, _batch(tmp_path / name))
    assert torch.isfinite(loss)
    assert math.isfinite(logged["loss_gen_all"])
    assert ("loss_aux_pitch_spread" in logged) == ("spread" in name or name == "both")
    assert ("loss_pause" in logged) == (name in ("pause", "both"))
    if "loss_pause" in logged:
        # Teacher rates for checking the thresholds on a corpus.
        assert 0.0 <= logged["pause_labeled_frac"] <= 1.0
        assert 0.0 <= logged["pause_present_frac"] <= 1.0
    for key in ("loss_aux_pitch_spread", "loss_pause"):
        if key in logged:
            assert math.isfinite(logged[key])
    loss.backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def _grads_of(model, loss):
    model.zero_grad(set_to_none=True)
    loss.backward()

    def has(module):
        return any(
            p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()
        )

    g = model.model_g
    return {
        "aux_head": model.aux_head is not None and has(model.aux_head),
        "enc_p": has(g.enc_p),
        "dp": has(g.dp),
        "prosody_proj": g.prosody_proj is not None and has(g.prosody_proj),
        "enc_q": has(g.enc_q),
        "flow": has(g.flow),
        "dec": has(g.dec),
    }


def _forward(model, batch, **kwargs):
    torch.manual_seed(123)
    return model.model_g(
        batch.phoneme_ids,
        batch.phoneme_lengths,
        batch.spectrograms,
        batch.spectrogram_lengths,
        prosody_features=batch.prosody_features,
        **kwargs,
    )


def test_pitch_spread_reaches_the_head_and_the_text_encoder_only(tmp_path):
    model = _make_model(**SPREAD)
    batch = _batch(tmp_path / "s")
    out = _forward(model, batch)
    losses = model.aux_head.compute_losses(
        out.latents[2],
        out.y_mask,
        batch.spectrograms,
        batch.f0,
        batch.vuv,
        batch.f0_mask,
        batch.speaker_ids,
        pitch_spread=True,
    )
    assert losses["pitch_spread"].item() > 0
    grads = _grads_of(model, losses["pitch_spread"])
    assert grads["aux_head"] and grads["enc_p"]
    assert not any(grads[k] for k in ("dp", "prosody_proj", "enc_q", "flow", "dec"))


@pytest.mark.parametrize("use_sdp", [True, False])
def test_pause_loss_reaches_the_duration_predictor_only(tmp_path, use_sdp):
    model = _make_model(use_sdp=use_sdp, **PAUSE)
    batch = _batch(tmp_path / "p", with_f0=False)
    out = _forward(model, batch, return_log_durations=True)
    assert out.log_durations is not None
    assert out.log_durations.shape == out.x_mask.shape
    loss = model.pause_loss_fn(
        batch.phoneme_ids,
        out.x_mask,
        out.attention,
        batch.spectrograms,
        out.y_mask,
        out.log_durations,
    )
    assert torch.isfinite(loss) and loss.item() > 0
    grads = _grads_of(model, loss)
    assert grads["dp"]
    assert not any(grads[k] for k in ("enc_p", "enc_q", "flow", "dec", "aux_head"))


def test_pause_prediction_is_deterministic_and_leaves_forward_unchanged(tmp_path):
    model = _make_model(**PAUSE)
    batch = _batch(tmp_path / "d", with_f0=False)
    plain = _forward(model, batch)
    with_pred = _forward(model, batch, return_log_durations=True)
    assert plain.log_durations is None
    # The alignment and the duration loss come before the extra prediction.
    assert torch.equal(plain.attention, with_pred.attention)
    assert torch.equal(plain.duration_loss, with_pred.duration_loss)
    again = _forward(model, batch, return_log_durations=True)
    assert torch.equal(with_pred.log_durations, again.log_durations)


def test_pitch_spread_needs_the_f0_head():
    with pytest.raises(ValueError, match="--aux-f0"):
        _make_model(aux_pitch_spread=True)


def test_pitch_spread_needs_f0_in_the_batch(tmp_path):
    model = _make_model(**SPREAD)
    with pytest.raises(ValueError, match="--extract-f0"):
        aux_tests._run_generator_step(model, _batch(tmp_path / "n", with_f0=False))


def test_pitch_spread_rejects_a_training_split_without_f0(tmp_path):
    rows = [
        aux_tests._write_utterance(tmp_path, f"u{i}", 40, write_f0=False)
        for i in range(4)
    ]
    with pytest.raises(ValueError, match="--extract-f0"):
        _make_model(
            dataset=[aux_tests._write_dataset(tmp_path, rows)],
            dataset_dir=tmp_path,
            **SPREAD,
        )


def test_pause_loss_rejects_a_frozen_duration_predictor():
    with pytest.raises(ValueError, match="--freeze-dp"):
        _make_model(freeze_dp=True, **PAUSE)


def _multispeaker_fine_tune_args(*flags):
    from piper_train.__main__ import apply_transfer_defaults, create_parser

    args = create_parser().parse_args(
        [
            "--dataset-dir",
            "/tmp/test",
            "--batch-size",
            "4",
            "--resume-from-multispeaker-checkpoint",
            "/fake/path.ckpt",
            "--pause-loss",
            *flags,
        ]
    )
    apply_transfer_defaults(args, num_speakers=1, num_languages=1)
    return args


def test_pause_loss_in_a_multispeaker_fine_tune_needs_no_freeze_dp():
    """The automatic freeze blocks it; the error names the way out (#1447)."""
    args = _multispeaker_fine_tune_args()
    with pytest.raises(ValueError, match="--no-freeze-dp"):
        _make_model(freeze_dp=args.freeze_dp, **PAUSE)


def test_pause_loss_runs_in_a_multispeaker_fine_tune_with_no_freeze_dp():
    args = _multispeaker_fine_tune_args("--no-freeze-dp")
    model = _make_model(freeze_dp=args.freeze_dp, **PAUSE)
    assert model.pause_loss_fn is not None


def test_pause_loss_reads_the_dataset_config(tmp_path):
    import json

    (tmp_path / "config.json").write_text(
        json.dumps({"phoneme_id_map": TINY_MAP}), encoding="utf-8"
    )
    model = _make_model(pause_loss=True, dataset_dir=tmp_path)
    classes = model.pause_loss_fn.token_classes
    assert classes[3] == TOKEN_PAUSE and classes[0] == TOKEN_PAD


def test_pause_loss_without_a_phoneme_id_map_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="phoneme_id_map"):
        _make_model(pause_loss=True, dataset_dir=tmp_path)


def test_pause_loss_works_without_f0(tmp_path):
    model = _make_model(**PAUSE)
    loss, logged = aux_tests._run_generator_step(
        model, _batch(tmp_path / "nf", with_f0=False)
    )
    assert torch.isfinite(loss) and "loss_pause" in logged


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse(*extra):
    from piper_train.__main__ import create_parser

    return create_parser().parse_args(
        ["--dataset-dir", "/tmp/x", "--batch-size", "4", *extra]
    )


def test_cli_flags_default_off():
    args = _parse()
    assert (args.aux_pitch_spread, args.pause_loss) == (False, False)
    assert (args.c_aux_pitch_spread, args.c_pause) == (1.0, 1.0)
    assert (args.pause_silence_db, args.pause_min_ms) == (40.0, 50.0)


def test_cli_flags_parse():
    args = _parse(
        "--aux-pitch-spread",
        "--c-aux-pitch-spread",
        "0.5",
        "--pause-loss",
        "--c-pause",
        "2",
        "--pause-silence-db",
        "35",
        "--pause-min-ms",
        "80",
    )
    assert (args.aux_pitch_spread, args.pause_loss) == (True, True)
    assert (args.c_aux_pitch_spread, args.c_pause) == (0.5, 2.0)
    assert (args.pause_silence_db, args.pause_min_ms) == (35.0, 80.0)


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--c-pause", "-1"),
        ("--c-aux-pitch-spread", "nan"),
        ("--pause-silence-db", "0"),
        ("--pause-min-ms", "-5"),
    ],
)
def test_cli_rejects_bad_values(flag, value):
    with pytest.raises(SystemExit):
        _parse(flag, value)


# ---------------------------------------------------------------------------
# Export: the losses leave the ONNX graph unchanged
# ---------------------------------------------------------------------------


def test_export_is_unchanged(monkeypatch, tmp_path):
    plain = aux_tests._export(
        monkeypatch,
        aux_tests._save_ckpt(_make_model(), tmp_path / "p.ckpt"),
        tmp_path / "p.onnx",
    )
    both = aux_tests._export(
        monkeypatch,
        aux_tests._save_ckpt(_make_model(**CONFIGS["both"]), tmp_path / "b.ckpt"),
        tmp_path / "b.onnx",
    )
    assert aux_tests._io_names(both) == aux_tests._io_names(plain)
    assert aux_tests._initializer_digests(both) == aux_tests._initializer_digests(plain)


def test_cpu_smoke_trains_with_both_losses(tmp_path):
    import json

    import pytorch_lightning as pl

    data = tmp_path / "data"
    data.mkdir()
    rows = []
    for i in range(5):
        row = aux_tests._write_utterance(data, f"u{i}", 48 + 4 * i, seed=i)
        row["phoneme_ids"] = [1, 0, 5, 0, 3, 0, 6, 0, 4, 0, 7, 0, 0, 8, 0, 2]
        rows.append(row)
    unvoiced = aux_tests._write_utterance(
        data, "unvoiced", 56, voiced=torch.zeros(56), f0=torch.full((56,), 80.0)
    )
    rows.append(unvoiced)
    (data / "config.json").write_text(
        json.dumps({"phoneme_id_map": TINY_MAP}), encoding="utf-8"
    )
    model = _make_model(
        dataset=[aux_tests._write_dataset(data, rows)],
        dataset_dir=data,
        max_epochs=1,
        aux_f0=True,
        aux_pitch_spread=True,
        pause_loss=True,
    )
    dp_before = {k: v.clone() for k, v in model.model_g.dp.state_dict().items()}
    trainer = pl.Trainer(
        accelerator="cpu",
        max_steps=4,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
        num_sanity_val_steps=0,
    )
    trainer.fit(model)
    metrics = trainer.callback_metrics
    for name in ("loss_aux_pitch_spread", "loss_pause", "loss_gen_all"):
        assert torch.isfinite(metrics[name]), name
    dp_after = model.model_g.dp.state_dict()
    assert any(not torch.equal(dp_before[k], dp_after[k]) for k in dp_before)
