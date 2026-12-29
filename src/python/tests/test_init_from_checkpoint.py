"""``--init-from-checkpoint`` and the training-scope options.

Continuing the public zs-v1 base (a checkpoint without optimizer state) used
to depend on ``--resume_from_checkpoint`` failing inside Lightning and falling
back to a ``strict=False`` weights-only load. This file pins the explicit
path and the options that restrict what such a run trains:

* ``--init-from-checkpoint PATH`` loads the weights (generator,
  discriminator, DINO teacher / center) and the EMA state, starts at epoch 0
  with a new optimizer, and refuses missing / unexpected keys and shape
  mismatches unless ``--init-allow-missing`` / ``--init-allow-unexpected``
  name them. It cannot be combined with the three resume options.
* ``--train-only PATTERN`` trains only the matching generator parameters.
* ``--train-embedding-rows NAME=ROWS`` / ``--train-phoneme-rows SYMBOL``
  train only the chosen rows of an embedding, in a parameter group without
  weight decay, so the other rows stay bit-identical.
* All of it is off by default: same optimizer layout, same state_dict keys,
  same ONNX.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from pathlib import Path

import pytest


torch = pytest.importorskip("torch", reason="torch required")
pytest.importorskip("pytorch_lightning", reason="pytorch_lightning required")

import piper_train.__main__ as train_main  # noqa: E402
from piper_train.vits.lightning import VitsModel  # noqa: E402
from piper_train.vits.train_scope import (  # noqa: E402
    parse_embedding_rows,
    parse_row_list,
)


pytestmark = [pytest.mark.unit, pytest.mark.training]

HOP = 256
SPEC_CHANNELS = 513
NUM_SYMBOLS = 20
PHONEME_ID_MAP = {
    "_": [0],
    "^": [1],
    "$": [2],
    "a": [5],
    "i": [6],
    "u": [7],
    "e": [8],
    # ẽ: the row the end-to-end run trains by symbol
    "\u1ebd": [9],
}

TINY = {
    "num_symbols": NUM_SYMBOLS,
    "num_speakers": 1,
    "num_languages": 3,
    "hidden_channels": 32,
    "inter_channels": 32,
    "filter_channels": 64,
    "n_heads": 2,
    "n_layers": 1,
    "upsample_rates": (4, 4),
    "upsample_kernel_sizes": (16, 16),
    "upsample_initial_channel": 32,
    "use_wavlm_discriminator": False,
    "batch_size": 2,
    "num_workers": 0,
    "d_update_interval": 1,
    "validation_split": 0.0,
    "num_test_examples": 0,
}


def _make_model(**overrides):
    torch.manual_seed(0)
    return VitsModel(**{**TINY, "dataset": None, **overrides})


def _save_ckpt(model, path: Path, **extra) -> Path:
    import pytorch_lightning as pl

    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
            **extra,
        },
        path,
    )
    return path


def _ema_state(model, offset: float = 1.0, num_updates: int = 100) -> dict:
    """An EMA state that differs from the raw decoder weights."""
    return {
        "decay": 0.9995,
        "num_updates": num_updates,
        "shadow_params": {
            name: param.detach().clone() + offset
            for name, param in model.model_g.dec.named_parameters()
        },
    }


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_parse_row_list():
    assert parse_row_list("5") == [5]
    assert parse_row_list("3,5-7,3") == [3, 5, 6, 7]
    for bad in ("", "a", "7-5", "-1", "1,,2"):
        with pytest.raises(ValueError):
            parse_row_list(bad)


def test_parse_embedding_rows_merges_repeated_names():
    rows = parse_embedding_rows(
        [
            "model_g.emb_lang.weight=5",
            "model_g.enc_p.emb.weight=3,4",
            "model_g.emb_lang.weight=1",
        ]
    )
    assert rows == {
        "model_g.emb_lang.weight": [1, 5],
        "model_g.enc_p.emb.weight": [3, 4],
    }
    for bad in ("model_g.emb_lang.weight", "=5", "model_g.emb_lang.weight="):
        with pytest.raises(ValueError):
            parse_embedding_rows([bad])


def test_cli_defaults_leave_everything_off():
    args = train_main.create_parser().parse_args(
        ["--dataset-dir", "/x", "--batch-size", "2"]
    )
    assert args.init_from_checkpoint is None
    assert args.init_allow_missing is None
    assert args.init_allow_unexpected is None
    assert args.train_only is None
    assert args.train_embedding_rows is None
    assert args.train_phoneme_rows is None


# ---------------------------------------------------------------------------
# Off by default
# ---------------------------------------------------------------------------


def test_off_keeps_the_optimizer_layout_and_state_dict_keys():
    plain = _make_model()
    scoped_none = _make_model(train_only=None, train_embedding_rows=None)
    assert list(plain.state_dict()) == list(scoped_none.state_dict())
    (g_plain, d_plain), _ = plain.configure_optimizers()
    (g_none, _), _ = scoped_none.configure_optimizers()
    assert len(g_plain.param_groups) == len(g_none.param_groups) == 1
    assert "weight_decay" in g_plain.param_groups[0]
    assert g_plain.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    assert [p.shape for p in g_plain.param_groups[0]["params"]] == [
        p.shape for p in g_none.param_groups[0]["params"]
    ]
    assert all(p.requires_grad for p in plain.model_g.parameters())


def test_scope_does_not_change_state_dict_keys():
    plain = _make_model()
    scoped = _make_model(
        train_only=["model_g.emb_lang"],
        train_embedding_rows={"model_g.enc_p.emb.weight": [9]},
    )
    assert list(plain.state_dict()) == list(scoped.state_dict())
    assert all(
        torch.equal(v, scoped.state_dict()[k]) for k, v in plain.state_dict().items()
    )


# ---------------------------------------------------------------------------
# Training scope
# ---------------------------------------------------------------------------


def test_train_only_freezes_everything_else_in_the_generator():
    model = _make_model(train_only=["model_g.emb_lang.weight", "model_g.enc_p.proj"])
    (opt_g, opt_d), _ = model.configure_optimizers()
    trainable = {
        n
        for n, p in model.named_parameters()
        if p.requires_grad and n.startswith("model_g.")
    }
    assert trainable == {
        "model_g.emb_lang.weight",
        "model_g.enc_p.proj.weight",
        "model_g.enc_p.proj.bias",
    }
    ids = {id(p) for g in opt_g.param_groups for p in g["params"]}
    assert ids == {id(p) for n, p in model.named_parameters() if n in trainable}
    # The discriminator is not restricted.
    assert all(p.requires_grad for p in model.model_d.parameters())
    assert len(opt_d.param_groups[0]["params"]) == len(list(model.model_d.parameters()))
    assert [n for n, _ in model._generator_named_params()] == sorted(
        trainable, key=[n for n, _ in model.named_parameters()].index
    )


def test_embedding_rows_get_their_own_group_without_weight_decay():
    model = _make_model(
        train_only=["model_g.enc_p.proj"],
        train_embedding_rows={
            "model_g.emb_lang.weight": [2],
            "model_g.enc_p.emb.weight": [9],
        },
    )
    (opt_g, _), _ = model.configure_optimizers()
    assert len(opt_g.param_groups) == 2
    full, rows = opt_g.param_groups
    assert full["weight_decay"] == pytest.approx(0.01)
    assert rows["weight_decay"] == 0.0
    named = dict(model.named_parameters())
    assert {id(p) for p in rows["params"]} == {
        id(named["model_g.emb_lang.weight"]),
        id(named["model_g.enc_p.emb.weight"]),
    }
    flat = [p for g in opt_g.param_groups for p in g["params"]]
    assert [id(p) for _, p in model._generator_named_params()] == [id(p) for p in flat]


def test_optimizer_steps_leave_unselected_rows_and_parameters_bit_identical():
    model = _make_model(
        train_only=["model_g.enc_p.proj"],
        train_embedding_rows={
            "model_g.emb_lang.weight": [2],
            "model_g.enc_p.emb.weight": [5, 9],
        },
    )
    (opt_g, _), _ = model.configure_optimizers()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    for step in range(3):
        opt_g.zero_grad()
        loss = 0
        for _, p in model._generator_named_params():
            loss = loss + (p * (step + 1.0)).square().sum()
        # Gradient on every row and on frozen parameters' neighbours.
        loss.backward()
        opt_g.step()
    after = dict(model.named_parameters())
    emb_lang_b, emb_lang_a = (
        before["model_g.emb_lang.weight"],
        after["model_g.emb_lang.weight"],
    )
    assert torch.equal(emb_lang_b[:2], emb_lang_a[:2])
    assert not torch.equal(emb_lang_b[2], emb_lang_a[2])
    emb_b, emb_a = before["model_g.enc_p.emb.weight"], after["model_g.enc_p.emb.weight"]
    keep = [r for r in range(NUM_SYMBOLS) if r not in (5, 9)]
    assert torch.equal(emb_b[keep], emb_a[keep])
    assert not torch.equal(emb_b[5], emb_a[5]) and not torch.equal(emb_b[9], emb_a[9])
    assert not torch.equal(
        before["model_g.enc_p.proj.weight"], after["model_g.enc_p.proj.weight"]
    )
    for name, value in before.items():
        if name.startswith("model_g.") and name not in (
            "model_g.emb_lang.weight",
            "model_g.enc_p.emb.weight",
            "model_g.enc_p.proj.weight",
            "model_g.enc_p.proj.bias",
        ):
            assert torch.equal(value, after[name]), name


def test_masked_rows_stay_zero_even_with_a_non_finite_gradient():
    model = _make_model(train_embedding_rows={"model_g.emb_lang.weight": [2]})
    model.configure_optimizers()
    weight = dict(model.named_parameters())["model_g.emb_lang.weight"]
    grad = torch.full_like(weight, float("nan"))
    weight.backward(grad)
    assert torch.equal(weight.grad[:2], torch.zeros_like(weight.grad[:2]))
    assert torch.isnan(weight.grad[2]).all()


def test_rows_without_train_only_keep_the_rest_trainable():
    model = _make_model(train_embedding_rows={"model_g.emb_lang.weight": [2]})
    (opt_g, _), _ = model.configure_optimizers()
    assert all(p.requires_grad for p in model.model_g.parameters())
    assert len(opt_g.param_groups) == 2
    assert opt_g.param_groups[1]["weight_decay"] == 0.0


def test_freeze_dp_still_applies_inside_the_scope():
    model = _make_model(train_only=["model_g.dp", "model_g.emb_lang"], freeze_dp=True)
    model.configure_optimizers()
    trainable = {n for n, p in model.model_g.named_parameters() if p.requires_grad}
    assert trainable == {"emb_lang.weight"}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"train_only": ["model_g.no_such_module"]}, "matches no generator parameter"),
        ({"train_only": ["model_d"]}, "matches no generator parameter"),
        (
            {"train_embedding_rows": {"model_g.no_such.weight": [0]}},
            "not a generator parameter",
        ),
        ({"train_embedding_rows": {"model_g.enc_p.proj.bias": [0]}}, "2-D"),
        ({"train_embedding_rows": {"model_g.emb_lang.weight": [3]}}, "out of range"),
        (
            {"train_embedding_rows": {"model_g.dp.pre.weight": [0]}, "freeze_dp": True},
            "--freeze-dp",
        ),
    ],
)
def test_invalid_scope_is_an_error(overrides, message):
    with pytest.raises(ValueError, match=message):
        _make_model(**overrides)


# ---------------------------------------------------------------------------
# --init-from-checkpoint (loader)
# ---------------------------------------------------------------------------


def test_init_loads_weights_dino_teacher_and_ema(tmp_path):
    from piper_train.vits.ema import EMACallback
    from piper_train.vits.init_checkpoint import load_init_checkpoint

    src = _make_model(num_speakers=3)
    with torch.no_grad():
        src.dino_center.add_(0.25)
        for p in src.spk_proj_teacher.parameters():
            p.add_(0.5)
    ema = _ema_state(src)
    path = _save_ckpt(
        src, tmp_path / "base.ckpt", ema_generator_state=ema, ema_spk_proj_state=None
    )

    torch.manual_seed(1)
    dst = VitsModel(**{**TINY, "num_speakers": 3, "dataset": None})
    callback = EMACallback(decay=0.9995)
    load_init_checkpoint(path, dst, ema_callback=callback)

    for key, value in src.state_dict().items():
        assert torch.equal(value, dst.state_dict()[key]), key
    assert torch.equal(dst.dino_center, src.dino_center)
    assert callback.ema_generator is not None
    assert callback.ema_generator.num_updates == 100
    for name, value in ema["shadow_params"].items():
        assert torch.equal(callback.ema_generator.shadow_params[name], value), name


def test_init_without_ema_state_logs_that_ema_starts_from_the_weights(tmp_path, caplog):
    from piper_train.vits.ema import EMACallback
    from piper_train.vits.init_checkpoint import load_init_checkpoint

    path = _save_ckpt(_make_model(), tmp_path / "base.ckpt")
    callback = EMACallback()
    with caplog.at_level(logging.INFO):
        load_init_checkpoint(path, _make_model(), ema_callback=callback)
    assert callback.ema_generator is None
    assert "no EMA state" in caplog.text


def _disc_ema_state(model, offset: float = 2.0, num_updates: int = 100) -> dict:
    """An EMA state for the discriminators that differs from their weights."""
    return {
        "decay": 0.9995,
        "num_updates": num_updates,
        "shadow_params": {
            name: param.detach().clone() + offset
            for name, param in model.model_d.named_parameters()
        },
    }


def test_init_reset_ema_starts_the_ema_from_the_loaded_weights(tmp_path, caplog):
    from piper_train.vits.ema import EMACallback
    from piper_train.vits.init_checkpoint import load_init_checkpoint

    torch.manual_seed(1)
    src = VitsModel(**{**TINY, "dataset": None})
    ema = _ema_state(src)
    path = _save_ckpt(
        src,
        tmp_path / "base.ckpt",
        ema_generator_state=ema,
        ema_discriminator_state=_disc_ema_state(src),
    )
    dst = _make_model()
    callback = EMACallback()
    with caplog.at_level(logging.INFO):
        load_init_checkpoint(path, dst, ema_callback=callback, reset_ema=True)
    assert "not used" in caplog.text
    # Nothing is restored: the shadows are built when the fit starts, from the
    # weights the model holds then (the loaded ones).
    assert callback.ema_generator is None
    assert callback.ema_discriminator is None
    callback.on_fit_start(None, dst)
    assert callback.ema_generator.num_updates == 0
    loaded = dict(src.model_g.dec.named_parameters())
    for name, shadow in callback.ema_generator.shadow_params.items():
        assert torch.equal(shadow, loaded[name]), name
        assert not torch.equal(shadow, ema["shadow_params"][name]), name
    assert callback.ema_discriminator is None


@pytest.mark.parametrize(
    ("src_overrides", "dst_overrides", "message"),
    [
        ({}, {"aux_energy": True}, "missing"),
        ({"aux_energy": True}, {}, "unexpected"),
        ({}, {"num_symbols": NUM_SYMBOLS + 1}, "shape"),
    ],
)
def test_init_refuses_key_and_shape_mismatches(
    tmp_path, src_overrides, dst_overrides, message
):
    from piper_train.vits.init_checkpoint import load_init_checkpoint

    path = _save_ckpt(_make_model(**src_overrides), tmp_path / "base.ckpt")
    with pytest.raises(RuntimeError, match=message):
        load_init_checkpoint(path, _make_model(**dst_overrides))


def test_init_allow_options_name_the_tolerated_keys(tmp_path):
    from piper_train.vits.init_checkpoint import load_init_checkpoint

    src = _make_model()
    path = _save_ckpt(src, tmp_path / "base.ckpt")
    dst = _make_model(aux_energy=True)
    head = {k: v.clone() for k, v in dst.aux_head.state_dict().items()}
    load_init_checkpoint(path, dst, allow_missing=["aux_head.*"])
    assert all(torch.equal(v, dst.aux_head.state_dict()[k]) for k, v in head.items())
    assert torch.equal(dst.model_g.emb_lang.weight, src.model_g.emb_lang.weight)

    path2 = _save_ckpt(_make_model(aux_energy=True), tmp_path / "aux.ckpt")
    load_init_checkpoint(path2, _make_model(), allow_unexpected=["aux_head"])


@pytest.mark.parametrize("damage", ["extra", "shape"])
def test_init_refuses_mismatched_ema_state(tmp_path, damage):
    from piper_train.vits.ema import EMACallback
    from piper_train.vits.init_checkpoint import load_init_checkpoint

    src = _make_model()
    ema = _ema_state(src)
    first = next(iter(ema["shadow_params"]))
    if damage == "extra":
        ema["shadow_params"]["no_such.weight"] = torch.zeros(1)
    else:
        ema["shadow_params"][first] = torch.zeros(1)
    path = _save_ckpt(src, tmp_path / "base.ckpt", ema_generator_state=ema)
    with pytest.raises(RuntimeError, match="EMA"):
        load_init_checkpoint(path, _make_model(), ema_callback=EMACallback())


def test_init_accepts_an_ema_state_covering_part_of_the_decoder(tmp_path):
    """A run that kept the decoder frozen saves an EMA that tracks nothing."""
    from piper_train.vits.ema import EMACallback
    from piper_train.vits.init_checkpoint import load_init_checkpoint

    src = _make_model()
    ema = _ema_state(src)
    ema["shadow_params"] = {}
    path = _save_ckpt(src, tmp_path / "base.ckpt", ema_generator_state=ema)
    callback = EMACallback()
    load_init_checkpoint(path, _make_model(), ema_callback=callback)
    assert callback.ema_generator.shadow_params == {}


# ---------------------------------------------------------------------------
# Entry point: python -m piper_train
# ---------------------------------------------------------------------------


class _SmallVits(VitsModel):
    """VitsModel with the tiny decoder width (no CLI flag sets it)."""

    def __init__(self, **kwargs):
        kwargs["upsample_initial_channel"] = TINY["upsample_initial_channel"]
        super().__init__(**kwargs)


def _write_dataset(root: Path) -> Path:
    root.mkdir(parents=True)
    rows = []
    for i, lid in enumerate((2, 0, 2, 1, 2, 2)):
        frames = 48 + 4 * i
        gen = torch.Generator().manual_seed(i)
        torch.save(
            (torch.rand(1, frames * HOP, generator=gen) - 0.5) * 0.2, root / f"u{i}.pt"
        )
        torch.save(
            (torch.rand(SPEC_CHANNELS, frames, generator=gen) + 0.01).half(),
            root / f"u{i}.spec.pt",
        )
        rows.append(
            {
                "phoneme_ids": [1, 0, 5, 0, 9, 0, 6, 0, 7, 0, 8, 0, 2],
                "audio_norm_path": f"u{i}.pt",
                "audio_spec_path": f"u{i}.spec.pt",
                "text": f"u{i}",
                "language_id": lid,
            }
        )
    (root / "dataset.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    (root / "config.json").write_text(
        json.dumps(
            {
                "num_symbols": NUM_SYMBOLS,
                "num_speakers": 1,
                "num_languages": 3,
                "audio": {"sample_rate": 22050},
                "phoneme_id_map": PHONEME_ID_MAP,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return root


def _cli(dataset: Path, out: Path, *extra: str) -> list[str]:
    return [
        "piper_train",
        "--dataset-dir",
        str(dataset),
        "--default_root_dir",
        str(out),
        "--accelerator",
        "cpu",
        "--devices",
        "1",
        "--precision",
        "32-true",
        "--no-wavlm",
        "--batch-size",
        "2",
        "--validation-split",
        "0",
        "--num-test-examples",
        "0",
        "--num-workers",
        "0",
        "--no-pin-memory",
        "--max_epochs",
        "1",
        "--checkpoint-epochs",
        "1",
        "--hidden-channels",
        "32",
        "--inter-channels",
        "32",
        "--filter-channels",
        "64",
        "--n-layers",
        "1",
        "--n-heads",
        "2",
        "--disable_auto_lr_scaling",
        *extra,
    ]


def _run_main(monkeypatch, argv: list[str]) -> None:
    monkeypatch.setattr(train_main, "VitsModel", _SmallVits)
    monkeypatch.setattr(train_main, "WANDB_AVAILABLE", False)
    monkeypatch.setattr(sys, "argv", argv)
    train_main.main()


def test_main_init_from_checkpoint_trains_only_the_chosen_rows(monkeypatch, tmp_path):
    dataset = _write_dataset(tmp_path / "data")
    base = _make_model()
    ema = _ema_state(base)
    init = _save_ckpt(
        base, tmp_path / "base.ckpt", ema_generator_state=ema, ema_spk_proj_state=None
    )

    out = tmp_path / "out"
    _run_main(
        monkeypatch,
        _cli(
            dataset,
            out,
            "--init-from-checkpoint",
            str(init),
            "--train-only",
            "model_g.enc_p.proj",
            "--train-embedding-rows",
            "model_g.emb_lang.weight=2",
            "--train-phoneme-rows",
            "\u1ebd",
        ),
    )

    saved = torch.load(
        out / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False
    )
    assert saved["epoch"] == 0
    assert saved["global_step"] >= 1
    before = base.state_dict()
    after = saved["state_dict"]
    assert list(before) == list(after)

    trained = {
        "model_g.emb_lang.weight",
        "model_g.enc_p.emb.weight",
        "model_g.enc_p.proj.weight",
        "model_g.enc_p.proj.bias",
    }
    for key, value in before.items():
        if key.startswith("model_g.") and key not in trained:
            assert torch.equal(value, after[key]), key
    assert torch.equal(
        before["model_g.emb_lang.weight"][:2], after["model_g.emb_lang.weight"][:2]
    )
    assert not torch.equal(
        before["model_g.emb_lang.weight"][2], after["model_g.emb_lang.weight"][2]
    )
    keep = [r for r in range(NUM_SYMBOLS) if r != 9]
    assert torch.equal(
        before["model_g.enc_p.emb.weight"][keep],
        after["model_g.enc_p.emb.weight"][keep],
    )
    assert not torch.equal(
        before["model_g.enc_p.emb.weight"][9], after["model_g.enc_p.emb.weight"][9]
    )
    assert not torch.equal(
        before["model_g.enc_p.proj.weight"], after["model_g.enc_p.proj.weight"]
    )
    # The discriminator trains as usual.
    assert any(
        not torch.equal(before[k], after[k]) for k in before if k.startswith("model_d.")
    )

    # New optimizer: the rows sit in a group without weight decay.
    groups = saved["optimizer_states"][0]["param_groups"]
    assert [g["weight_decay"] for g in groups] == [pytest.approx(0.01), 0.0]
    hp = saved["hyper_parameters"]
    assert hp["train_only"] == ["model_g.enc_p.proj"]
    assert hp["train_embedding_rows"] == {
        "model_g.emb_lang.weight": [2],
        "model_g.enc_p.emb.weight": [9],
    }

    # EMA continued from the checkpoint's state; the frozen decoder keeps it.
    ema_after = saved["ema_generator_state"]
    # global_step counts the generator and the discriminator steps.
    batches = saved["global_step"] // 2
    assert batches == 3
    assert ema_after["num_updates"] == ema["num_updates"] + batches
    for name, value in ema["shadow_params"].items():
        assert torch.equal(value, ema_after["shadow_params"][name]), name


def test_main_init_from_checkpoint_without_scope_loads_every_weight(
    monkeypatch, tmp_path, caplog
):
    dataset = _write_dataset(tmp_path / "data")
    base = _make_model()
    init = _save_ckpt(base, tmp_path / "base.ckpt")
    out = tmp_path / "out"
    with caplog.at_level(logging.INFO):
        _run_main(
            monkeypatch,
            _cli(
                dataset,
                out,
                "--init-from-checkpoint",
                str(init),
                "--limit-train-batches",
                "1",
            ),
        )
    assert "Graceful resume failed" not in caplog.text
    assert "no EMA state" in caplog.text
    saved = torch.load(
        out / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False
    )
    assert saved["epoch"] == 0 and saved["global_step"] == 2  # one G + one D step
    assert len(saved["optimizer_states"][0]["param_groups"]) == 1


@pytest.mark.parametrize(
    "other",
    [
        "--resume_from_checkpoint",
        "--resume_from_single_speaker_checkpoint",
        "--resume-from-multispeaker-checkpoint",
    ],
)
def test_main_refuses_init_with_a_resume_option(monkeypatch, tmp_path, other, capsys):
    dataset = _write_dataset(tmp_path / "data")
    init = _save_ckpt(_make_model(), tmp_path / "base.ckpt")
    with pytest.raises(SystemExit) as exc:
        _run_main(
            monkeypatch,
            _cli(
                dataset,
                tmp_path / "out",
                "--init-from-checkpoint",
                str(init),
                other,
                str(init),
            ),
        )
    assert exc.value.code == 2
    assert "--init-from-checkpoint" in capsys.readouterr().err


def test_main_refuses_allow_options_without_init(monkeypatch, tmp_path, capsys):
    dataset = _write_dataset(tmp_path / "data")
    with pytest.raises(SystemExit):
        _run_main(
            monkeypatch,
            _cli(dataset, tmp_path / "out", "--init-allow-missing", "aux_head.*"),
        )
    assert "--init-from-checkpoint" in capsys.readouterr().err


def test_main_refuses_an_unknown_phoneme_symbol(monkeypatch, tmp_path, capsys):
    dataset = _write_dataset(tmp_path / "data")
    with pytest.raises(SystemExit):
        _run_main(
            monkeypatch,
            _cli(dataset, tmp_path / "out", "--train-phoneme-rows", "\u0169"),
        )
    assert "phoneme_id_map" in capsys.readouterr().err


@pytest.mark.parametrize("reset", [False, True], ids=["default", "init-reset-ema"])
def test_main_init_ema_start_follows_init_reset_ema(monkeypatch, tmp_path, reset):
    """The EMA when the fit starts: the checkpoint's, or the loaded weights."""
    from piper_train.vits.ema import EMACallback

    seen = {}

    class _RecordingEMA(EMACallback):
        def on_fit_start(self, trainer, model):
            super().on_fit_start(trainer, model)
            seen["num_updates"] = self.ema_generator.num_updates
            seen["shadow"] = {
                k: v.detach().clone()
                for k, v in self.ema_generator.shadow_params.items()
            }
            seen["weights"] = {
                k: p.detach().clone() for k, p in model.model_g.dec.named_parameters()
            }
            seen["disc"] = self.ema_discriminator

    monkeypatch.setattr(train_main, "EMACallback", _RecordingEMA)
    dataset = _write_dataset(tmp_path / "data")
    base = _make_model()
    ema = _ema_state(base)
    init = _save_ckpt(
        base,
        tmp_path / "base.ckpt",
        ema_generator_state=ema,
        ema_spk_proj_state=None,
        ema_discriminator_state=_disc_ema_state(base),
    )
    out = tmp_path / "out"
    extra = ["--init-reset-ema"] if reset else []
    _run_main(
        monkeypatch,
        _cli(
            dataset,
            out,
            "--init-from-checkpoint",
            str(init),
            "--limit-train-batches",
            "1",
            *extra,
        ),
    )

    loaded = {k: p.detach() for k, p in base.model_g.dec.named_parameters()}
    assert set(seen["shadow"]) == set(loaded)
    for name, weight in seen["weights"].items():
        assert torch.equal(weight, loaded[name]), name
    if reset:
        assert seen["num_updates"] == 0
        assert seen["disc"] is None
        for name, shadow in seen["shadow"].items():
            assert torch.equal(shadow, loaded[name]), name
    else:
        assert seen["num_updates"] == ema["num_updates"]
        assert seen["disc"] is not None
        for name, shadow in seen["shadow"].items():
            assert torch.equal(shadow, ema["shadow_params"][name]), name

    saved = torch.load(
        out / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=False
    )
    batches = saved["global_step"] // 2  # one G + one D step per batch
    start = 0 if reset else ema["num_updates"]
    assert saved["ema_generator_state"]["num_updates"] == start + batches


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--init-reset-ema"], "--init-reset-ema needs --init-from-checkpoint"),
        (
            ["--init-reset-ema", "--resume_from_checkpoint", "{init}"],
            "--init-reset-ema needs --init-from-checkpoint",
        ),
        (
            ["--init-from-checkpoint", "{init}", "--init-reset-ema", "--no-ema"],
            "--init-reset-ema cannot be combined with --no-ema",
        ),
    ],
    ids=["alone", "with-resume", "with-no-ema"],
)
def test_main_refuses_init_reset_ema_combinations(
    monkeypatch, tmp_path, capsys, extra, message
):
    dataset = _write_dataset(tmp_path / "data")
    init = _save_ckpt(_make_model(), tmp_path / "base.ckpt")
    argv = _cli(
        dataset, tmp_path / "out", *[a.replace("{init}", str(init)) for a in extra]
    )
    with pytest.raises(SystemExit) as exc:
        _run_main(monkeypatch, argv)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Resume of a scoped run keeps its scope (the optimizer layout depends on it)
# ---------------------------------------------------------------------------


def test_resume_keeps_the_checkpoint_scope(tmp_path):
    saved = tmp_path / "run.ckpt"
    torch.save(
        {
            "hyper_parameters": {
                "train_only": ["model_g.enc_p.proj"],
                "train_embedding_rows": {"model_g.emb_lang.weight": [2]},
            }
        },
        saved,
    )
    args = train_main.create_parser().parse_args(
        [
            "--dataset-dir",
            "/x",
            "--batch-size",
            "2",
            "--resume_from_checkpoint",
            str(saved),
        ]
    )
    train_main.apply_transfer_defaults(args, 1, 3)
    assert args.train_only == ["model_g.enc_p.proj"]
    assert args.train_embedding_rows == {"model_g.emb_lang.weight": [2]}


# ---------------------------------------------------------------------------
# ONNX: the scope is training-only
# ---------------------------------------------------------------------------


def _initializer_digests(onnx_path: Path) -> list[str]:
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(onnx_path)).graph
    return sorted(
        hashlib.sha256(numpy_helper.to_array(t).tobytes()).hexdigest()
        for t in graph.initializer
    )


def test_export_is_unchanged_by_the_scope(monkeypatch, tmp_path):
    pytest.importorskip("onnx")
    from piper_train import export_onnx

    digests = []
    for name, overrides in (
        ("plain", {}),
        (
            "scoped",
            {
                "train_only": ["model_g.enc_p.proj"],
                "train_embedding_rows": {"model_g.emb_lang.weight": [2]},
            },
        ),
    ):
        ckpt = _save_ckpt(_make_model(**overrides), tmp_path / f"{name}.ckpt")
        out = tmp_path / f"{name}.onnx"
        monkeypatch.setattr(
            sys,
            "argv",
            ["export_onnx", str(ckpt), str(out), "--no-fp16", "--no-stochastic"],
        )
        export_onnx.main()
        digests.append(_initializer_digests(out))
    assert digests[0] == digests[1]


# ---------------------------------------------------------------------------
# --resume_from_checkpoint: when the weights-only fallback may run
# ---------------------------------------------------------------------------
#
# The fallback used to wrap the whole trainer.fit(ckpt_path=...) in a
# try/except RuntimeError, so an OOM or NCCL error in the middle of a resumed
# run restarted it silently from the checkpoint's weights at epoch 0.


class _TinyVits(torch.nn.Module):
    add_model_specific_args = staticmethod(VitsModel.add_model_specific_args)

    def __init__(self, **_kwargs):
        super().__init__()
        self.model_g = torch.nn.Linear(4, 4)
        self.model_d = torch.nn.Linear(4, 1)

    def restore_pqmf_record(self, checkpoint):
        pass

    def apply_pqmf_bank_option(self, *, source_global_step=None):
        return False


class _FakeTrainer:
    def __init__(self, calls: list, error: BaseException | None):
        self.calls = calls
        self.error = error
        self.callbacks = []

    def fit(self, model, ckpt_path=None):
        self.calls.append(ckpt_path)
        if ckpt_path is not None and self.error is not None:
            raise self.error


def _resume(monkeypatch, tmp_path, *, complete: bool, error=None):
    dataset = tmp_path / "data"
    dataset.mkdir()
    (dataset / "config.json").write_text(
        json.dumps(
            {"num_symbols": 10, "num_speakers": 1, "audio": {"sample_rate": 22050}}
        ),
        encoding="utf-8",
    )
    (dataset / "dataset.jsonl").write_text("", encoding="utf-8")
    source = _TinyVits()
    ckpt = {"state_dict": source.state_dict(), "hyper_parameters": {}, "epoch": 7}
    if complete:
        ckpt["optimizer_states"] = [{"state": {}, "param_groups": []}]
        ckpt["lr_schedulers"] = [{}]
    path = tmp_path / "run.ckpt"
    torch.save(ckpt, path)
    calls: list = []
    monkeypatch.setattr(train_main, "VitsModel", _TinyVits)
    monkeypatch.setattr(train_main, "WANDB_AVAILABLE", False)
    monkeypatch.setattr(
        train_main, "_build_trainer", lambda *a, **k: _FakeTrainer(calls, error)
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "piper_train",
            "--dataset-dir",
            str(dataset),
            "--default_root_dir",
            str(tmp_path / "out"),
            "--accelerator",
            "cpu",
            "--no-wavlm",
            "--batch-size",
            "2",
            "--resume_from_checkpoint",
            str(path),
        ],
    )
    train_main.main()
    return calls, path


def test_resume_without_optimizer_state_goes_straight_to_weights_only(
    monkeypatch, tmp_path, caplog
):
    with caplog.at_level(logging.WARNING):
        calls, _ = _resume(monkeypatch, tmp_path, complete=False)
    # Lightning's restore is not tried; one fit without ckpt_path.
    assert calls == [None]
    assert "optimizer_states" in caplog.text
    assert "lr_schedulers" in caplog.text
    assert "--init-from-checkpoint" in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"),
        RuntimeError("NCCL error in: ProcessGroupNCCL.cpp, unhandled system error"),
        KeyError("some_key"),
    ],
)
def test_resume_does_not_restart_on_an_error_during_training(
    monkeypatch, tmp_path, error
):
    with pytest.raises(type(error)):
        _resume(monkeypatch, tmp_path, complete=True, error=error)


def test_resume_state_dict_mismatch_falls_back_with_the_reason(
    monkeypatch, tmp_path, caplog
):
    error = RuntimeError(
        'Error(s) in loading state_dict for VitsModel:\n\tMissing key(s) in state_dict: "x".'
    )
    with caplog.at_level(logging.WARNING):
        calls, path = _resume(monkeypatch, tmp_path, complete=True, error=error)
    assert calls == [str(path), None]
    assert "Error(s) in loading state_dict" in caplog.text
    assert "epoch 0" in caplog.text
