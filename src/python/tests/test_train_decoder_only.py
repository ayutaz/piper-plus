"""Tests for ``piper_train.tools.train_decoder_only`` (issue #1444).

The published MB-iSTFT checkpoints carry the legacy PQMF bank. To compare a
decoder trained against the canonical bank with the published one, only the
decoder (and its discriminator) is retrained on top of the frozen rest of the
checkpoint: ``enc_q`` turns real audio into the decoder input ``z``, the
frozen ``spk_proj`` / ``emb_lang`` give the condition ``g``.

Checked here, on CPU with a tiny model: nothing outside the decoder changes,
the decoder trains against the canonical bank, a few steps run end to end
through the CLI, a resume continues bit for bit, and the exported checkpoint
loads and exports like any other with the bank switch recorded.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest


torch = pytest.importorskip("torch", reason="torch required")

_SOURCE_STEP = 216326
_SAMPLE_RATE = 22050


def _tiny_model(num_speakers=2):
    from piper_train.vits.lightning import VitsModel

    return VitsModel(
        num_symbols=20,
        num_speakers=num_speakers,
        num_languages=2,
        sample_rate=_SAMPLE_RATE,
        dataset=None,
        hidden_channels=16,
        inter_channels=16,
        filter_channels=32,
        n_layers=1,
        upsample_initial_channel=32,
        # What piper_train.__main__ always sets for the MB-iSTFT decoder.
        upsample_rates=(4, 4),
        upsample_kernel_sizes=(16, 16),
        resblock="2",
        resblock_kernel_sizes=(3,),
        resblock_dilation_sizes=((1, 2),),
        segment_size=2048,
        use_wavlm_discriminator=False,
        use_sdp=False,
    )


def _legacy_bank() -> dict:
    from piper_train.vits.mb_istft import legacy_pqmf_coefficients

    names = ("analysis_filter", "synthesis_filter", "updown_filter")
    return dict(zip(names, legacy_pqmf_coefficients(), strict=True))


@pytest.fixture
def base_checkpoint(tmp_path):
    """A tiny legacy-bank Lightning checkpoint with decoder / spk_proj EMA."""
    import pytorch_lightning as pl

    torch.manual_seed(0)
    model = _tiny_model()
    model.pqmf.load_state_dict(_legacy_bank())
    shadow = {
        name: param.detach().clone() + 0.01
        for name, param in model.model_g.dec.named_parameters()
    }
    path = tmp_path / "base.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
            "global_step": _SOURCE_STEP,
            "epoch": 32,
            "ema_generator_state": {
                "decay": 0.9995,
                "num_updates": 10,
                "shadow_params": shadow,
            },
        },
        path,
    )
    return path


@pytest.fixture
def dataset_dir(tmp_path):
    """``dataset.jsonl`` + cached audio / spectrogram / speaker embedding."""
    from piper_train.vits.mel_processing import spectrogram_torch

    root = tmp_path / "dataset"
    (root / "cache").mkdir(parents=True)
    rng = np.random.default_rng(0)
    lines = []
    for i in range(6):
        seconds = 0.4 + 0.05 * i
        t = np.arange(int(_SAMPLE_RATE * seconds)) / _SAMPLE_RATE
        wave = 0.3 * np.sin(2 * math.pi * (180 + 40 * i) * t)
        wave = wave + 0.01 * rng.standard_normal(t.shape)
        audio = torch.tensor(wave, dtype=torch.float32)[None]
        spec = spectrogram_torch(
            audio,
            n_fft=1024,
            sampling_rate=_SAMPLE_RATE,
            hop_size=256,
            win_size=1024,
            center=False,
        )[0]
        torch.save(audio, root / "cache" / f"{i}.audio.pt")
        torch.save(spec.half(), root / "cache" / f"{i}.spec.pt")
        emb = rng.standard_normal(192).astype(np.float32)
        np.save(root / "cache" / f"{i}.spk.npy", emb / np.linalg.norm(emb))
        lines.append(
            json.dumps(
                {
                    "phoneme_ids": [1, 2, 3, 4],
                    "audio_norm_path": f"cache/{i}.audio.pt",
                    "audio_spec_path": f"cache/{i}.spec.pt",
                    "speaker_embedding_path": f"cache/{i}.spk.npy",
                    "speaker_id": i % 2,
                    "language_id": i % 2,
                }
            )
        )
    (root / "dataset.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root


def _without_speaker_ids(dataset_dir):
    """The dataset as ``preprocess --single-speaker`` writes it: no speaker ID.

    ``extract_speaker_embedding --per-utterance`` still adds the CAM++
    embeddings the multi-speaker base is conditioned on.
    """
    path = dataset_dir / "dataset.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["speaker_id"] = None
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return dataset_dir


def _batches(model, dataset_dir, n, batch_size=2):
    from piper_train.tools import train_decoder_only as tdo

    loader = tdo.make_loader(
        model, dataset_dir, batch_size=batch_size, seed=0, step=0, num_workers=0
    )
    out = []
    while len(out) < n:
        for batch in loader:
            out.append(batch)
            if len(out) == n:
                break
    return out


def _trainer(base_checkpoint, bank="canonical", seed=0):
    from piper_train.tools import train_decoder_only as tdo

    model, ckpt = tdo.load_base(base_checkpoint, pqmf_bank=bank)
    config = tdo.TrainConfig(pqmf_bank=bank, seed=seed)
    return tdo.DecoderOnlyTrainer(
        model, config, device="cpu", base_sha256=tdo.file_sha256(base_checkpoint)
    ), ckpt


def _frozen_state(model) -> dict:
    return {
        k: v.detach().clone()
        for k, v in model.model_g.state_dict().items()
        if not k.startswith("dec.")
    }


# ---------------------------------------------------------------------------
# What trains and what does not
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_only_the_decoder_and_discriminator_change(base_checkpoint, dataset_dir):
    trainer, _ = _trainer(base_checkpoint)
    model = trainer.model
    frozen = _frozen_state(model)
    dec_before = {k: v.clone() for k, v in model.model_g.dec.state_dict().items()}
    d_before = {k: v.clone() for k, v in model.model_d.state_dict().items()}

    optimized = {id(p) for group in trainer.opt_g.param_groups for p in group["params"]}
    assert optimized == {id(p) for p in model.model_g.dec.parameters()}

    for batch in _batches(model, dataset_dir, 2):
        logs = trainer.step(batch)
        assert all(math.isfinite(v) for v in logs.values()), logs
    assert trainer.global_step == 2

    after = model.model_g.state_dict()
    for key, value in frozen.items():
        assert torch.equal(after[key], value), f"frozen {key} changed"
    for name, param in model.model_g.named_parameters():
        if not name.startswith("dec."):
            assert not param.requires_grad, name
            assert param.grad is None, f"{name} received a gradient"
    changed = [
        k
        for k, v in model.model_g.dec.state_dict().items()
        if not torch.equal(v, dec_before[k])
    ]
    assert changed, "the decoder did not train"
    assert all(not k.startswith("pqmf.") for k in changed), "PQMF buffers changed"
    assert any(
        not torch.equal(v, d_before[k]) for k, v in model.model_d.state_dict().items()
    ), "the discriminator did not train"


@pytest.mark.unit
def test_starts_from_the_checkpoint_ema_decoder(base_checkpoint):
    """The decoder a checkpoint exports (EMA) is the one that is retrained."""
    from piper_train.checkpoint_io import load_checkpoint

    trainer, _ = _trainer(base_checkpoint)
    shadow = load_checkpoint(base_checkpoint, mmap=False)["ema_generator_state"][
        "shadow_params"
    ]
    params = dict(trainer.model.model_g.dec.named_parameters())
    for name, value in shadow.items():
        assert torch.equal(params[name], value), name


@pytest.mark.unit
@pytest.mark.parametrize(
    ("bank", "expected", "switched_from"),
    [("canonical", "canonical", "legacy"), ("checkpoint", "legacy", None)],
)
def test_trains_against_the_requested_bank(
    base_checkpoint, dataset_dir, bank, expected, switched_from
):
    """Decoder synthesis and the sub-band loss target both use that bank."""
    from piper_train.vits.mb_istft import identify_pqmf_bank

    trainer, _ = _trainer(base_checkpoint, bank=bank)
    pqmf = trainer.model.pqmf
    assert trainer.model.model_g.dec.pqmf is pqmf
    seen = []
    for method in ("analysis", "synthesis"):
        original = getattr(pqmf, method)

        def spy(x, _method=method, _original=original):
            seen.append((_method, identify_pqmf_bank(pqmf)))
            return _original(x)

        setattr(pqmf, method, spy)

    trainer.step(_batches(trainer.model, dataset_dir, 1)[0])
    assert {m for m, _ in seen} == {"analysis", "synthesis"}
    assert {b for _, b in seen} == {expected}
    record = trainer.model.pqmf_bank_record()
    assert record["bank"] == expected
    assert record["switched_from"] == switched_from


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


def _resume_diff(a, b) -> str:
    """How far two tensors are apart, for a failed bit-for-bit resume check.

    A resume bug (optimizer or RNG state not restored) moves weights by about
    the learning rate; a few ulps points at the platform's kernels instead
    (macOS 3.12 failed these checks once and passed on a re-run, run
    53050232149).
    """
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"shape/dtype {tuple(a.shape)} {a.dtype} vs {tuple(b.shape)} {b.dtype}"
    if not a.is_floating_point():
        return f"{int((a != b).sum())} of {a.numel()} elements differ"
    d = (a.double() - b.double()).abs()
    return (
        f"max abs diff {float(d.max()):.3e} (max abs value "
        f"{float(a.double().abs().max()):.3e}), "
        f"{int((d > 0).sum())} of {a.numel()} elements differ"
    )


@pytest.mark.unit
def test_resume_continues_bit_for_bit(base_checkpoint, dataset_dir, tmp_path):
    batches = _batches(_tiny_model(), dataset_dir, 3)

    straight, _ = _trainer(base_checkpoint)
    for batch in batches:
        straight.step(batch)

    first, _ = _trainer(base_checkpoint)
    for batch in batches[:2]:
        first.step(batch)
    first.save(tmp_path / "last.pt")

    resumed, _ = _trainer(base_checkpoint)
    resumed.load(tmp_path / "last.pt")
    assert resumed.global_step == 2
    resumed.step(batches[2])

    assert resumed.global_step == straight.global_step == 3
    for name in ("dec", "model_d"):
        a = getattr(straight.model.model_g, name, None) or straight.model.model_d
        b = getattr(resumed.model.model_g, name, None) or resumed.model.model_d
        for (ka, va), (kb, vb) in zip(
            a.state_dict().items(), b.state_dict().items(), strict=True
        ):
            assert ka == kb
            assert torch.equal(va, vb), (
                f"{name}.{ka} differs after resume: {_resume_diff(va, vb)}"
            )
    for key, value in straight.ema.shadow_params.items():
        other = resumed.ema.shadow_params[key]
        assert torch.equal(value, other), f"{key}: {_resume_diff(value, other)}"


@pytest.mark.unit
def test_resume_refuses_another_bank_or_base(base_checkpoint, tmp_path):
    from piper_train.tools import train_decoder_only as tdo

    trainer, _ = _trainer(base_checkpoint)
    trainer.save(tmp_path / "last.pt")

    other_bank, _ = _trainer(base_checkpoint, bank="checkpoint")
    with pytest.raises(ValueError, match="pqmf_bank"):
        other_bank.load(tmp_path / "last.pt")

    model, _ = tdo.load_base(base_checkpoint, pqmf_bank="canonical")
    other_base = tdo.DecoderOnlyTrainer(
        model, tdo.TrainConfig(), device="cpu", base_sha256="0" * 64
    )
    with pytest.raises(ValueError, match="base checkpoint"):
        other_base.load(tmp_path / "last.pt")


@pytest.mark.unit
def test_cli_requires_an_explicit_bank(base_checkpoint, dataset_dir, tmp_path):
    from piper_train.tools import train_decoder_only as tdo

    argv = [
        "train",
        "--base-checkpoint",
        str(base_checkpoint),
        "--dataset-dir",
        str(dataset_dir),
        "--out",
        str(tmp_path / "run"),
        "--steps",
        "1",
    ]
    with pytest.raises(SystemExit):
        tdo.main(argv)
    with pytest.raises(SystemExit):
        tdo.main([*argv, "--pqmf-bank", "legacy"])


def _train_argv(base_checkpoint, dataset_dir, out, steps=1):
    return [
        "train",
        "--base-checkpoint",
        str(base_checkpoint),
        "--dataset-dir",
        str(dataset_dir),
        "--out",
        str(out),
        "--pqmf-bank",
        "canonical",
        "--batch-size",
        "2",
        "--device",
        "cpu",
        "--num-workers",
        "0",
        "--steps",
        str(steps),
    ]


@pytest.mark.unit
def test_cli_trains_a_multispeaker_base_on_a_single_speaker_dataset(
    base_checkpoint, dataset_dir, tmp_path
):
    """The decoder never reads speaker IDs: the condition comes from the
    speaker embeddings through ``spk_proj`` (as the multi-speaker base was
    trained and is synthesized), so a single-speaker dataset trains it."""
    from piper_train.tools import train_decoder_only as tdo

    _without_speaker_ids(dataset_dir)
    run_dir = tmp_path / "run"
    assert tdo.main(_train_argv(base_checkpoint, dataset_dir, run_dir)) == 0
    run = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
    assert run["global_step"] == 1


@pytest.mark.unit
def test_speaker_ids_do_not_change_the_condition(base_checkpoint, dataset_dir):
    """The same batch with and without speaker IDs gives the same ``g``."""
    trainer, _ckpt = _trainer(base_checkpoint)
    with_ids = _batches(trainer.model, dataset_dir, 1)[0]
    without_ids = _batches(trainer.model, _without_speaker_ids(dataset_dir), 1)[0]
    assert without_ids.speaker_ids is None
    torch.manual_seed(1)
    _z, g_with, _y, _mel = trainer._inputs(with_ids)
    torch.manual_seed(1)
    _z, g_without, _y, _mel = trainer._inputs(without_ids)
    assert torch.equal(g_with, g_without)


@pytest.mark.unit
def test_cli_trains_a_single_speaker_base_without_embeddings(dataset_dir, tmp_path):
    """A single-speaker (fine-tuned) base has no spk_proj: emb_lang alone is
    the condition, so neither speaker IDs nor embeddings are needed."""
    import pytorch_lightning as pl

    from piper_train.tools import train_decoder_only as tdo

    torch.manual_seed(0)
    model = _tiny_model(num_speakers=1)
    base = tmp_path / "single.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
            "global_step": 1,
        },
        base,
    )
    path = dataset_dir / "dataset.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("speaker_embedding_path")
        row.pop("speaker_id")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    run_dir = tmp_path / "run"
    assert tdo.main(_train_argv(base, dataset_dir, run_dir)) == 0
    run = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
    assert run["global_step"] == 1


@pytest.mark.unit
def test_cli_names_the_missing_speaker_embeddings(
    base_checkpoint, dataset_dir, tmp_path
):
    """A multi-speaker base without embeddings in the dataset stops with the
    command that adds them, not with a speaker-ID assertion."""
    from piper_train.tools import train_decoder_only as tdo

    path = dataset_dir / "dataset.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row.pop("speaker_embedding_path")
        row.pop("speaker_id")
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="extract_speaker_embedding"):
        tdo.main(_train_argv(base_checkpoint, dataset_dir, tmp_path / "run"))


# ---------------------------------------------------------------------------
# CLI end to end: train, resume, export-checkpoint, export_onnx, detect
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_cli_smoke_resume_and_export(
    base_checkpoint, dataset_dir, tmp_path, monkeypatch
):
    from piper_train import export_onnx
    from piper_train.checkpoint_io import load_checkpoint
    from piper_train.tools import detect_pqmf_variant as det, train_decoder_only as tdo
    from piper_train.vits.lightning import VitsModel

    run_dir = tmp_path / "run"
    common = [
        "train",
        "--base-checkpoint",
        str(base_checkpoint),
        "--dataset-dir",
        str(dataset_dir),
        "--out",
        str(run_dir),
        "--pqmf-bank",
        "canonical",
        "--batch-size",
        "2",
        "--device",
        "cpu",
        "--num-workers",
        "0",
        "--log-every",
        "1",
        "--save-every",
        "1",
        "--keep-every",
        "2",
    ]
    assert tdo.main([*common, "--steps", "2"]) == 0
    run = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
    assert run["global_step"] == 2
    assert (run_dir / "step0000002.pt").exists()

    assert tdo.main([*common, "--steps", "3"]) == 0  # resumes from last.pt
    run = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
    assert run["global_step"] == 3
    log = [
        json.loads(line)
        for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["step"] for row in log] == [1, 2, 3]
    for row in log:
        assert all(math.isfinite(v) for v in row.values()), row
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert meta["config"]["pqmf_bank"] == "canonical"
    assert meta["base_checkpoint_sha256"] == tdo.file_sha256(base_checkpoint)

    # The run file itself reads as canonical, with the switch recorded.
    report = det.detect(run_dir / "last.pt")
    assert report["variant"] == "canonical", report
    assert report["recorded"]["switched_from"] == "legacy"

    out_ckpt = tmp_path / "decoder-canonical.ckpt"
    assert (
        tdo.main(
            [
                "export-checkpoint",
                "--base-checkpoint",
                str(base_checkpoint),
                "--run",
                str(run_dir / "last.pt"),
                "--out",
                str(out_ckpt),
            ]
        )
        == 0
    )
    report = det.detect(out_ckpt)
    assert report["variant"] == "canonical", report
    assert report["recorded"] == {
        "schema": 1,
        "bank": "canonical",
        "switched_from": "legacy",
        "source_global_step": _SOURCE_STEP,
    }

    exported = load_checkpoint(out_ckpt, mmap=False)
    base = load_checkpoint(base_checkpoint, mmap=False)
    assert exported["decoder_only"]["steps"] == 3
    assert exported["global_step"] == _SOURCE_STEP
    sd = exported["state_dict"]
    for key, value in base["state_dict"].items():
        if key.startswith("model_g.") and not key.startswith("model_g.dec."):
            assert torch.equal(sd[key], value), f"{key} differs from the base"
    for key, value in run["dec"].items():
        assert torch.equal(sd[f"model_g.dec.{key}"], value), key
    assert exported["ema_generator_state"]["shadow_params"].keys() == (
        run["ema"]["shadow_params"].keys()
    )

    loaded = VitsModel.load_from_checkpoint(str(out_ckpt), dataset=None, strict=False)
    assert loaded.pqmf_bank_record()["switched_from"] == "legacy"

    onnx_path = tmp_path / "decoder-canonical.onnx"
    monkeypatch.setattr(sys, "argv", ["export_onnx", str(out_ckpt), str(onnx_path)])
    export_onnx.main()
    report = det.detect(onnx_path)
    assert report["variant"] == "canonical", report
    assert report["recorded"]["switched_from"] == "legacy"


# ---------------------------------------------------------------------------
# Band-split MRD (opt-in, issue #1443)
# ---------------------------------------------------------------------------

# What the tool wrote before the option existed; with it off, nothing changes.
_RUN_KEYS_OFF = {
    "schema",
    "config",
    "base_checkpoint_sha256",
    "global_step",
    "pqmf_bank",
    "dec",
    "ema",
    "model_d",
    "opt_g",
    "opt_d",
    "rng",
}
_CONFIG_KEYS_OFF = {
    "pqmf_bank",
    "lr",
    "betas",
    "eps",
    "grad_clip",
    "ema_decay",
    "bf16",
    "seed",
}
_LOG_KEYS_OFF = {
    "loss_gen_all",
    "loss_mel",
    "loss_gen",
    "loss_fm",
    "loss_sub_stft",
    "loss_disc",
    "grad_norm_dec",
}
_BMRD_LOG_KEYS = {"loss_gen_bmrd", "loss_fm_bmrd", "loss_disc_bmrd"}


@pytest.fixture
def base_checkpoint_with_bmrd(tmp_path):
    """A tiny checkpoint trained with ``--band-split-mrd`` (``model_d_bmrd.*``)."""
    import pytorch_lightning as pl

    from piper_train.vits.lightning import VitsModel

    torch.manual_seed(0)
    plain = _tiny_model()
    hparams = {**dict(plain.hparams), "use_band_split_mrd": True}
    torch.manual_seed(0)
    model = VitsModel(**hparams)
    model.pqmf.load_state_dict(_legacy_bank())
    with torch.no_grad():
        for p in model.model_d_bmrd.parameters():
            p.add_(0.5)  # unlike any fresh initialization
    path = tmp_path / "base-bmrd.ckpt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "hyper_parameters": dict(model.hparams),
            "pytorch-lightning_version": pl.__version__,
            "global_step": _SOURCE_STEP,
        },
        path,
    )
    return path


def _bmrd_trainer(base_checkpoint, *, on=True, c=1.0, seed=0):
    from piper_train.tools import train_decoder_only as tdo

    model, ckpt = tdo.load_base(base_checkpoint, pqmf_bank="canonical")
    config = tdo.TrainConfig(
        pqmf_bank="canonical", seed=seed, band_split_mrd=on, c_band_split_mrd=c
    )
    return tdo.DecoderOnlyTrainer(
        model,
        config,
        device="cpu",
        base_sha256=tdo.file_sha256(base_checkpoint),
        base_bmrd_state=tdo.band_split_mrd_state(ckpt),
    )


@pytest.mark.unit
def test_bmrd_off_by_default_writes_what_the_tool_wrote(base_checkpoint, dataset_dir):
    """Off: same run-file keys, config keys, log keys and D optimizer."""
    from piper_train.tools import train_decoder_only as tdo

    assert tdo.TrainConfig().band_split_mrd is False
    trainer, _ = _trainer(base_checkpoint)
    assert trainer.bmrd is None
    logs = trainer.step(_batches(trainer.model, dataset_dir, 1)[0])
    assert set(logs) == _LOG_KEYS_OFF
    state = trainer.state()
    assert set(state) == _RUN_KEYS_OFF
    assert set(state["config"]) == _CONFIG_KEYS_OFF
    d_ids = [id(p) for g in trainer.opt_d.param_groups for p in g["params"]]
    assert d_ids == [id(p) for p in trainer.model.model_d.parameters()]


@pytest.mark.unit
def test_bmrd_off_never_builds_the_discriminator(
    base_checkpoint, dataset_dir, monkeypatch
):
    from piper_train.vits import band_split_discriminator as bsd

    def _boom(*_a, **_k):
        raise AssertionError("built the band-split MRD while it is off")

    monkeypatch.setattr(bsd, "BandSplitSpectrogramDiscriminator", _boom)
    trainer, _ = _trainer(base_checkpoint)
    trainer.step(_batches(trainer.model, dataset_dir, 1)[0])


@pytest.mark.unit
def test_bmrd_on_adds_its_loss_and_only_discriminator_parameters(
    base_checkpoint, dataset_dir
):
    off, _ = _trainer(base_checkpoint)
    on = _bmrd_trainer(base_checkpoint, c=0.5)
    assert on.bmrd is not None
    assert on.bmrd_init == "fresh"

    g_ids = {id(p) for g in on.opt_g.param_groups for p in g["params"]}
    assert g_ids == {id(p) for p in on.model.model_g.dec.parameters()}
    d_ids = [id(p) for g in on.opt_d.param_groups for p in g["params"]]
    mpd = [id(p) for p in on.model.model_d.parameters()]
    bmrd = [id(p) for p in on.bmrd.parameters()]
    assert d_ids == mpd + bmrd  # MPD first: its optimizer indices do not move
    assert len(d_ids) - len(mpd) == len(bmrd) > 0
    assert len(on.dec_params) == len(off.dec_params)

    batch = _batches(on.model, dataset_dir, 1)[0]
    bmrd_before = {k: v.clone() for k, v in on.bmrd.state_dict().items()}
    torch.manual_seed(3)
    off_logs = off.step(batch)
    torch.manual_seed(3)
    on_logs = on.step(batch)
    assert set(on_logs) == _LOG_KEYS_OFF | _BMRD_LOG_KEYS
    assert all(math.isfinite(v) for v in on_logs.values()), on_logs
    # The same inputs reach both decoders (building the MRD does not move the
    # global random stream), so what step 1 computes before the discriminator
    # update is equal. (The MPD's adversarial terms are not: MPD and MRD are
    # clipped together, as in full training, so the MPD steps differently.)
    for key in ("loss_mel", "loss_sub_stft", "loss_disc"):
        assert on_logs[key] == off_logs[key], key
    # The total gains c * (adversarial + feature matching) of the MRD.
    base_terms = sum(
        on_logs[k] for k in ("loss_gen", "loss_fm", "loss_mel", "loss_sub_stft")
    )
    extra = 0.5 * (on_logs["loss_gen_bmrd"] + on_logs["loss_fm_bmrd"])
    assert on_logs["loss_gen_all"] == pytest.approx(base_terms + extra, rel=1e-5)
    assert off_logs["loss_gen_all"] == pytest.approx(
        sum(off_logs[k] for k in ("loss_gen", "loss_fm", "loss_mel", "loss_sub_stft")),
        rel=1e-5,
    )
    assert any(
        not torch.equal(v, bmrd_before[k]) for k, v in on.bmrd.state_dict().items()
    ), "the band-split MRD did not train"


@pytest.mark.unit
def test_bmrd_on_gives_the_decoder_another_gradient(base_checkpoint, dataset_dir):
    """With c = 0 the decoder gradient is the one without the MRD.

    The gradients are compared, not the weights after the step, and to a
    relative tolerance, not bit for bit: the extra (zero-weighted) MRD graph
    changes the allocations, and on Windows oneDNN then rounds the decoder's
    backward a little differently (identical graphs stay bit-identical, see
    the resume tests). Adam's first step is about lr * sign(grad), so that
    rounding could flip the sign of a near-zero gradient and move the weight
    by 2 * lr.
    """
    batch = _batches(_tiny_model(), dataset_dir, 1)[0]
    grads = {}
    for name, kwargs in {
        "off": {"on": False},
        "c0": {"on": True, "c": 0.0},
        "c1": {"on": True, "c": 1.0},
    }.items():
        trainer = _bmrd_trainer(base_checkpoint, **kwargs)
        torch.manual_seed(3)
        trainer.step(batch)
        # zero_grad(set_to_none=True) runs before the backward, so after the
        # step the decoder's .grad holds this step's (clipped) gradient.
        grads[name] = {
            k: p.grad.detach().clone()
            for k, p in trainer.model.model_g.dec.named_parameters()
            if p.grad is not None
        }
    assert grads["off"]
    assert grads["off"].keys() == grads["c0"].keys() == grads["c1"].keys()

    def rel_diff(a, b):
        return ((a - b).norm() / b.norm().clamp_min(1e-12)).item()

    for key, value in grads["off"].items():
        assert rel_diff(grads["c0"][key], value) < 1e-4, key
    assert max(rel_diff(grads["c1"][k], v) for k, v in grads["off"].items()) > 1e-2


@pytest.mark.unit
def test_bmrd_fresh_initialization_follows_the_seed(base_checkpoint):
    a = _bmrd_trainer(base_checkpoint, seed=0).bmrd.state_dict()
    b = _bmrd_trainer(base_checkpoint, seed=0).bmrd.state_dict()
    c = _bmrd_trainer(base_checkpoint, seed=1).bmrd.state_dict()
    assert all(torch.equal(v, b[k]) for k, v in a.items())
    assert any(not torch.equal(v, c[k]) for k, v in a.items())


@pytest.mark.unit
def test_bmrd_continues_from_the_base_checkpoint(base_checkpoint_with_bmrd, caplog):
    from piper_train.checkpoint_io import load_checkpoint

    with caplog.at_level("INFO", logger="piper_train.tools.train_decoder_only"):
        trainer = _bmrd_trainer(base_checkpoint_with_bmrd)
    assert trainer.bmrd_init == "checkpoint"
    saved = load_checkpoint(base_checkpoint_with_bmrd, mmap=False)["state_dict"]
    state = trainer.bmrd.state_dict()
    assert state
    for key, value in state.items():
        assert torch.equal(value, saved[f"model_d_bmrd.{key}"]), key
    assert "band-split MRD" in caplog.text
    assert "base checkpoint" in caplog.text


@pytest.mark.unit
def test_bmrd_fresh_is_logged(base_checkpoint, caplog):
    with caplog.at_level("INFO", logger="piper_train.tools.train_decoder_only"):
        trainer = _bmrd_trainer(base_checkpoint)
    assert trainer.bmrd_init == "fresh"
    assert "band-split MRD" in caplog.text
    assert "fresh" in caplog.text


@pytest.mark.unit
def test_bmrd_state_of_a_checkpoint_without_it_is_none(base_checkpoint):
    from piper_train.checkpoint_io import load_checkpoint
    from piper_train.tools import train_decoder_only as tdo

    assert (
        tdo.band_split_mrd_state(load_checkpoint(base_checkpoint, mmap=False)) is None
    )


@pytest.mark.unit
def test_bmrd_run_file_and_resume_bit_for_bit(base_checkpoint, dataset_dir, tmp_path):
    batches = _batches(_tiny_model(), dataset_dir, 3)

    straight = _bmrd_trainer(base_checkpoint)
    for batch in batches:
        straight.step(batch)

    first = _bmrd_trainer(base_checkpoint)
    for batch in batches[:2]:
        first.step(batch)
    first.save(tmp_path / "last.pt")
    run = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=True)
    assert set(run) == _RUN_KEYS_OFF | {"bmrd", "bmrd_init"}
    assert run["bmrd_init"] == "fresh"
    assert run["config"]["band_split_mrd"] is True
    assert run["config"]["c_band_split_mrd"] == 1.0

    resumed = _bmrd_trainer(base_checkpoint)
    resumed.load(tmp_path / "last.pt")
    resumed.step(batches[2])
    for a, b in (
        (straight.model.model_g.dec, resumed.model.model_g.dec),
        (straight.model.model_d, resumed.model.model_d),
        (straight.bmrd, resumed.bmrd),
    ):
        for (ka, va), (kb, vb) in zip(
            a.state_dict().items(), b.state_dict().items(), strict=True
        ):
            assert ka == kb
            assert torch.equal(va, vb), f"{ka} differs after resume: {_resume_diff(va, vb)}"


@pytest.mark.unit
def test_bmrd_resume_refuses_a_changed_setting(base_checkpoint, tmp_path):
    on = _bmrd_trainer(base_checkpoint)
    on.save(tmp_path / "on.pt")
    with pytest.raises(ValueError, match="band_split_mrd"):
        _bmrd_trainer(base_checkpoint, on=False).load(tmp_path / "on.pt")
    with pytest.raises(ValueError, match="c_band_split_mrd"):
        _bmrd_trainer(base_checkpoint, c=0.5).load(tmp_path / "on.pt")

    off, _ = _trainer(base_checkpoint)
    off.save(tmp_path / "off.pt")
    with pytest.raises(ValueError, match="band_split_mrd"):
        _bmrd_trainer(base_checkpoint).load(tmp_path / "off.pt")


@pytest.mark.unit
@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_bmrd_config_rejects_a_bad_coefficient(bad):
    from piper_train.tools import train_decoder_only as tdo

    with pytest.raises(ValueError, match="c_band_split_mrd"):
        tdo.TrainConfig(band_split_mrd=True, c_band_split_mrd=bad)


@pytest.mark.unit
def test_bmrd_cli_flags(base_checkpoint, dataset_dir, tmp_path):
    from piper_train.tools import train_decoder_only as tdo

    argv = _train_argv(base_checkpoint, dataset_dir, tmp_path / "run")
    args = tdo.main_parser().parse_args(argv)
    assert args.band_split_mrd is False
    args = tdo.main_parser().parse_args(
        [*argv, "--band-split-mrd", "--c-band-split-mrd", "0.25"]
    )
    assert args.band_split_mrd is True
    assert args.c_band_split_mrd == 0.25
    for bad in ("-1", "nan", "inf"):
        with pytest.raises(SystemExit):
            tdo.main_parser().parse_args([*argv, "--c-band-split-mrd", bad])


@pytest.mark.unit
def test_bmrd_cli_warns_about_a_coefficient_without_the_flag(
    base_checkpoint, dataset_dir, tmp_path, caplog
):
    from piper_train.tools import train_decoder_only as tdo

    argv = _train_argv(base_checkpoint, dataset_dir, tmp_path / "run")
    with caplog.at_level("WARNING", logger="piper_train.tools.train_decoder_only"):
        assert tdo.main([*argv, "--c-band-split-mrd", "0.5"]) == 0
    assert "--c-band-split-mrd has no effect" in caplog.text
    run = torch.load(
        tmp_path / "run" / "last.pt", map_location="cpu", weights_only=True
    )
    assert set(run) == _RUN_KEYS_OFF
    meta = json.loads((tmp_path / "run" / "run.json").read_text(encoding="utf-8"))
    assert set(meta["config"]) == _CONFIG_KEYS_OFF
    assert "band_split_mrd" not in meta


def _graph_summary(path):
    import onnx

    graph = onnx.load(str(path)).graph
    return {
        "inputs": [(i.name, str(i.type)) for i in graph.input],
        "outputs": [(o.name, str(o.type)) for o in graph.output],
        "ops": [n.op_type for n in graph.node],
        "initializers": sorted((t.name, tuple(t.dims)) for t in graph.initializer),
    }


@pytest.mark.integration
def test_bmrd_cli_end_to_end_leaves_the_export_unchanged(
    base_checkpoint, dataset_dir, tmp_path, monkeypatch
):
    """On: the run trains the MRD, but export-checkpoint and ONNX are the
    same as the run without it (no MRD key, same graph)."""
    from piper_train import export_onnx
    from piper_train.checkpoint_io import load_checkpoint
    from piper_train.tools import train_decoder_only as tdo

    exported = {}
    for name, extra in {"off": [], "on": ["--band-split-mrd"]}.items():
        run_dir = tmp_path / name
        argv = [
            *_train_argv(base_checkpoint, dataset_dir, run_dir, steps=2),
            "--log-every",
            "1",
            *extra,
        ]
        assert tdo.main(argv) == 0
        log = [
            json.loads(line)
            for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
        if name == "on":
            assert set(log[-1]) >= _BMRD_LOG_KEYS
            assert meta["band_split_mrd"] == {"init": "fresh", "c": 1.0}
        else:
            assert not _BMRD_LOG_KEYS & set(log[-1])
        out_ckpt = tmp_path / f"{name}.ckpt"
        assert (
            tdo.main(
                [
                    "export-checkpoint",
                    "--base-checkpoint",
                    str(base_checkpoint),
                    "--run",
                    str(run_dir / "last.pt"),
                    "--out",
                    str(out_ckpt),
                ]
            )
            == 0
        )
        ckpt = load_checkpoint(out_ckpt, mmap=False)
        assert not any(k.startswith("model_d_bmrd.") for k in ckpt["state_dict"])
        onnx_path = tmp_path / f"{name}.onnx"
        monkeypatch.setattr(
            sys, "argv", ["export_onnx", str(out_ckpt), str(onnx_path), "--no-fp16"]
        )
        export_onnx.main()
        exported[name] = (ckpt, _graph_summary(onnx_path))

    (off_ckpt, off_graph), (on_ckpt, on_graph) = exported["off"], exported["on"]
    assert set(on_ckpt) == set(off_ckpt)
    assert set(on_ckpt["state_dict"]) == set(off_ckpt["state_dict"])
    assert on_graph == off_graph
    # The decoders did train differently.
    assert any(
        not torch.equal(v, on_ckpt["state_dict"][k])
        for k, v in off_ckpt["state_dict"].items()
        if k.startswith("model_g.dec.")
    )


@pytest.mark.integration
def test_bmrd_export_keeps_the_base_discriminator(
    base_checkpoint_with_bmrd, dataset_dir, tmp_path
):
    """A base trained with the MRD keeps its ``model_d_bmrd.*`` in the
    exported checkpoint as the base had them; the run's MRD is not written."""
    from piper_train.checkpoint_io import load_checkpoint
    from piper_train.tools import train_decoder_only as tdo

    run_dir = tmp_path / "run"
    argv = [
        *_train_argv(base_checkpoint_with_bmrd, dataset_dir, run_dir),
        "--band-split-mrd",
    ]
    assert tdo.main(argv) == 0
    run = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
    assert run["bmrd_init"] == "checkpoint"
    out_ckpt = tmp_path / "out.ckpt"
    assert (
        tdo.main(
            [
                "export-checkpoint",
                "--base-checkpoint",
                str(base_checkpoint_with_bmrd),
                "--run",
                str(run_dir / "last.pt"),
                "--out",
                str(out_ckpt),
            ]
        )
        == 0
    )
    base = load_checkpoint(base_checkpoint_with_bmrd, mmap=False)["state_dict"]
    out = load_checkpoint(out_ckpt, mmap=False)["state_dict"]
    keys = [k for k in base if k.startswith("model_d_bmrd.")]
    assert keys
    for key in keys:
        assert torch.equal(out[key], base[key]), key
    assert any(
        not torch.equal(run["bmrd"][k[len("model_d_bmrd.") :]], base[k]) for k in keys
    ), "the run's MRD did not train"
