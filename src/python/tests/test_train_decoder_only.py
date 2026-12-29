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
            assert torch.equal(va, vb), f"{name}.{ka} differs after resume"
    for key, value in straight.ema.shadow_params.items():
        assert torch.equal(value, resumed.ema.shadow_params[key]), key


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
