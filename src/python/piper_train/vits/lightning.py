import copy
import json
import logging
import math
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from torch import autocast
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, random_split

from ..campplus_frontend import CAMPPLUS_SAMPLE_RATE, KAISER_BEST
from .band_split_discriminator import BandSplitSpectrogramDiscriminator
from .commons import (
    migrate_prefilm_decoder_cond,
    migrate_prefilm_optimizer_states,
    normalize_checkpoint_state_dict,
    optimizer_states_need_migration,
    slice_segments,
)
from .dataset import Batch, PiperDataset, SpeakerBalancedBatchSampler, UtteranceCollate
from .losses import (
    dino_loss,
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
    mel_speaker_consistency_loss,
    speaker_consistency_loss,
)
from .mb_istft import (
    PQMF,
    PQMF_BANK_OPTIONS,
    PQMF_BANK_RECORD_KEY,
    PQMF_BANK_RECORD_SCHEMA,
    canonical_pqmf_state,
    identify_pqmf_bank,
    load_canonical_pqmf_,
)
from .mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from .models import (
    MultiPeriodDiscriminator,
    SynthesizerTrn,
    WavLMDiscriminator,
)
from .pitch_pause import (
    DEFAULT_PAUSE_MIN_MS,
    DEFAULT_PAUSE_SILENCE_DB,
    PauseLoss,
)
from .prosody_aux import (
    F0_TARGETS,
    ProsodyAuxHead,
    compute_f0_stats,
    enabled_aux_targets,
)
from .stft_loss import MultiResolutionSTFTLoss
from .train_scope import (
    apply_requires_grad,
    describe as describe_train_scope,
    is_active as train_scope_is_active,
    row_mask_hook,
    select_generator_params,
)


# Optional wandb import with graceful fallback
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

_LOGGER = logging.getLogger("vits.lightning")

# Memory cleanup frequency (iterations)
MEMORY_CLEANUP_FREQUENCY = 500


def _schedule_batch_index(module, batch_idx: int) -> int:
    """Batch counter that drives the G/D/WavLM update periods.

    Under manual optimization ``global_step`` advances once per optimizer
    step (G and D each count), so it cannot express "every N batches":
    ``global_step % d_update_interval`` let G update on every batch, and the
    D-side WavLM check (evaluated after the G step) never fired for
    ``wavlm_every_n_steps=2``. The fit loop's total batch index counts
    batches across epochs and is restored on strict resume. Without a real
    trainer (unit tests driving ``training_step`` directly) the in-epoch
    ``batch_idx`` is used.
    """
    trainer = getattr(module, "_trainer", None)
    if isinstance(trainer, pl.Trainer):
        return trainer.fit_loop.epoch_loop.total_batch_idx
    return batch_idx


def normalize_id_tensor(
    raw_value: int | torch.Tensor | None,
    device: torch.device | None = None,
) -> torch.Tensor | None:
    """Normalize a speaker_id or language_id to a 1-D LongTensor of shape [1].

    Handles four input patterns produced by the dataset layer:
    - ``int``         -> ``torch.LongTensor([value])``
    - 0-D ``Tensor``  -> ``value.unsqueeze(0)``  (scalar from ``random_split`` Subset)
    - 1-D ``Tensor``  -> pass-through            (already shape [1])
    - ``None``        -> ``None``

    Optionally moves the result to *device*.
    """
    if raw_value is None:
        return None
    if isinstance(raw_value, torch.Tensor):
        t = raw_value.unsqueeze(0) if raw_value.dim() == 0 else raw_value
    else:
        t = torch.LongTensor([raw_value])
    if device is not None:
        t = t.to(device)
    return t


def _select_ort_providers() -> list:
    """ONNX Runtime providers を学習時 SCL 推論用に選択する。

    SCL は毎 training step で per-utterance に CAM++ ONNX を呼ぶため、
    CPU 固定だとボトルネックになる (V100×4 環境で 14 sec/step を観測)。
    GPU が利用可能なら CUDA を優先し、速度を 5-10× 改善する。

    環境変数 ``PIPER_PLUS_FORCE_CPU_ORT=1`` で CPU 固定 (デバッグ・低 VRAM 環境用)。
    """
    import os

    if os.environ.get("PIPER_PLUS_FORCE_CPU_ORT", "0") == "1":
        return ["CPUExecutionProvider"]

    import onnxruntime as ort

    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class CamPPSpeakerEncoder:
    """ONNX wrapper for CAM++ speaker embedding extraction (Speaker Consistency Loss).

    NOT an nn.Module — excluded from state_dict/checkpoints automatically.
    Provider 選択は ``_select_ort_providers`` に委譲 (デフォルトで GPU 優先)。
    """

    def __init__(
        self,
        onnx_path: str,
        source_sr: int = 22050,
        target_sr: int = CAMPPLUS_SAMPLE_RATE,
    ):
        import onnxruntime as ort

        providers = _select_ort_providers()
        self.session = ort.InferenceSession(onnx_path, providers=providers)
        self.source_sr = source_sr
        self.target_sr = target_sr
        actual = self.session.get_providers()
        _LOGGER.info("CamPPSpeakerEncoder loaded: %s (providers=%s)", onnx_path, actual)

    @torch.no_grad()
    def __call__(self, audio: torch.Tensor) -> torch.Tensor:
        """Extract speaker embeddings from audio waveforms.

        Args:
            audio: [B, T] float32 waveform at source_sr

        Returns:
            [B, 192] L2-normalized speaker embeddings (on same device as input)
        """
        import torchaudio

        device = audio.device
        embeddings = []
        for i in range(audio.size(0)):
            wav = audio[i].unsqueeze(0).cpu().float()
            # Resample to 16kHz with the runtimes' kaiser_best filter, as the
            # training embeddings it is compared with (Issue #1522)
            if self.source_sr != self.target_sr:
                wav = torchaudio.functional.resample(
                    wav, self.source_sr, self.target_sr, **KAISER_BEST
                )
            # Compute 80-dim Fbank
            fbank = torchaudio.compliance.kaldi.fbank(
                wav,
                num_mel_bins=80,
                sample_frequency=self.target_sr,
                dither=0.0,
            )
            # Mean subtraction (CMVN)
            fbank = fbank - fbank.mean(dim=0, keepdim=True)
            # ONNX inference: [1, T, 80] -> [1, 192]
            fbank_np = fbank.unsqueeze(0).numpy()
            emb = self.session.run(None, {"input": fbank_np})[0]
            embeddings.append(emb[0])

        emb_tensor = torch.tensor(
            np.stack(embeddings), dtype=torch.float32, device=device
        )
        # L2 normalize
        emb_tensor = torch.nn.functional.normalize(emb_tensor, p=2, dim=-1)
        return emb_tensor


def synthesizer_kwargs(hparams) -> dict:
    """Arguments that build the generator (``SynthesizerTrn``) from hparams.

    ``VitsModel`` builds ``model_g`` with these, and ``export_generator``
    stores them next to the generator state_dict so that ``infer_generator``
    rebuilds the same module without unpickling Python objects (#1512).
    """
    return {
        "n_vocab": hparams["num_symbols"],
        "spec_channels": hparams["filter_length"] // 2 + 1,
        "segment_size": hparams["segment_size"] // hparams["hop_length"],
        "inter_channels": hparams["inter_channels"],
        "hidden_channels": hparams["hidden_channels"],
        "filter_channels": hparams["filter_channels"],
        "n_heads": hparams["n_heads"],
        "n_layers": hparams["n_layers"],
        "kernel_size": hparams["kernel_size"],
        "p_dropout": hparams["p_dropout"],
        "resblock": hparams["resblock"],
        "resblock_kernel_sizes": hparams["resblock_kernel_sizes"],
        "resblock_dilation_sizes": hparams["resblock_dilation_sizes"],
        "upsample_rates": hparams["upsample_rates"],
        "upsample_initial_channel": hparams["upsample_initial_channel"],
        "upsample_kernel_sizes": hparams["upsample_kernel_sizes"],
        "n_speakers": hparams["num_speakers"],
        "n_languages": hparams["num_languages"],
        "gin_channels": hparams["gin_channels"],
        "use_sdp": hparams["use_sdp"],
        "prosody_dim": hparams["prosody_dim"],
    }


class VitsModel(pl.LightningModule):
    def __init__(
        self,
        num_symbols: int,
        num_speakers: int,
        num_languages: int = 1,
        audio_log_epochs: int = 1,  # Log audio samples to WandB every N epochs
        # audio
        resblock="2",
        resblock_kernel_sizes=(3, 5, 7),
        resblock_dilation_sizes=(
            (1, 2),
            (2, 6),
            (3, 12),
        ),
        upsample_rates=(8, 8, 4),
        upsample_initial_channel=256,
        upsample_kernel_sizes=(16, 16, 8),
        # mel
        filter_length: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        mel_channels: int = 80,
        sample_rate: int = 22050,
        sample_bytes: int = 2,
        channels: int = 1,
        mel_fmin: float = 0.0,
        mel_fmax: float | None = None,
        # model
        inter_channels: int = 192,
        hidden_channels: int = 192,
        filter_channels: int = 768,
        n_heads: int = 2,
        n_layers: int = 6,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
        n_layers_q: int = 3,
        use_spectral_norm: bool = False,
        gin_channels: int = 0,
        use_sdp: bool = True,
        segment_size: int = 8192,
        prosody_dim: int = 16,
        # training
        dataset: list[str | Path] | None = None,
        learning_rate: float = 2e-4,
        betas: tuple[float, float] = (0.8, 0.99),
        eps: float = 1e-9,
        batch_size: int = 1,
        lr_decay: float = 0.999875,
        init_lr_ratio: float = 1.0,
        warmup_epochs: int = 5,
        c_mel: int = 45,
        c_kl: float = 1.0,
        grad_clip: float | None = None,
        num_workers: int = 2,
        seed: int = 1234,
        num_test_examples: int = 2,
        validation_split: float = 0.1,
        max_phoneme_ids: int | None = None,
        # Zero-shot TTS (enabled by default for multi-speaker models)
        use_zero_shot: bool = True,
        spk_embed_dim: int = 192,
        c_spk: float = 1.0,
        c_dino: float = 0.5,
        speaker_encoder_path: str | None = None,
        # Speaker embedding dropout for dual-mode training (DEPRECATED: no longer used,
        # spk_proj is now the sole speaker conditioning path)
        spk_emb_dropout: float = 0.0,
        # KL annealing: linearly increase KL weight from 0.1 to c_kl over this many epochs
        kl_annealing_epochs: int = 10,
        # WavLM Discriminator (enabled by default for improved audio quality)
        use_wavlm_discriminator: bool = True,
        wavlm_model_name: str = "microsoft/wavlm-base-plus",
        c_wavlm: float = 0.5,
        wavlm_every_n_steps: int = 1,
        # Band-split multi-resolution discriminator (opt-in, Issue #1446).
        # Off: no module, no state_dict key, no loss term, same D optimizer.
        use_band_split_mrd: bool = False,
        c_band_split_mrd: float = 1.0,
        # MB-iSTFT options
        c_sub_stft: float = 1.0,
        sub_stft_fft_sizes: tuple[int, ...] = (171, 384, 683),
        sub_stft_hop_sizes: tuple[int, ...] = (10, 30, 60),
        sub_stft_win_sizes: tuple[int, ...] = (60, 150, 300),
        # Training loop optimization
        # D:G update ratio (D updates every step, G updates every d_update_interval steps)
        d_update_interval: int = 2,
        # Exclude utterances whose spectrogram has more frames than this
        # (passed to PiperDataset by _load_datasets). None keeps every utterance.
        max_spec_length: int | None = None,
        # PQMF bank after a checkpoint load (issue #1444): "checkpoint" keeps
        # the loaded bank, "canonical" replaces it (``--pqmf-bank``).
        pqmf_bank: str = "checkpoint",
        **kwargs,
    ):
        super().__init__()
        if pqmf_bank not in PQMF_BANK_OPTIONS:
            raise ValueError(
                f"pqmf_bank must be one of {PQMF_BANK_OPTIONS}, got {pqmf_bank!r}"
            )
        self.automatic_optimization = (
            False  # Multiple optimizers require manual optimization
        )

        # Fix gin_channels BEFORE save_hyperparameters() so the correct value is saved
        # This fixes the bug where gin_channels=0 was saved for multi-speaker models
        if (num_speakers > 1 or num_languages > 1) and (gin_channels <= 0):
            gin_channels = 512

        self.save_hyperparameters()

        # Set up models
        self.model_g = SynthesizerTrn(**synthesizer_kwargs(self.hparams))
        # Tells forward whether the duration loss may train prosody_proj
        # (Issue #1445). configure_optimizers sets it again.
        self.model_g.freeze_dp = bool(getattr(self.hparams, "freeze_dp", False))
        self.model_d = MultiPeriodDiscriminator(
            use_spectral_norm=self.hparams.use_spectral_norm
        )

        # DINO center buffer for zero-shot speaker embedding regularization
        use_zero_shot = self.hparams.use_zero_shot and self.hparams.num_speakers > 1
        if use_zero_shot:
            self.register_buffer("dino_center", torch.zeros(self.hparams.gin_channels))

        # DINO EMA teacher for spk_proj (must be after model_g creation)
        self.spk_proj_teacher = None
        if use_zero_shot and hasattr(self.model_g, "spk_proj"):
            self.spk_proj_teacher = copy.deepcopy(self.model_g.spk_proj)
            self.spk_proj_teacher.requires_grad_(False)

        # CAM++ Speaker Encoder for SCL (optional, CPU-only ONNX, not an nn.Module)
        self.speaker_encoder = None
        if use_zero_shot and self.hparams.speaker_encoder_path is not None:
            encoder_path = Path(self.hparams.speaker_encoder_path)
            if encoder_path.exists():
                self.speaker_encoder = CamPPSpeakerEncoder(
                    str(encoder_path),
                    source_sr=self.hparams.sample_rate,
                )
                _LOGGER.info("CamPPSpeakerEncoder loaded: %s", encoder_path)
            else:
                _LOGGER.warning(
                    "speaker_encoder_path not found, SCL disabled: %s", encoder_path
                )

        # WavLM Discriminator (optional)
        self.model_d_wavlm = None
        if self.hparams.use_wavlm_discriminator:
            _LOGGER.info(
                f"Initializing WavLM Discriminator with model: {self.hparams.wavlm_model_name}"
            )
            self.model_d_wavlm = WavLMDiscriminator(
                model_name=self.hparams.wavlm_model_name,
                source_sample_rate=self.hparams.sample_rate,
            )

        # MB-iSTFT: PQMF for GT analysis + sub-band STFT loss
        self.pqmf = PQMF(subbands=4)
        # Share PQMF instance with the decoder to avoid duplicate buffers
        self.model_g.dec.pqmf = self.pqmf
        # Where the bank came from: set when ``apply_pqmf_bank_option`` replaces
        # a loaded bank, or restored from a checkpoint that recorded an earlier
        # switch. Saved by ``on_save_checkpoint`` (issue #1444).
        self.pqmf_lineage: dict = {"switched_from": None, "source_global_step": None}
        # ``global_step`` of the checkpoint ``on_load_checkpoint`` last read.
        self.pqmf_loaded_global_step: int | None = None
        self.sub_stft_loss = MultiResolutionSTFTLoss(
            fft_sizes=self.hparams.sub_stft_fft_sizes,
            hop_sizes=self.hparams.sub_stft_hop_sizes,
            win_sizes=self.hparams.sub_stft_win_sizes,
        )

        # Band-split MRD (optional, Issue #1446). Built after every other
        # module so enabling it leaves their random initialisation unchanged.
        self.model_d_bmrd = None
        if getattr(self.hparams, "use_band_split_mrd", False):
            _LOGGER.info(
                "Initializing band-split MRD, c_band_split_mrd=%s",
                self.hparams.c_band_split_mrd,
            )
            self.model_d_bmrd = BandSplitSpectrogramDiscriminator()

        # Training-only F0 / V-UV / energy heads (--aux-f0 / --aux-vuv /
        # --aux-energy, Issue #1448). Built after every other module (the band-split MRD included) so that
        # switching them on does not change the random initialisation of the
        # generator or the discriminators. Off (default), nothing is built.
        self.aux_head: ProsodyAuxHead | None = None
        aux_targets = enabled_aux_targets(self.hparams)
        if aux_targets:
            self.aux_head = ProsodyAuxHead(
                self.hparams.inter_channels,
                aux_targets,
                n_speakers=self.hparams.num_speakers,
            )
            _LOGGER.info("Auxiliary prosody heads enabled: %s", ", ".join(aux_targets))

        # Pitch spread / pause losses (--aux-pitch-spread / --pause-loss,
        # Issue #1449). Neither adds parameters or checkpoint keys; off
        # (default), nothing is built and the training step is unchanged.
        if self.hparams.get("aux_pitch_spread", False) and "f0" not in aux_targets:
            raise ValueError(
                "--aux-pitch-spread compares the spread of the --aux-f0 head's "
                "log F0 with the recording; add --aux-f0"
            )
        self.pause_loss_fn: PauseLoss | None = VitsModel._build_pause_loss(self)

        # Dataset splits
        self._train_dataset: Dataset | None = None
        self._val_dataset: Dataset | None = None
        self._test_dataset: Dataset | None = None
        self._load_datasets(validation_split, num_test_examples, max_phoneme_ids)

        # State kept between training optimizers
        self._y = None
        self._y_hat = None

        # --train-only / --train-embedding-rows (training scope). Checked and
        # applied here, before a DDP wrapper is built around the model, and
        # again in configure_optimizers. Off (default): nothing happens.
        self._row_mask_handles: list = []
        scope = VitsModel._train_scope(self)
        if scope is not None:
            apply_requires_grad(VitsModel._all_generator_named_params(self), scope)
            _LOGGER.info("Training scope: %s", describe_train_scope(scope))

    def _build_pause_loss(self) -> "PauseLoss | None":
        """The ``--pause-loss`` term, or None when it is off."""
        hparams = self.hparams
        if not hparams.get("pause_loss", False):
            return None
        if hparams.get("freeze_dp", False):
            raise ValueError(
                "--pause-loss trains the duration predictor, which --freeze-dp "
                "holds fixed; drop one of them. "
                "--resume-from-multispeaker-checkpoint turns --freeze-dp on "
                "unless --no-freeze-dp is given, and --resume_from_checkpoint "
                "keeps the resumed run's value"
            )
        id_map = hparams.get("phoneme_id_map")
        if id_map is None:
            dataset_dir = hparams.get("dataset_dir")
            config_path = Path(dataset_dir) / "config.json" if dataset_dir else None
            if config_path is None or not config_path.is_file():
                raise ValueError(
                    "--pause-loss reads the pause positions from the "
                    "phoneme_id_map of --dataset-dir's config.json, which was "
                    f"not found ({config_path})"
                )
            with open(config_path, encoding="utf-8") as config_file:
                id_map = json.load(config_file).get("phoneme_id_map")
        min_ms = float(hparams.get("pause_min_ms", DEFAULT_PAUSE_MIN_MS))
        min_frames = max(
            1, math.ceil(min_ms / 1000.0 * hparams.sample_rate / hparams.hop_length)
        )
        loss = PauseLoss(
            id_map,
            hparams.num_symbols,
            silence_db=float(hparams.get("pause_silence_db", DEFAULT_PAUSE_SILENCE_DB)),
            min_pause_frames=min_frames,
        )
        _LOGGER.info(
            "Pause loss enabled: c_pause=%s, a pause is >= %d silent frame(s) "
            "%.1f dB below the loud level",
            hparams.get("c_pause", 1.0),
            min_frames,
            loss.silence_db,
        )
        return loss

    def _aux_needs_f0(self) -> bool:
        """Whether an enabled auxiliary head reads the F0 cache."""
        aux_head = getattr(self, "aux_head", None)
        return aux_head is not None and bool(F0_TARGETS & set(aux_head.targets))

    def _prepare_aux_targets(self) -> None:
        """Check the F0 caches of the training split and set the F0 statistics."""
        if not VitsModel._aux_needs_f0(self):
            return
        dataset = self._train_dataset
        utterances = (
            [dataset.dataset.utterances[i] for i in dataset.indices]
            if hasattr(dataset, "indices")
            else dataset.utterances
        )
        with_f0 = sum(1 for utt in utterances if utt.f0_path is not None)
        if with_f0 == 0:
            raise ValueError(
                "--aux-f0 / --aux-vuv need F0, but no utterance of the training "
                "split has an f0_path. Run preprocess with --extract-f0."
            )
        if with_f0 < len(utterances):
            _LOGGER.warning(
                "%d of %d training utterances have no F0 cache; their frames are "
                "left out of the F0 / V-UV losses",
                len(utterances) - with_f0,
                len(utterances),
            )
        if "f0" in self.aux_head.targets:
            mean, std = compute_f0_stats(dataset, self.hparams.num_speakers)
            self.aux_head.set_f0_stats(mean, std)

    def _collate(self) -> UtteranceCollate:
        return UtteranceCollate(
            is_multispeaker=self.hparams.num_speakers > 1,
            segment_size=self.hparams.segment_size,
            is_multilanguage=self.hparams.num_languages > 1,
            with_f0=VitsModel._aux_needs_f0(self),
        )

    def _load_test_dataset(self, test_utterances_path: Path):
        """Load fixed test dataset for WandB audio logging.

        Ensures Japanese, English, and cross-lingual ja-en sentences are
        covered. Mixed sentences (language_id == -1) are auto-phonemized with
        the bilingual ``ja-en`` phonemizer (see ``get_phonemizer("ja-en")``
        below); extending to 6lang mixed phonemization is a TODO.
        """
        import json

        from .dataset import Utterance

        utterances = []

        with open(test_utterances_path, encoding="utf-8") as f:
            for line in f:
                data = json.loads(line.strip())

                # Mixed sentences (language_id == -1) need phonemization
                if data.get("language_id", 0) == -1:
                    from piper_plus_g2p import get_phonemizer

                    phonemizer = get_phonemizer("ja-en")
                    phonemes, prosody_info_list = phonemizer.phonemize_with_prosody(
                        data["text"]
                    )

                    # Load phoneme_id_map from config.json
                    config_path = self.hparams.dataset_dir / "config.json"
                    with open(config_path, encoding="utf-8") as cfg:
                        config = json.load(cfg)
                        pid_map = config["phoneme_id_map"]

                    # Convert phonemes to IDs
                    phoneme_ids = []
                    prosody_features = []
                    for phoneme, prosody_info in zip(
                        phonemes, prosody_info_list, strict=True
                    ):
                        if phoneme in pid_map:
                            ids = pid_map[phoneme]
                            phoneme_ids.extend(ids)
                            for _ in ids:
                                if prosody_info is not None:
                                    prosody_features.append(
                                        {
                                            "a1": prosody_info.a1,
                                            "a2": prosody_info.a2,
                                            "a3": prosody_info.a3,
                                        }
                                    )
                                else:
                                    prosody_features.append(None)

                    # Apply post-processing (BOS/EOS/padding)
                    phoneme_ids, prosody_features = phonemizer.post_process_ids(
                        phoneme_ids, prosody_features, pid_map
                    )

                    data["phoneme_ids"] = phoneme_ids
                    data["prosody_features"] = prosody_features
                    # Set language_id to ja (0) for mixed sentences (or detect from text)
                    data["language_id"] = config.get("language_id_map", {}).get("ja", 0)

                # Create Utterance object
                utt = Utterance(
                    phoneme_ids=torch.LongTensor(data["phoneme_ids"]),
                    audio_norm_path=None,  # Not needed for test set
                    audio_spec_path=None,
                    speaker_id=data.get("speaker_id", 0),
                    language_id=data.get("language_id", 0),
                    prosody_features=data.get("prosody_features"),
                    text=data["text"],  # Store original text for logging
                )
                utterances.append(utt)

        _LOGGER.info(
            f"Loaded {len(utterances)} fixed test utterances from {test_utterances_path}"
        )
        return utterances

    def _load_datasets(
        self,
        validation_split: float,
        num_test_examples: int,
        max_phoneme_ids: int | None = None,
    ):
        if self.hparams.dataset is None:
            _LOGGER.debug("No dataset to load")
            return

        validate_cache = self.hparams.get("validate_cache", False)
        # Checkpoints saved before #1040 store max_spec_length=700 in their
        # hparams but never applied it; only a model built for training with an
        # explicit --max-spec-length reaches this point with a dataset.
        max_spec_length = self.hparams.get("max_spec_length")
        filter_length = self.hparams.filter_length
        if max_spec_length is not None:
            _LOGGER.info(
                "Excluding utterances longer than max_spec_length=%s frames",
                max_spec_length,
            )

        # Try to load fixed test dataset first
        test_utterances_path = self.hparams.dataset_dir / "test_utterances.jsonl"
        if test_utterances_path.exists():
            self._test_dataset = self._load_test_dataset(test_utterances_path)
            # Load train/val datasets without test examples
            full_dataset = PiperDataset(
                self.hparams.dataset,
                max_phoneme_ids=max_phoneme_ids,
                max_spec_length=max_spec_length,
                filter_length=filter_length,
                validate_cache=validate_cache,
                load_f0=VitsModel._aux_needs_f0(self),
            )
            valid_set_size = int(len(full_dataset) * validation_split)
            train_set_size = len(full_dataset) - valid_set_size
            split_generator = torch.Generator().manual_seed(self.hparams.seed)
            self._train_dataset, self._val_dataset = random_split(
                full_dataset,
                [train_set_size, valid_set_size],
                generator=split_generator,
            )
        else:
            # Fallback: use random split (old behavior)
            _LOGGER.warning(
                f"Fixed test dataset not found at {test_utterances_path}, using random split"
            )
            full_dataset = PiperDataset(
                self.hparams.dataset,
                max_phoneme_ids=max_phoneme_ids,
                max_spec_length=max_spec_length,
                filter_length=filter_length,
                validate_cache=validate_cache,
                load_f0=VitsModel._aux_needs_f0(self),
            )
            valid_set_size = int(len(full_dataset) * validation_split)
            train_set_size = len(full_dataset) - valid_set_size - num_test_examples

            split_generator = torch.Generator().manual_seed(self.hparams.seed)
            self._train_dataset, self._test_dataset, self._val_dataset = random_split(
                full_dataset,
                [train_set_size, num_test_examples, valid_set_size],
                generator=split_generator,
            )

        VitsModel._prepare_aux_targets(self)

    def forward(
        self, text, text_lengths, scales, sid=None, lid=None, prosody_features=None
    ):
        noise_scale = scales[0]
        length_scale = scales[1]
        noise_scale_w = scales[2]
        audio, *_ = self.model_g.infer(
            text,
            text_lengths,
            noise_scale=noise_scale,
            length_scale=length_scale,
            noise_scale_w=noise_scale_w,
            sid=sid,
            lid=lid,
            prosody_features=prosody_features,
        )

        return audio

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        """Normalise older checkpoints in place before Lightning loads them.

        Lightning calls this hook *before* ``load_state_dict``, which is the
        only place a fix can land for ``VitsModel.load_from_checkpoint`` and
        ``trainer.fit(ckpt_path=...)`` alike — both raise on a size mismatch
        before any caller-side code gets a chance to intervene, and
        ``strict=False`` does not help (it tolerates missing/unexpected keys,
        never mismatched shapes).

        Handles checkpoints predating the Multi-scale FiLM decoder (issue
        #616), plus the ``torch.compile`` and DDP weight-norm key formats.
        """
        model_sd = self.state_dict()

        state_dict = checkpoint.get("state_dict")
        cond_migrated = 0
        if state_dict:
            checkpoint["state_dict"], stats = normalize_checkpoint_state_dict(
                state_dict, model_sd
            )
            cond_migrated = stats["cond_migrated"]
            if cond_migrated:
                _LOGGER.info(
                    "Loaded a pre-FiLM checkpoint; decoder conditioning was "
                    "migrated to the Multi-scale FiLM layout (issue #616)."
                )

        # EMA shadow params live in the decoder's own namespace and are applied
        # by EMACallback later in the restore sequence. Migrating them here as
        # well keeps the two halves of the checkpoint consistent; the migration
        # is idempotent, so EMACallback re-running it is harmless.
        ema_state = checkpoint.get("ema_generator_state")
        if isinstance(ema_state, dict) and ema_state.get("shadow_params"):
            ema_state["shadow_params"], _ = migrate_prefilm_decoder_cond(
                ema_state["shadow_params"], self.model_g.dec.state_dict()
            )

        # Adam moments are shaped like the parameters they track, so the
        # decoder migration invalidates them too. `optimizer.load_state_dict`
        # does not check shapes, so leaving them alone means the resume dies at
        # the first `step()` — and the caller's fallback then silently restarts
        # from epoch 0. Widen them when the parameter ordering can be
        # validated; otherwise drop them loudly.
        # Only pre-FiLM weights can come with pre-FiLM moments. The shape test
        # alone also matches current moments that happen to be half as long as
        # a FiLM dec.cond tensor (e.g. a 256-wide bias against the 512-wide
        # dec.cond.bias), and dropping that valid state broke strict resume.
        if cond_migrated and optimizer_states_need_migration(checkpoint, model_sd):
            if (
                migrate_prefilm_optimizer_states(
                    checkpoint, self._generator_named_params()
                )
                == 0
            ):
                checkpoint.pop("optimizer_states", None)
                checkpoint.pop("lr_schedulers", None)
                _LOGGER.warning(
                    "Optimizer state is in the pre-FiLM layout and its parameter "
                    "ordering could not be validated, so it was discarded. "
                    "Training resumes from epoch %s with the checkpoint's weights "
                    "but freshly initialised optimizer moments.",
                    checkpoint.get("epoch", "?"),
                )

        VitsModel._migrate_aux_checkpoint(self, checkpoint)

        # PQMF bank (issue #1444). Keep the lineage the checkpoint recorded;
        # with pqmf_bank="canonical", replace the bank in the state dict that
        # Lightning loads right after this hook (load_from_checkpoint and
        # trainer.fit(ckpt_path=...) alike).
        self.restore_pqmf_record(checkpoint)
        global_step = checkpoint.get("global_step")
        self.pqmf_loaded_global_step = None if global_step is None else int(global_step)
        state_dict = checkpoint.get("state_dict")
        if state_dict and self._pqmf_bank_option() == "canonical":
            self._switch_state_dict_pqmf(state_dict, checkpoint.get("global_step"))

    def _migrate_aux_checkpoint(self, checkpoint: dict) -> None:
        """Let a resumed run switch the auxiliary heads on, off or change them.

        When the checkpoint's ``aux_head.*`` weights differ from this model's
        (``--aux-*`` flags changed between runs), heads only this model has
        keep their initial values, heads only the checkpoint has are dropped,
        and the generator optimizer state is re-laid: the generator's own
        moments are kept, the heads restart without moments. Same heads on
        both sides: nothing changes.
        """
        state_dict = checkpoint.get("state_dict")
        if not state_dict:
            return
        saved = [k for k in state_dict if k.startswith("aux_head.")]
        aux_head = getattr(self, "aux_head", None)
        own = (
            {f"aux_head.{k}": v for k, v in aux_head.state_dict().items()}
            if aux_head is not None
            else {}
        )
        if set(saved) == set(own):
            return
        for key in saved:
            if key not in own:
                del state_dict[key]
        for key, value in own.items():
            state_dict.setdefault(key, value.detach().clone())
        _LOGGER.warning(
            "Checkpoint auxiliary heads (%d tensor(s)) differ from this run's "
            "(--aux-f0 / --aux-vuv / --aux-energy, %d tensor(s)); heads new to "
            "this run start from their initial values and without optimizer "
            "moments.",
            len(saved),
            len(own),
        )

        n_aux = len(VitsModel._aux_named_params(self))
        n_generator = len(VitsModel._generator_named_params(self)) - n_aux
        states = checkpoint.get("optimizer_states")
        if not states:
            return
        opt_g_state = states[0]
        groups = opt_g_state.get("param_groups") or []
        ids = list(groups[0]["params"]) if len(groups) == 1 else []
        if len(ids) != n_generator + len(saved):
            # Not the layout configure_optimizers writes; Lightning reports
            # the mismatch when it loads the optimizer.
            _LOGGER.warning(
                "Generator optimizer state does not have the expected %d "
                "parameter(s); it is left unchanged",
                n_generator + len(saved),
            )
            return
        for dropped in ids[n_generator:]:
            opt_g_state["state"].pop(dropped, None)
        next_id = max(ids, default=-1) + 1
        groups[0]["params"] = ids[:n_generator] + list(range(next_id, next_id + n_aux))

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        """Record which PQMF bank the checkpoint carries (issue #1444)."""
        checkpoint[PQMF_BANK_RECORD_KEY] = self.pqmf_bank_record()

    # --- PQMF bank (issue #1444) ---------------------------------------------

    def _pqmf_bank_option(self) -> str:
        # Checkpoints saved before the option existed have no such hparam.
        return getattr(self.hparams, "pqmf_bank", "checkpoint")

    def pqmf_bank_record(self) -> dict:
        """``{"schema", "bank", "switched_from", "source_global_step"}``.

        ``bank`` is read from the live buffers (``legacy`` / ``canonical`` /
        ``unknown``). ``switched_from`` is the bank a ``--pqmf-bank canonical``
        load replaced (``None`` if none was), kept through later loads of the
        saved checkpoint; ``source_global_step`` is the ``global_step`` of the
        checkpoint whose bank was replaced.
        """
        return {
            "schema": PQMF_BANK_RECORD_SCHEMA,
            "bank": identify_pqmf_bank(self.pqmf),
            "switched_from": self.pqmf_lineage.get("switched_from"),
            "source_global_step": self.pqmf_lineage.get("source_global_step"),
        }

    def restore_pqmf_record(self, checkpoint: dict) -> None:
        """Take over the switch lineage a loaded checkpoint recorded."""
        record = checkpoint.get(PQMF_BANK_RECORD_KEY)
        if not isinstance(record, dict):
            record = {}
        self.pqmf_lineage = {
            "switched_from": record.get("switched_from"),
            "source_global_step": record.get("source_global_step"),
        }

    def apply_pqmf_bank_option(self, *, source_global_step: int | None = None) -> bool:
        """Replace the loaded PQMF bank if ``pqmf_bank == "canonical"``.

        Call after a weight transfer that restored the checkpoint's bank
        (``--resume-from-multispeaker-checkpoint``, single-speaker transfer,
        the weights-only resume fallback). Returns ``True`` if the bank was
        replaced. The decoder and the sub-band loss target share the module,
        so both change together. Idempotent: a canonical bank is left alone
        and keeps the lineage of the first switch.

        Only the bank changes: the decoder was trained against the old one, so
        it must be retrained before the model is used (issue #1444).
        """
        if self._pqmf_bank_option() != "canonical":
            return False
        current = identify_pqmf_bank(self.pqmf)
        modules = [self.pqmf]
        dec_pqmf = getattr(self.model_g.dec, "pqmf", None)
        if dec_pqmf is not None and dec_pqmf is not self.pqmf:
            modules.append(dec_pqmf)
            if current == "canonical":
                current = identify_pqmf_bank(dec_pqmf)
        if current == "canonical":
            return False
        for module in modules:
            load_canonical_pqmf_(module)
        self.pqmf_lineage = {
            "switched_from": current,
            "source_global_step": source_global_step,
        }
        _LOGGER.warning(
            "PQMF bank replaced: %s -> canonical (--pqmf-bank canonical). The "
            "decoder was trained against the %s bank; retrain it before use.",
            current,
            current,
        )
        return True

    def _switch_state_dict_pqmf(self, state_dict: dict, global_step) -> None:
        groups: dict[str, dict] = {}
        for key, value in state_dict.items():
            for name in ("analysis_filter", "synthesis_filter", "updown_filter"):
                if key == f"pqmf.{name}" or key.endswith(f".pqmf.{name}"):
                    groups.setdefault(key[: -len(name)], {})[name] = value
        if not groups:
            return
        # A load keeps the ``pqmf.*`` values (loaded after ``model_g``).
        kept = groups.get("pqmf.") or next(iter(groups.values()))
        current = identify_pqmf_bank(kept)
        canonical = canonical_pqmf_state(self.pqmf.subbands)
        for prefix, group in groups.items():
            for name, value in group.items():
                state_dict[prefix + name] = canonical[name].to(value.dtype)
        if current == "canonical":
            return  # nothing replaced; keep the recorded lineage
        self.pqmf_lineage = {
            "switched_from": current,
            "source_global_step": None if global_step is None else int(global_step),
        }
        _LOGGER.warning(
            "PQMF bank replaced while loading: %s -> canonical (--pqmf-bank "
            "canonical). Retrain the decoder before using the model.",
            current,
        )

    def _generator_named_params(self) -> list:
        """``(name, tensor)`` in the order the generator optimizer receives them.

        Mirrors ``configure_optimizers``: the generator optimizer is built from
        ``model_g.parameters()`` filtered by ``requires_grad``. ``freeze_dp`` is
        applied there, i.e. *after* this hook runs, so the filter is replayed
        from hparams instead of read off the live flags.
        """
        scope = VitsModel._train_scope(self)
        if scope is not None:
            # --train-only / --train-embedding-rows: the full group, then the
            # row-restricted group (configure_optimizers' order).
            return scope.named_params()
        freeze_dp = bool(getattr(self.hparams, "freeze_dp", False))
        return [
            (f"model_g.{name}", param)
            for name, param in self.model_g.named_parameters()
            if param.requires_grad and not (freeze_dp and name.startswith("dp."))
        ] + VitsModel._aux_named_params(self)

    def _all_generator_named_params(self) -> list:
        """Every generator parameter (``model_g.*``, then ``aux_head.*``)."""
        return [
            (f"model_g.{name}", param)
            for name, param in self.model_g.named_parameters()
        ] + VitsModel._aux_named_params(self)

    def _train_scope(self):
        """The ``--train-only`` / ``--train-embedding-rows`` split, or None when off."""
        hparams = getattr(self, "hparams", None)
        train_only = getattr(hparams, "train_only", None)
        rows = getattr(hparams, "train_embedding_rows", None)
        if not train_scope_is_active(train_only, rows):
            return None
        return select_generator_params(
            VitsModel._all_generator_named_params(self),
            train_only=train_only,
            embedding_rows=rows,
            freeze_dp=bool(getattr(hparams, "freeze_dp", False)),
        )

    def _aux_named_params(self) -> list:
        """``(name, tensor)`` of the auxiliary heads; empty when they are off.

        They follow the generator's parameters in the same parameter group of
        the generator optimizer.
        """
        aux_head = getattr(self, "aux_head", None)
        if aux_head is None:
            return []
        return [
            (f"aux_head.{name}", param) for name, param in aux_head.named_parameters()
        ]

    def on_train_epoch_end(self):
        """Step LR schedulers at the end of each epoch.

        With automatic_optimization=False, Lightning does not step schedulers
        automatically. We must do it manually.
        """
        for sch in self.lr_schedulers():
            sch.step()

    def on_train_epoch_start(self):
        """エポック開始時にSpeakerBalancedBatchSamplerのepochを更新"""
        if (
            hasattr(self, "_train_batch_sampler")
            and self._train_batch_sampler is not None
        ):
            self._train_batch_sampler.set_epoch(self.current_epoch)
            _LOGGER.debug(
                "Set SpeakerBalancedBatchSampler epoch to %d", self.current_epoch
            )

    def train_dataloader(self):
        # Check if pin_memory should be disabled (for memory-constrained multi-GPU setups)
        pin_memory = not getattr(self.hparams, "no_pin_memory", False)

        collate_fn = self._collate()

        # マルチスピーカーでsamples_per_speakerが設定されている場合は
        # SpeakerBalancedBatchSamplerを使用
        samples_per_speaker = getattr(self.hparams, "samples_per_speaker", 0)
        if self.hparams.num_speakers > 1 and samples_per_speaker > 0:
            language_group_balance = getattr(
                self.hparams, "language_balanced_sampling", None
            )
            # CLI default is False (store_true); convert to None for auto-detection
            if language_group_balance is False:
                language_group_balance = None
            self._train_batch_sampler = SpeakerBalancedBatchSampler(
                self._train_dataset,
                batch_size=self.hparams.batch_size,
                samples_per_speaker=samples_per_speaker,
                drop_last=True,
                language_group_balance=language_group_balance,
            )
            _LOGGER.info(
                "Using SpeakerBalancedBatchSampler: batch_size=%d, samples_per_speaker=%d, "
                "speakers_per_batch=%d",
                self.hparams.batch_size,
                samples_per_speaker,
                self.hparams.batch_size // samples_per_speaker,
            )
            return DataLoader(
                self._train_dataset,
                collate_fn=collate_fn,
                batch_sampler=self._train_batch_sampler,
                num_workers=self.hparams.num_workers,
                pin_memory=pin_memory,
                persistent_workers=(self.hparams.num_workers > 0),
                prefetch_factor=(2 if self.hparams.num_workers > 0 else None),
            )
        else:
            # 従来の動作（ランダムサンプリング）
            self._train_batch_sampler = None
            return DataLoader(
                self._train_dataset,
                collate_fn=collate_fn,
                num_workers=self.hparams.num_workers,
                batch_size=self.hparams.batch_size,
                shuffle=True,
                pin_memory=pin_memory,
                persistent_workers=(self.hparams.num_workers > 0),
                prefetch_factor=(2 if self.hparams.num_workers > 0 else None),
            )

    def val_dataloader(self):
        # Check if pin_memory should be disabled (for memory-constrained multi-GPU setups)
        pin_memory = not getattr(self.hparams, "no_pin_memory", False)
        # Cap val workers to 2 to avoid RAM exhaustion in DDP multi-GPU setups
        # (total workers = num_workers × devices; val doesn't need many workers)
        num_workers = min(self.hparams.num_workers, 2)
        return DataLoader(
            self._val_dataset,
            collate_fn=self._collate(),
            num_workers=num_workers,
            batch_size=self.hparams.batch_size,
            pin_memory=pin_memory,
            persistent_workers=(num_workers > 0),
            prefetch_factor=(2 if num_workers > 0 else None),
        )

    def test_dataloader(self):
        return DataLoader(
            self._test_dataset,
            collate_fn=UtteranceCollate(
                is_multispeaker=self.hparams.num_speakers > 1,
                segment_size=self.hparams.segment_size,
                is_multilanguage=self.hparams.num_languages > 1,
            ),
            num_workers=self.hparams.num_workers,
            batch_size=self.hparams.batch_size,
        )

    @staticmethod
    def _ddp_synced_is_finite(loss: torch.Tensor) -> bool:
        """全 rank 同期で loss が有限かを判定する (skip-batch 決定用)。

        DDP では loss skip が rank ごとにバラつくと all_reduce が mismatch して
        NCCL collective timeout (default 30 分後にプロセス終了) を引き起こす。
        ``is_finite`` を ``ReduceOp.MIN`` で同期し、**1 rank でも非有限なら
        全 rank で False** を返す (= 全 rank skip)。

        Single GPU や DDP 未初期化環境ではローカル判定のみ。
        """
        is_finite = torch.isfinite(loss).to(torch.uint8).reshape(())
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(is_finite, op=torch.distributed.ReduceOp.MIN)
        return is_finite.item() == 1

    def training_step(self, batch: Batch, batch_idx: int):
        # Manual optimization for multiple optimizers
        opt_g, opt_d = self.optimizers()

        # D:G update ratio: G forward is always needed (produces _y, _y_hat for D),
        # but G backward+step only runs every d_update_interval steps.
        d_update_interval = self.hparams.d_update_interval
        schedule_batch_idx = _schedule_batch_index(self, batch_idx)
        self._schedule_batch_idx = schedule_batch_idx
        update_generator = schedule_batch_idx % d_update_interval == 0

        # Periodic batch-info log for debugging (CUDA illegal access の発生位置特定用)
        if batch_idx % 50 == 0:
            try:
                _LOGGER.info(
                    "[batch-info] step=%d batch_idx=%d B=%d phoneme_max=%d "
                    "audio_max=%d spec_max=%d",
                    self.global_step,
                    batch_idx,
                    batch.phoneme_ids.shape[0],
                    int(batch.phoneme_lengths.max().item()),
                    int(batch.audio_lengths.max().item()),
                    int(batch.spectrogram_lengths.max().item()),
                )
            except Exception:
                pass

        # Always run G forward pass (needed for _y, _y_hat used by D)
        loss_g = self.training_step_g(batch)

        # Forward NaN/Inf detection: backward 中の数値的問題および DDP の
        # all_reduce mismatch (30 分タイムアウト → "CUDA illegal" 偽装) を防ぐため、
        # loss が non-finite なら batch ごと skip する。DDP 全 rank で同期する。
        if not self._ddp_synced_is_finite(loss_g):
            local_finite = bool(torch.isfinite(loss_g).item())
            _LOGGER.warning(
                "Non-finite loss_g detected (DDP-synced skip) at step=%d, "
                "batch_idx=%d, local_finite=%s. Skipping batch to maintain "
                "all_reduce consistency.",
                self.global_step,
                batch_idx,
                local_finite,
            )
            self._log_with_batch_info("non_finite_skip", 1.0, batch)
            opt_g.zero_grad(set_to_none=True)
            opt_d.zero_grad(set_to_none=True)
            self._y = None
            self._y_hat = None
            return

        if update_generator:
            # Train generator: backward + optimizer step
            opt_g.zero_grad()
            self.manual_backward(loss_g)
            # Clipping runs in on_before_optimizer_step, after AMP unscaling.
            opt_g.step()
        else:
            # Skip G update on this step (D-only step)
            self._log_with_batch_info("g_step_skipped", 1.0, batch)

        # Train discriminator (every step)
        opt_d.zero_grad()
        loss_d = self.training_step_d(batch)

        # DDP-synced finite check for D (同上: 全 rank 同期で skip)
        if not self._ddp_synced_is_finite(loss_d):
            local_finite = bool(torch.isfinite(loss_d).item())
            _LOGGER.warning(
                "Non-finite loss_d (DDP-synced skip) at step=%d, batch_idx=%d, "
                "local_finite=%s. Skipping D update.",
                self.global_step,
                batch_idx,
                local_finite,
            )
            opt_d.zero_grad(set_to_none=True)
            self._y = None
            self._y_hat = None
            return

        self.manual_backward(loss_d)
        opt_d.step()

        # Clear instance variables to release references
        self._y = None
        self._y_hat = None

        # Periodic memory cleanup to prevent fragmentation
        if batch_idx % MEMORY_CLEANUP_FREQUENCY == 0:
            if torch.cuda.is_available():
                torch.cuda.synchronize()  # Wait for GPU operations to complete
                torch.cuda.empty_cache()
                # Use info level only for first cleanup, then debug
                if batch_idx == 0:
                    _LOGGER.info(
                        "D:G ratio = %d:1 | Memory cache clearing every %d iterations",
                        d_update_interval,
                        MEMORY_CLEANUP_FREQUENCY,
                    )
                else:
                    _LOGGER.debug(f"Memory cache cleared at iteration {batch_idx}")

    def _grad_clip_parameters(self, optimizer) -> list | None:
        """Parameters clipped together before ``optimizer`` steps.

        G clips every generator parameter, D every parameter its optimizer
        holds (``discriminator_parameters``). ``None`` for an optimizer that
        is neither.
        """
        optimizer = getattr(optimizer, "optimizer", optimizer)
        opt_g, opt_d = self.optimizers(use_pl_optimizer=False)
        if optimizer is opt_g:
            return list(self.model_g.parameters()) + [
                p for _, p in VitsModel._aux_named_params(self)
            ]
        if optimizer is opt_d:
            return self.discriminator_parameters()
        if not getattr(self, "_warned_unknown_clip_optimizer", False):
            self._warned_unknown_clip_optimizer = True
            _LOGGER.warning(
                "gradient clipping skipped: %s is neither the generator nor the "
                "discriminator optimizer",
                type(optimizer).__name__,
            )
        return None

    def on_before_optimizer_step(self, optimizer) -> None:
        """Clip gradients (``--gradient-clip-val``) on their unscaled values.

        Under ``16-mixed`` the GradScaler multiplies the loss before backward,
        so right after ``manual_backward`` the gradients are ``scale`` times
        too large. Lightning calls this hook from inside ``opt.step()``:
        ``MixedPrecision.optimizer_step`` has already run ``scaler.unscale_``
        for a regular optimizer, but leaves a fused one (``AdamW(fused=True)``,
        the GPU default) to unscale inside its kernel, so this hook unscales
        it here first. ``scaler.step`` then sees the optimizer as unscaled,
        keeps the inf check from ``unscale_`` and passes no ``grad_scale`` to
        the kernel. ``LightningModule.clip_gradients`` is not used: it does
        not unscale and refuses a fused optimizer under 16-mixed. Without a
        scaler (32-true, bf16-mixed) this clips exactly what ``training_step``
        used to clip before ``opt.step()``.
        """
        grad_clip = getattr(self.hparams, "grad_clip", None)
        if grad_clip is None:
            return
        params = self._grad_clip_parameters(optimizer)
        if params is None:
            return
        raw = getattr(optimizer, "optimizer", optimizer)
        scaler = getattr(self.trainer.precision_plugin, "scaler", None)
        if scaler is not None and getattr(raw, "_step_supports_amp_scaling", False):
            scaler.unscale_(raw)
        torch.nn.utils.clip_grad_norm_(params, grad_clip)

    def discriminator_parameters(self) -> list:
        """Parameters of the D optimizer, in its order.

        MPD first, then WavLM and the band-split MRD when enabled. New
        discriminators go at the end so the optimizer-state indices of the
        existing ones do not move. A subclass that skips ``__init__`` (the
        training-loop test hosts) has no ``model_d_bmrd`` and counts as off.
        """
        params = list(self.model_d.parameters())
        for module in (self.model_d_wavlm, getattr(self, "model_d_bmrd", None)):
            if module is not None:
                params += list(module.parameters())
        return params

    def _wavlm_due(self, *, generator: bool = False) -> bool:
        """Whether this batch runs the WavLM discriminator.

        G and D read the same batch index latched in ``training_step``. On the
        G side the WavLM loss only matters on batches where G is updated, so it
        is computed only when both periods coincide.
        """
        idx = getattr(self, "_schedule_batch_idx", 0)
        due = idx % self.hparams.wavlm_every_n_steps == 0
        if generator and self.training:
            due = due and idx % self.hparams.d_update_interval == 0
        return due

    def _wavlm_g_loss_scale(self) -> int:
        """Compensate the G-side WavLM frequency among G updates, not batches.

        G updates every d batches and WavLM runs every w batches, so they
        coincide every lcm(d, w) batches, i.e. every w / gcd(w, d) G updates.
        """
        w = self.hparams.wavlm_every_n_steps
        return w // math.gcd(w, self.hparams.d_update_interval)

    def _log_with_batch_info(
        self, key: str, value, batch: Batch = None, batch_size: int = None
    ):
        """Helper method to log with proper batch_size and sync_dist settings."""
        if batch_size is None:
            if batch is not None:
                batch_size = batch.phoneme_ids.size(0)
            else:
                batch_size = self._y.size(0) if hasattr(self, "_y") else None

        # With sync_dist=True, self.log hands the tensor as-is to the strategy's
        # all_reduce, and NCCL rejects CPU tensors ("No backend type associated
        # with device type cpu"), so the value has to live on self.device.
        if isinstance(value, torch.Tensor):
            value = value.detach().to(self.device)
        else:
            # self.log would turn a Python number into a CUDA tensor with a
            # pageable host-to-device copy, which waits for all queued GPU work
            # (once per batch right after the D step). torch.full writes the
            # number with a fill kernel instead, so there is no copy to wait
            # for, and the value and default dtype match what self.log makes.
            value = torch.full(
                (), value, dtype=torch.get_default_dtype(), device=self.device
            )
        sync_dist = self.trainer.world_size > 1
        self.log(key, value, batch_size=batch_size, sync_dist=sync_dist)

    def _get_wandb_logger(self):
        """Get WandB logger from trainer's logger list, if available.

        Returns:
            WandbLogger instance or None if not found/unavailable
        """
        if not WANDB_AVAILABLE:
            return None

        # PyTorch Lightning 2.x uses trainer.loggers (plural) for multiple loggers
        if hasattr(self.trainer, "loggers") and self.trainer.loggers:
            loggers = self.trainer.loggers
        else:
            # Fallback to trainer.logger (singular)
            trainer_logger = self.trainer.logger
            loggers = (
                trainer_logger if isinstance(trainer_logger, list) else [trainer_logger]
            )

        for logger in loggers:
            # Check by class name to avoid import dependency
            if logger.__class__.__name__ == "WandbLogger":
                return logger

        return None

    def training_step_g(self, batch: Batch):
        (
            x,
            x_lengths,
            y,
            _,
            spec,
            spec_lengths,
            _speaker_ids,
            language_ids,
            prosody_features,
        ) = (
            batch.phoneme_ids,
            batch.phoneme_lengths,
            batch.audios,
            batch.audio_lengths,
            batch.spectrograms,
            batch.spectrogram_lengths,
            batch.speaker_ids if batch.speaker_ids is not None else None,
            batch.language_ids if batch.language_ids is not None else None,
            batch.prosody_features if batch.prosody_features is not None else None,
        )
        speaker_embeddings = getattr(batch, "speaker_embeddings", None)

        # Speaker embedding perturbation for zero-shot generalization
        # (sigma=0.05 improves robustness to unseen speaker embeddings at inference)
        # NOTE: noise 加算後に L2 再正規化を行う。CAM++ 出力 (norm=1.0) に対し、
        # ``+ N(0, σ² I)`` を加えると期待 norm が ``√(1 + σ²·dim)`` (sigma=0.05,
        # dim=192 で約 1.22) に増加する。再正規化しないと spk_proj の入力分布が
        # train/inference で magnitude 不一致 (~22%) となり、学習進行と共に
        # spk_proj の重み増大に伴って ``log_softmax(student_emb / τ)`` が発散、
        # ``loss_dino`` が NaN マスクで 0 に貼り付く現象が発生する
        # (multi-6lang スクラッチで step ~1249 から実測)。
        if self.training and speaker_embeddings is not None:
            sigma = getattr(self.hparams, "spk_emb_noise_sigma", 0.05)
            speaker_embeddings = (
                speaker_embeddings + torch.randn_like(speaker_embeddings) * sigma
            )
            speaker_embeddings = torch.nn.functional.normalize(
                speaker_embeddings, p=2, dim=-1
            )

        pause_loss_fn = getattr(self, "pause_loss_fn", None)
        g_output = self.model_g(
            x,
            x_lengths,
            spec,
            spec_lengths,
            None,  # sid=None: emb_g disabled, spk_proj is the sole speaker conditioning path
            lid=language_ids,
            prosody_features=prosody_features,
            speaker_embeddings=speaker_embeddings,
            return_log_durations=pause_loss_fn is not None,
        )
        y_hat = g_output.waveform
        l_length = g_output.duration_loss
        ids_slice = g_output.ids_slice
        z_mask = g_output.y_mask
        z_p = g_output.latents[1]
        m_p = g_output.latents[2]
        logs_p = g_output.latents[3]
        logs_q = g_output.latents[5]
        o_mb = g_output.decoder_subbands
        self._y_hat = y_hat.contiguous()

        mel = spec_to_mel_torch(
            spec,
            self.hparams.filter_length,
            self.hparams.mel_channels,
            self.hparams.sample_rate,
            self.hparams.mel_fmin,
            self.hparams.mel_fmax,
        )
        y_mel = slice_segments(
            mel,
            ids_slice,
            self.hparams.segment_size // self.hparams.hop_length,
        )
        y_hat_mel = mel_spectrogram_torch(
            y_hat.squeeze(1),
            self.hparams.filter_length,
            self.hparams.mel_channels,
            self.hparams.sample_rate,
            self.hparams.hop_length,
            self.hparams.win_length,
            self.hparams.mel_fmin,
            self.hparams.mel_fmax,
        )
        y = slice_segments(
            y,
            ids_slice * self.hparams.hop_length,
            self.hparams.segment_size,
        )  # slice

        # Ensure contiguous memory layout to prevent fragmentation
        y = y.contiguous()
        y_hat = y_hat.contiguous()

        # Save for training_step_d
        self._y = y

        _y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = self.model_d(y, y_hat)

        with autocast(self.device.type, enabled=False):
            # KL annealing: linearly increase from 0.1*c_kl to c_kl
            if (
                self.hparams.kl_annealing_epochs > 0
                and self.current_epoch < self.hparams.kl_annealing_epochs
            ):
                kl_weight = self.hparams.c_kl * (
                    0.1 + 0.9 * self.current_epoch / self.hparams.kl_annealing_epochs
                )
            else:
                kl_weight = self.hparams.c_kl

            # Generator loss
            loss_dur = torch.sum(l_length.float())
            # Clamp SDP NLL to prevent loss_dur from dominating loss_gen_all
            loss_dur = torch.clamp(loss_dur, min=-100.0)
            loss_mel = F.l1_loss(y_mel, y_hat_mel) * self.hparams.c_mel
            loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * kl_weight

            loss_fm = feature_loss(fmap_r, fmap_g)
            loss_gen, _losses_gen = generator_loss(y_d_hat_g)

            loss_gen_all = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl

            # Training-only prosody heads on the expanded prior (Issue #1448)
            aux_head = getattr(self, "aux_head", None)
            if aux_head is not None:
                aux_losses = aux_head.compute_losses(
                    m_p,
                    z_mask,
                    spec,
                    getattr(batch, "f0", None),
                    getattr(batch, "vuv", None),
                    getattr(batch, "f0_mask", None),
                    _speaker_ids,
                    pitch_spread=bool(self.hparams.get("aux_pitch_spread", False)),
                )
                for name, value in aux_losses.items():
                    weighted = value * self.hparams.get(f"c_aux_{name}", 1.0)
                    loss_gen_all = loss_gen_all + weighted
                    self._log_with_batch_info(f"loss_aux_{name}", weighted, batch)

            # Pause positions and lengths on the duration predictor (Issue #1449)
            if pause_loss_fn is not None:
                loss_pause = pause_loss_fn(
                    x,
                    g_output.x_mask,
                    g_output.attention,
                    spec,
                    z_mask,
                    g_output.log_durations,
                ) * self.hparams.get("c_pause", 1.0)
                loss_gen_all = loss_gen_all + loss_pause
                self._log_with_batch_info("loss_pause", loss_pause, batch)
                for key, value in pause_loss_fn.last_stats.items():
                    self._log_with_batch_info(key, value, batch)

            # MB-iSTFT: sub-band STFT loss
            if o_mb is not None:
                y_mb = self.pqmf.analysis(y)  # GT subbands [B, 4, T//4]
                loss_sub_stft = self.sub_stft_loss(o_mb, y_mb) * self.hparams.c_sub_stft
                loss_gen_all = loss_gen_all + loss_sub_stft
                self._log_with_batch_info("loss_sub_stft", loss_sub_stft, batch)

            # --- Speaker Consistency Loss (SCL) ---
            # CAM++ ONNX encoder path (primary, when speaker_encoder is loaded)
            if (
                self.hparams.c_spk > 0
                and speaker_embeddings is not None
                and self.speaker_encoder is not None
            ):
                with torch.no_grad():
                    gen_embedding = self.speaker_encoder(y_hat.squeeze(1))
                loss_spk = (
                    speaker_consistency_loss(gen_embedding, speaker_embeddings.float())
                    * self.hparams.c_spk
                )
                loss_gen_all = loss_gen_all + loss_spk
                self._log_with_batch_info("loss_spk", loss_spk, batch)
            # Mel-domain SCL fallback (differentiable, no external encoder needed)
            elif (
                self.hparams.num_speakers > 1
                and self.hparams.c_spk > 0
                and self.speaker_encoder is None
            ):
                loss_spk = mel_speaker_consistency_loss(
                    y_hat,
                    y,
                    n_fft=self.hparams.filter_length,
                    n_mels=self.hparams.mel_channels,
                    hop_length=self.hparams.hop_length,
                    win_length=self.hparams.win_length,
                    sample_rate=self.hparams.sample_rate,
                    mel_fmin=self.hparams.mel_fmin,
                    mel_fmax=self.hparams.mel_fmax,
                )
                loss_gen_all = loss_gen_all + loss_spk * self.hparams.c_spk
                self._log_with_batch_info("loss_spk", loss_spk, batch)

            # --- DINO Self-Distillation Loss ---
            if (
                self.hparams.c_dino > 0
                and speaker_embeddings is not None
                and self.spk_proj_teacher is not None
            ):
                student_emb = self.model_g.spk_proj(speaker_embeddings)
                with torch.no_grad():
                    teacher_emb = self.spk_proj_teacher(speaker_embeddings)
                loss_dino = (
                    dino_loss(student_emb, teacher_emb, self.dino_center)
                    * self.hparams.c_dino
                )
                loss_gen_all = loss_gen_all + loss_dino
                self._log_with_batch_info("loss_dino", loss_dino, batch)

                # EMA update for teacher
                if self.training:
                    with torch.no_grad():
                        # spk_proj_teacher の重みは student と一緒に NaN になる
                        # 可能性があるので、student の各層の重みが有限な時のみ更新する
                        student_finite = all(
                            torch.isfinite(p.data).all()
                            for p in self.model_g.spk_proj.parameters()
                        )
                        if student_finite:
                            for p_ema, p in zip(
                                self.spk_proj_teacher.parameters(),
                                self.model_g.spk_proj.parameters(),
                                strict=True,
                            ):
                                p_ema.mul_(0.996).add_(p.data, alpha=0.004)

                        # dino_center の汚染防御: teacher_emb mean が non-finite の
                        # 場合、center を更新しない (一度 NaN 化すると以降の
                        # dino_loss が常に 0 マスクされて DINO が完全停止する)
                        batch_center = teacher_emb.mean(dim=0)
                        if torch.isfinite(batch_center).all():
                            if not torch.isfinite(self.dino_center).all():
                                # Recovery: dino_center 自身が NaN 汚染された
                                # 場合、 EMA (NaN*0.996 + x*0.004 = NaN) では
                                # 永続的に回復しない。 clean な batch_center で
                                # 再シードする。
                                self.dino_center.copy_(batch_center.float())
                                _LOGGER.warning(
                                    "dino_center had non-finite values at "
                                    "step=%d; re-seeded from clean batch_center.",
                                    self.global_step,
                                )
                            else:
                                self.dino_center.mul_(0.996).add_(
                                    batch_center.float(), alpha=0.004
                                )
                            self.dino_center.clamp_(min=-10, max=10)
                        else:
                            _LOGGER.warning(
                                "dino_center update skipped at step=%d: "
                                "teacher_emb mean has non-finite values "
                                "(NaN=%d/%d). dino_center preserved.",
                                self.global_step,
                                int(torch.isnan(batch_center).sum().item()),
                                batch_center.numel(),
                            )

            # WavLM Discriminator loss (optional, computed every N steps)
            if self.model_d_wavlm is not None and self._wavlm_due(generator=True):
                _y_d_hat_r_wlm, y_d_hat_g_wlm, fmap_r_wlm, fmap_g_wlm = (
                    self.model_d_wavlm(y, y_hat)
                )
                loss_fm_wavlm = feature_loss(fmap_r_wlm, fmap_g_wlm)
                loss_gen_wavlm, _ = generator_loss(y_d_hat_g_wlm)
                # Scale up loss to compensate for reduced frequency
                loss_wavlm = (
                    (loss_gen_wavlm + loss_fm_wavlm)
                    * self.hparams.c_wavlm
                    * self._wavlm_g_loss_scale()
                )
                loss_gen_all = loss_gen_all + loss_wavlm

                # Log WavLM losses
                self._log_with_batch_info("loss_gen_wavlm", loss_gen_wavlm, batch)
                self._log_with_batch_info("loss_fm_wavlm", loss_fm_wavlm, batch)

            # Band-split MRD, G side (optional, Issue #1446). Adversarial and
            # feature-matching terms share one coefficient, as for WavLM.
            if self.model_d_bmrd is not None:
                _y_d_r_bmrd, y_d_g_bmrd, fmap_r_bmrd, fmap_g_bmrd = self.model_d_bmrd(
                    y, y_hat
                )
                loss_gen_bmrd, _ = generator_loss(y_d_g_bmrd)
                loss_fm_bmrd = feature_loss(fmap_r_bmrd, fmap_g_bmrd)
                loss_gen_all = loss_gen_all + (
                    (loss_gen_bmrd + loss_fm_bmrd) * self.hparams.c_band_split_mrd
                )
                self._log_with_batch_info("loss_gen_bmrd", loss_gen_bmrd, batch)
                self._log_with_batch_info("loss_fm_bmrd", loss_fm_bmrd, batch)

            self._log_with_batch_info("loss_gen_all", loss_gen_all, batch)
            self._log_with_batch_info("loss_mel", loss_mel, batch)
            self._log_with_batch_info("loss_kl", loss_kl, batch)
            self._log_with_batch_info("loss_dur", loss_dur, batch)
            self._log_with_batch_info("loss_fm", loss_fm, batch)
            self._log_with_batch_info("loss_gen", loss_gen, batch)
            self._log_with_batch_info("kl_weight", kl_weight, batch)

            return loss_gen_all

    def training_step_d(self, batch: Batch):
        # From training_step_g
        y = self._y
        y_hat = self._y_hat
        # Ensure detached tensors are contiguous
        y_hat_detached = y_hat.detach().contiguous()
        y_d_hat_r, y_d_hat_g, _, _ = self.model_d(y, y_hat_detached)

        with autocast(self.device.type, enabled=False):
            # Discriminator
            loss_disc, _losses_disc_r, _losses_disc_g = discriminator_loss(
                y_d_hat_r, y_d_hat_g
            )
            loss_disc_all = loss_disc

            # WavLM Discriminator loss (optional, computed every N steps)
            if self.model_d_wavlm is not None and self._wavlm_due():
                y_d_hat_r_wlm, y_d_hat_g_wlm, _, _ = self.model_d_wavlm(
                    y, y_hat_detached
                )
                loss_disc_wavlm, _, _ = discriminator_loss(y_d_hat_r_wlm, y_d_hat_g_wlm)
                loss_disc_all = (
                    loss_disc_all
                    + loss_disc_wavlm
                    * self.hparams.c_wavlm
                    * self.hparams.wavlm_every_n_steps
                )

                # Log WavLM discriminator loss
                self._log_with_batch_info("loss_disc_wavlm", loss_disc_wavlm, batch)

            # Band-split MRD, D side (optional, Issue #1446)
            if self.model_d_bmrd is not None:
                y_d_r_bmrd, y_d_g_bmrd, _, _ = self.model_d_bmrd(y, y_hat_detached)
                loss_disc_bmrd, _, _ = discriminator_loss(y_d_r_bmrd, y_d_g_bmrd)
                loss_disc_all = (
                    loss_disc_all + loss_disc_bmrd * self.hparams.c_band_split_mrd
                )
                self._log_with_batch_info("loss_disc_bmrd", loss_disc_bmrd, batch)

            self._log_with_batch_info("loss_disc_all", loss_disc_all, batch)

            return loss_disc_all

    def validation_step(self, batch: Batch, batch_idx: int):
        # Temporarily suppress self.log to prevent training_step_g/d from
        # logging training-named metrics (loss_gen_all, loss_disc_all, etc.)
        # during validation.  We restore self.log immediately after.
        _orig_log = self.log
        self.log = lambda *_args, **_kwargs: None  # no-op
        try:
            loss_g = self.training_step_g(batch)
            loss_d = self.training_step_d(batch)
        finally:
            self.log = _orig_log

        val_loss = loss_g + loss_d
        self._log_with_batch_info("val_loss", val_loss, batch)
        return val_loss

    def on_validation_epoch_end(self):
        """Log audio samples to WandB at the end of validation epoch.

        This is called after all validation batches are processed,
        avoiding blocking the validation loop with audio generation.

        DDP safety: rank 0 performs audio generation and WandB upload inside
        the is_global_zero block, then ALL ranks sync at a barrier. Without
        the barrier, Lightning may advance ranks 1-3 to the next training step
        while rank 0 is still uploading to WandB, causing NCCL ALLREDUCE timeout.
        """
        # Only rank 0 does audio generation and WandB logging.
        # Wrapped in a block (not early return) so the barrier below runs on all ranks.
        if self.trainer.is_global_zero:
            should_log = (
                self.hparams.audio_log_epochs > 0
                and self.current_epoch % self.hparams.audio_log_epochs == 0
            )
            wandb_logger = self._get_wandb_logger() if should_log else None

            if should_log and wandb_logger is not None and WANDB_AVAILABLE:
                import json

                try:
                    wandb_audio_data = []

                    # Build language map from config once (outside loop)
                    language_map = {}
                    try:
                        config_path = self.hparams.dataset_dir / "config.json"
                        with open(config_path, encoding="utf-8") as cfg:
                            cfg_data = json.load(cfg)
                        lid_map = cfg_data.get("language_id_map", {})
                        for lang_name, lang_id in lid_map.items():
                            language_map[lang_id] = lang_name
                    except Exception:
                        pass
                    if not language_map:
                        language_map = {
                            i: f"lang_{i}"
                            for i in range(getattr(self.hparams, "num_languages", 1))
                        }

                    with torch.no_grad():  # Disable gradient computation
                        for utt_idx, test_utt in enumerate(self._test_dataset):
                            # Generate audio
                            text = test_utt.phoneme_ids.unsqueeze(0).to(self.device)
                            text_lengths = torch.LongTensor(
                                [len(test_utt.phoneme_ids)]
                            ).to(self.device)
                            scales = [0.4, 1.0, 0.5]

                            # Resolve speaker embedding for zero-shot
                            spk_emb = None
                            if (
                                self.hparams.get("use_zero_shot", True)
                                and self.hparams.num_speakers > 1
                            ):
                                if (
                                    hasattr(test_utt, "speaker_embedding")
                                    and test_utt.speaker_embedding is not None
                                ):
                                    spk_emb = test_utt.speaker_embedding.unsqueeze(
                                        0
                                    ).to(self.device)
                                else:
                                    spk_emb = torch.zeros(
                                        1,
                                        self.hparams.get("spk_embed_dim", 192),
                                        device=self.device,
                                    )

                            # language_id may be int or Tensor
                            # (Subset from random_split wraps them as LongTensor)
                            raw_lid = test_utt.language_id
                            if raw_lid is not None:
                                if isinstance(raw_lid, torch.Tensor):
                                    lid = (
                                        raw_lid.unsqueeze(0)
                                        if raw_lid.dim() == 0
                                        else raw_lid
                                    ).to(self.device)
                                else:
                                    lid = torch.LongTensor([raw_lid]).to(self.device)
                            else:
                                lid = None

                            noise_scale, length_scale, noise_scale_w = scales
                            test_audio, *_ = self.model_g.infer(
                                text,
                                text_lengths,
                                sid=None,
                                lid=lid,
                                noise_scale=noise_scale,
                                length_scale=length_scale,
                                noise_scale_w=noise_scale_w,
                                speaker_embeddings=spk_emb,
                            )
                            test_audio = test_audio.detach()
                            test_audio = test_audio * (
                                1.0 / max(0.01, abs(test_audio.max()))
                            )

                            # Convert to numpy (CPU)
                            audio_np = test_audio.squeeze().cpu().numpy()

                            # Build metadata
                            text_str = (
                                test_utt.text if test_utt.text else f"sample_{utt_idx}"
                            )
                            speaker_str = (
                                "zero-shot" if spk_emb is not None else "single"
                            )
                            lang_str = language_map.get(
                                lid.item() if lid is not None else 0, "unknown"
                            )
                            noise_scale, length_scale, noise_scale_w = scales

                            # Create WandB audio
                            caption = f"{text_str} | {speaker_str} | {lang_str} | noise={noise_scale:.3f},len={length_scale:.2f},noisew={noise_scale_w:.2f}"
                            wandb_audio = wandb.Audio(
                                audio_np,
                                sample_rate=self.hparams.sample_rate,
                                caption=caption,
                            )

                            wandb_audio_data.append(
                                [
                                    text_str,
                                    speaker_str,
                                    lang_str,
                                    self.current_epoch,
                                    self.global_step,
                                    wandb_audio,
                                ]
                            )

                            # Aggressive per-sample GPU memory cleanup
                            del test_audio, text, text_lengths, spk_emb, lid
                            if torch.cuda.is_available():
                                torch.cuda.synchronize()
                                torch.cuda.empty_cache()

                    # Log all samples as table
                    if wandb_audio_data:
                        columns = [
                            "text",
                            "speaker",
                            "language",
                            "epoch",
                            "step",
                            "audio",
                        ]
                        table = wandb.Table(columns=columns, data=wandb_audio_data)
                        wandb_logger.experiment.log(
                            {
                                f"validation_audio_samples/epoch_{self.current_epoch}": table
                            },
                            step=self.global_step,
                        )
                        _LOGGER.info(
                            f"Logged {len(wandb_audio_data)} audio samples to WandB at epoch {self.current_epoch}"
                        )

                    # Final cleanup
                    del wandb_audio_data
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                        torch.cuda.empty_cache()

                except Exception as e:
                    _LOGGER.warning(f"Failed to log audio to WandB: {e}")

        # DDP barrier: all ranks wait here so rank 0's WandB I/O completes before
        # any rank advances to the next training step.
        if self.trainer.world_size > 1:
            torch.distributed.barrier()

    def configure_optimizers(self):
        from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

        # Freeze Duration Predictor parameters if requested
        freeze_dp = bool(getattr(self.hparams, "freeze_dp", False))
        # prosody_proj sits outside ``dp.`` and keeps requires_grad=True so the
        # optimizer's parameter list (and the optimizer state in existing
        # fine-tune checkpoints, see _generator_named_params) is unchanged.
        # It is held fixed by the detach in SynthesizerTrn.forward instead:
        # no gradient, so AdamW skips it (Issue #1445).
        self.model_g.freeze_dp = freeze_dp
        if freeze_dp:
            for name, param in self.model_g.named_parameters():
                if name.startswith("dp."):
                    param.requires_grad = False
            _LOGGER.info(
                "Froze Duration Predictor parameters (--freeze-dp); "
                "prosody_proj is also kept fixed"
            )

        for handle in getattr(self, "_row_mask_handles", []):
            handle.remove()
        self._row_mask_handles = []
        scope = VitsModel._train_scope(self)
        if scope is None:
            # Collect generator parameters (exclude frozen DP params when freeze_dp)
            g_params = [p for p in self.model_g.parameters() if p.requires_grad]
            # Auxiliary heads (off by default) join the same parameter group.
            g_params += [p for _, p in VitsModel._aux_named_params(self)]
        else:
            # --train-only / --train-embedding-rows: freeze the rest; rows get
            # a gradient mask and a group without weight decay, so AdamW's
            # decoupled decay does not shrink the rows that are not trained.
            apply_requires_grad(VitsModel._all_generator_named_params(self), scope)
            g_params = []
            if scope.full:
                g_params.append({"params": [p for _, p in scope.full]})
            if scope.rows:
                for _, param, rows in scope.rows:
                    self._row_mask_handles.append(
                        param.register_hook(row_mask_hook(param.shape[0], rows))
                    )
                g_params.append(
                    {"params": [p for _, p, _ in scope.rows], "weight_decay": 0.0}
                )
            _LOGGER.info("Training scope: %s", describe_train_scope(scope))

        # Collect discriminator parameters (WavLM / band-split MRD if enabled)
        d_params = self.discriminator_parameters()

        optimizers = [
            torch.optim.AdamW(
                g_params,
                lr=self.hparams.learning_rate,
                betas=self.hparams.betas,
                eps=self.hparams.eps,
                fused=torch.cuda.is_available(),
            ),
            torch.optim.AdamW(
                d_params,
                lr=self.hparams.learning_rate,
                betas=self.hparams.betas,
                eps=self.hparams.eps,
                fused=torch.cuda.is_available(),
            ),
        ]

        # --- LR Schedule ---
        max_epochs = None
        try:
            max_epochs = self.trainer.max_epochs
        except RuntimeError:
            pass
        if not max_epochs:
            max_epochs = self.hparams.get("max_epochs", 200)
        # Support both lr_warmup_epochs (CLI arg) and warmup_epochs (legacy hparam name)
        warmup_epochs = getattr(self.hparams, "lr_warmup_epochs", None)
        if warmup_epochs is None:
            warmup_epochs = getattr(self.hparams, "warmup_epochs", 5)
        eta_min = getattr(self.hparams, "lr_min", 1e-5)

        lr_scheduler_type = getattr(self.hparams, "lr_scheduler", "cosine")

        schedulers = []
        if lr_scheduler_type == "exponential":
            lr_decay = getattr(self.hparams, "lr_decay", 0.999875)
            for opt in optimizers:
                scheduler = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=lr_decay)
                schedulers.append(scheduler)
            _LOGGER.info(
                "LR schedule: ExponentialLR (gamma=%.6f, base_lr=%.1e)",
                lr_decay,
                self.hparams.learning_rate,
            )
        else:
            # cosine (default)
            for opt in optimizers:
                if warmup_epochs > 0 and warmup_epochs < max_epochs:
                    warmup = LinearLR(opt, start_factor=0.01, total_iters=warmup_epochs)
                    cosine = CosineAnnealingLR(
                        opt, T_max=max_epochs - warmup_epochs, eta_min=eta_min
                    )
                    scheduler = SequentialLR(
                        opt,
                        schedulers=[warmup, cosine],
                        milestones=[warmup_epochs],
                    )
                else:
                    scheduler = CosineAnnealingLR(
                        opt, T_max=max_epochs, eta_min=eta_min
                    )
                schedulers.append(scheduler)
            _LOGGER.info(
                "LR schedule: %s warmup epochs + cosine annealing over %d total epochs "
                "(eta_min=%.1e, base_lr=%.1e)",
                warmup_epochs if warmup_epochs > 0 else "no",
                max_epochs,
                eta_min,
                self.hparams.learning_rate,
            )

        return optimizers, schedulers

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = parent_parser.add_argument_group("VitsModel")
        parser.add_argument("--batch-size", type=int, required=True)
        parser.add_argument("--validation-split", type=float, default=0.1)
        parser.add_argument("--num-test-examples", type=int, default=2)
        parser.add_argument(
            "--audio-log-epochs",
            type=int,
            default=1,
            help="Log audio samples to WandB every N epochs (default: 1, 0=disable)",
        )
        parser.add_argument(
            "--max-phoneme-ids",
            type=int,
            help="Exclude utterances with phoneme id lists longer than this",
        )
        parser.add_argument(
            "--validate-cache",
            action="store_true",
            default=False,
            help="At startup, load-test every cached .pt file and skip corrupted ones "
            "(slow for large datasets; use once after suspected corruption).",
        )
        parser.add_argument("--hidden-channels", type=int, default=192)
        parser.add_argument("--inter-channels", type=int, default=192)
        parser.add_argument("--filter-channels", type=int, default=768)
        parser.add_argument("--n-layers", type=int, default=6)
        parser.add_argument("--n-heads", type=int, default=2)
        parser.add_argument(
            "--gin-channels",
            type=int,
            default=0,
            help="Speaker embedding size for multi-speaker models (default: 0 for single, 768 for multi)",
        )
        parser.add_argument(
            "--prosody-dim",
            type=int,
            default=16,
            help="Dimension for prosody feature projection (A1/A2/A3). Default: 16 (enabled)",
        )
        parser.add_argument(
            "--num-workers",
            type=int,
            default=2,
            help="Number of workers for DataLoader (default: 2 for parallel data loading). "
            "Set to 0 for single-threaded loading if shared memory is limited.",
        )
        parser.add_argument(
            "--c-spk",
            type=float,
            default=1.0,
            help="Weight for mel speaker consistency loss (default: 1.0). "
            "Active only for multi-speaker models. Set to 0 to disable.",
        )
        return parent_parser
