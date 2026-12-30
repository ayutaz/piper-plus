import io
import json
import logging
import os
import pickle
import random
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import FloatTensor, LongTensor
from torch.utils.data import Dataset


_LOGGER = logging.getLogger("vits.dataset")


_NPY_MAGIC = b"\x93NUMPY"


def _load_tensor(path: Path) -> torch.Tensor:
    """Load a tensor from either numpy (.npy) or torch format.

    Neither reader runs pickled code: ``np.load`` refuses object arrays
    (``allow_pickle=False``) and ``torch.load`` reads with
    ``weights_only=True``. A .npy saved under another name is recognised by
    its magic bytes.
    """
    path = Path(path)
    if path.suffix == ".npy":
        return torch.from_numpy(np.load(str(path), allow_pickle=False))
    with open(path, "rb") as f:
        is_npy = f.read(len(_NPY_MAGIC)) == _NPY_MAGIC
    if is_npy:
        return torch.from_numpy(np.load(str(path), allow_pickle=False))
    tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(
            f"{path}: expected a saved tensor, got {type(tensor).__name__}"
        )
    return tensor


# Smallest element size a spectrogram cache can use (float16 / bfloat16).
# Used for the stat-only upper bound in ``PiperDataset.load_dataset``.
_MIN_SPEC_ITEMSIZE = 2


def _npy_shape(f) -> tuple[int, ...]:
    """Read the array shape from an open .npy file without reading the data."""
    version = np.lib.format.read_magic(f)
    if version == (1, 0):
        shape, _fortran, _dtype = np.lib.format.read_array_header_1_0(f)
    else:
        shape, _fortran, _dtype = np.lib.format.read_array_header_2_0(f)
    return tuple(shape)


class _TensorShapeUnpickler(pickle.Unpickler):
    """Unpickle the ``data.pkl`` of a ``torch.save`` zip to get a tensor shape.

    Only the globals a plain saved tensor refers to are allowed; storages are
    never loaded (``persistent_load`` returns a placeholder), so no tensor data
    is read and no arbitrary code can run.
    """

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_shape
        if module == "torch" and name.endswith("Storage"):
            return name
        if module == "collections" and name == "OrderedDict":
            return dict
        raise pickle.UnpicklingError(f"unexpected global {module}.{name}")

    def persistent_load(self, pid):
        return None


def _rebuild_tensor_shape(_storage, _offset, size, *_args, **_kwargs):
    return tuple(size)


def _torch_zip_shape(f) -> tuple[int, ...] | None:
    """Shape of a tensor saved by ``torch.save`` (zip format), or None.

    ``f`` is a path or a seekable binary file object.
    """
    with zipfile.ZipFile(f) as zf:
        pkl_names = [n for n in zf.namelist() if n.endswith("/data.pkl")]
        if len(pkl_names) != 1:
            return None
        shape = _TensorShapeUnpickler(io.BytesIO(zf.read(pkl_names[0]))).load()
    if not isinstance(shape, tuple) or not shape:
        return None
    return shape


def _spec_num_frames(path: Path) -> int:
    """Number of frames (last dim) of a cached spectrogram, read from its header.

    Supports every format ``_load_tensor`` accepts: .npy (any dtype), the
    ``torch.save`` zip format, the legacy non-zip ``torch.save`` format and a
    .npy saved under a .pt name. Only the header is read for .npy and zip
    files; the legacy torch format has no separate header, so it is loaded.
    """
    path = Path(path)
    with open(path, "rb") as f:
        is_npy = f.read(len(_NPY_MAGIC)) == _NPY_MAGIC
        f.seek(0)
        if is_npy:
            return int(_npy_shape(f)[-1])
        try:
            shape = _torch_zip_shape(f)
        except Exception:  # noqa: BLE001 - not a plain zip tensor; load it below
            shape = None
    if shape is not None:
        return int(shape[-1])
    return int(_load_tensor(path).shape[-1])


@dataclass
class Utterance:
    phoneme_ids: np.ndarray  # dtype=int16, shape=(num_phonemes,)
    audio_norm_path: Path
    audio_spec_path: Path
    speaker_id: int | None = None
    language_id: int | None = None
    text: str | None = None
    prosody_features: list[dict | None] | None = None  # A1/A2/A3 per phoneme
    speaker_embedding_path: Path | None = None
    # F0 cache written by ``preprocess --extract-f0`` on the spectrogram's
    # frame grid. None: extraction failed or was not run (F0 missing).
    f0_path: Path | None = None


@dataclass
class UtteranceTensors:
    phoneme_ids: LongTensor
    spectrogram: FloatTensor
    audio_norm: FloatTensor
    speaker_id: LongTensor | None = None
    language_id: LongTensor | None = None
    text: str | None = None
    prosody_features: LongTensor | None = None  # Shape: (num_phonemes, 3) for A1/A2/A3
    speaker_embedding: FloatTensor | None = None
    # (num_frames,), one value per spectrogram frame. None: no F0 data.
    f0: FloatTensor | None = None  # Hz; unvoiced frames hold f0_min
    voiced: FloatTensor | None = None  # 1 voiced / 0 unvoiced

    @property
    def spec_length(self) -> int:
        return self.spectrogram.size(1)


@dataclass
class Batch:
    phoneme_ids: LongTensor
    phoneme_lengths: LongTensor
    spectrograms: FloatTensor
    spectrogram_lengths: LongTensor
    audios: FloatTensor
    audio_lengths: LongTensor
    speaker_ids: LongTensor | None = None
    language_ids: LongTensor | None = None
    prosody_features: LongTensor | None = None  # Shape: (batch, max_phonemes, 3)
    speaker_embeddings: FloatTensor | None = None
    # (batch, 1, max_spec_length), on the spectrogram's frame grid; only when
    # the collate is built with ``with_f0`` (Issue #1448). ``f0_mask`` is 1
    # where F0 data exists (not padding, not an utterance without an F0
    # cache); ``vuv`` is 1 on voiced frames. Unvoiced is vuv=0 with
    # f0_mask=1, missing is f0_mask=0.
    f0: FloatTensor | None = None
    vuv: FloatTensor | None = None
    f0_mask: FloatTensor | None = None


def load_f0_cache(path: Path) -> tuple[FloatTensor, FloatTensor]:
    """Read an ``.f0.pt`` cache of ``preprocess --extract-f0``: ``(f0, voiced)``."""
    cached = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(cached, dict):
        raise ValueError(f"F0 cache {path} is not a dict with f0 / voiced")
    f0 = cached.get("f0")
    voiced = cached.get("voiced")
    if not isinstance(f0, torch.Tensor) or not isinstance(voiced, torch.Tensor):
        raise ValueError(f"F0 cache {path} has no f0 / voiced tensors")
    if f0.ndim != 1 or voiced.shape != f0.shape:
        raise ValueError(
            f"F0 cache {path} must hold 1-D f0 and voiced of the same length, "
            f"got {tuple(f0.shape)} and {tuple(voiced.shape)}"
        )
    return f0.float(), voiced.float()


class PiperDataset(Dataset):
    """
    Dataset format:

    * phoneme_ids (required)
    * audio_norm_path (required)
    * audio_spec_path (required)
    * text (optional)
    * phonemes (optional)
    * audio_path (optional)
    """

    def __init__(
        self,
        dataset_paths: list[str | Path],
        max_phoneme_ids: int | None = None,
        max_spec_length: int | None = None,
        filter_length: int = 1024,
        validate_cache: bool = False,
        load_f0: bool = False,
    ):
        self.utterances: list[Utterance] = []
        # Read the ``f0_path`` caches in __getitem__ (auxiliary F0 / V-UV
        # heads, Issue #1448). Off, F0 is never read.
        self.load_f0 = load_f0

        for dataset_path in dataset_paths:
            dataset_path = Path(dataset_path)
            _LOGGER.debug("Loading dataset: %s", dataset_path)
            self.utterances.extend(
                PiperDataset.load_dataset(
                    dataset_path,
                    max_phoneme_ids=max_phoneme_ids,
                    max_spec_length=max_spec_length,
                    filter_length=filter_length,
                )
            )

        if validate_cache:
            before = len(self.utterances)
            self.utterances = [
                utt for utt in self.utterances if self._validate_cache_files(utt)
            ]
            removed = before - len(self.utterances)
            if removed:
                _LOGGER.warning(
                    "validate_cache: removed %d corrupted/missing cache file(s) "
                    "out of %d utterances.",
                    removed,
                    before,
                )
            else:
                _LOGGER.info("validate_cache: all %d cache files are intact.", before)

    def __len__(self):
        return len(self.utterances)

    def __getitem__(self, idx) -> UtteranceTensors:
        utt = self.utterances[idx]
        audio_norm = _load_tensor(utt.audio_norm_path)
        if audio_norm.dim() == 1:
            audio_norm = audio_norm.unsqueeze(0)

        spectrogram = _load_tensor(utt.audio_spec_path)
        # Convert float16 spec to float32 (new caches are saved as float16 to save disk space)
        if spectrogram.dtype == torch.float16:
            spectrogram = spectrogram.float()

        # Convert prosody_features to tensor if available
        prosody_tensor = None
        if utt.prosody_features is not None:
            prosody_tensor = self._prosody_features_to_tensor(utt.prosody_features)

        # Load speaker embedding from .npy file if available
        speaker_embedding_tensor = None
        if utt.speaker_embedding_path is not None:
            spk_emb = np.load(utt.speaker_embedding_path, allow_pickle=False).astype(
                np.float32
            )
            if spk_emb.ndim != 1:
                raise ValueError(
                    f"speaker_embedding must be 1-D, got shape {spk_emb.shape} "
                    f"from {utt.speaker_embedding_path}"
                )
            expected_dim = getattr(self, "speaker_embedding_dim", 192)
            if spk_emb.shape[0] != expected_dim:
                raise ValueError(
                    f"speaker_embedding dim must be {expected_dim}, got {spk_emb.shape[0]} "
                    f"from {utt.speaker_embedding_path}"
                )
            speaker_embedding_tensor = torch.from_numpy(spk_emb)

        f0_tensor = None
        voiced_tensor = None
        if getattr(self, "load_f0", False) and utt.f0_path is not None:
            f0_tensor, voiced_tensor = load_f0_cache(utt.f0_path)
            # The cache is written on the spectrogram's exact frame grid.
            # Another length means one of the two was regenerated: training
            # on it would pair F0 with the wrong frames, which nothing else
            # would notice.
            if f0_tensor.numel() != spectrogram.size(-1):
                raise ValueError(
                    f"F0 cache {utt.f0_path} has {f0_tensor.numel()} frames but "
                    f"the spectrogram {utt.audio_spec_path} has "
                    f"{spectrogram.size(-1)}; re-run preprocess --extract-f0"
                )

        return UtteranceTensors(
            phoneme_ids=LongTensor(utt.phoneme_ids),
            audio_norm=audio_norm,
            spectrogram=spectrogram,
            speaker_id=(
                LongTensor([utt.speaker_id]) if utt.speaker_id is not None else None
            ),
            language_id=(
                LongTensor([utt.language_id]) if utt.language_id is not None else None
            ),
            text=utt.text,
            prosody_features=prosody_tensor,
            speaker_embedding=speaker_embedding_tensor,
            f0=f0_tensor,
            voiced=voiced_tensor,
        )

    @staticmethod
    def _validate_cache_files(utt: Utterance) -> bool:
        """Check that both cached audio files exist on disk."""
        if not utt.audio_norm_path.exists():
            _LOGGER.debug("Missing audio_norm: %s", utt.audio_norm_path)
            return False
        if not utt.audio_spec_path.exists():
            _LOGGER.debug("Missing audio_spec: %s", utt.audio_spec_path)
            return False
        return True

    @staticmethod
    def _prosody_features_to_tensor(
        prosody_features: list[dict | None],
    ) -> LongTensor:
        """Convert prosody features (list of dicts) to tensor.

        Args:
            prosody_features: List of {"a1": int, "a2": int, "a3": int} or None

        Returns:
            LongTensor of shape (num_phonemes, 3) where:
            - [:, 0] = A1 values (accent nucleus relative position)
            - [:, 1] = A2 values (mora position in phrase, 1-based)
            - [:, 2] = A3 values (total morae in phrase)
            - Special tokens (None) are encoded as (0, 0, 0)
        """
        result = []
        for feat in prosody_features:
            if feat is not None:
                result.append([feat["a1"], feat["a2"], feat["a3"]])
            else:
                # Special tokens (^, $, ?, _, #, [, ]) have no prosody info
                result.append([0, 0, 0])
        return LongTensor(result)

    @staticmethod
    def load_dataset(
        dataset_path: Path,
        max_phoneme_ids: int | None = None,
        max_spec_length: int | None = None,
        filter_length: int = 1024,
    ) -> Iterable[Utterance]:
        num_skipped_phoneme = 0
        num_skipped_spec = 0

        # Spec caches are [filter_length // 2 + 1, T]. They are written as
        # float16 (norm_audio, prepare_multilingual_dataset) but older caches
        # and external tools may use float32, so the frame count is read from
        # the file header rather than guessed from the size (#1035).
        #
        # Fast path: the file is at least channels * T * itemsize bytes, so
        # size // (channels * smallest itemsize) is an upper bound on T. When
        # that bound already fits, the header is not read and the cost stays
        # one stat call per utterance.
        spec_channels = filter_length // 2 + 1
        min_bytes_per_frame = spec_channels * _MIN_SPEC_ITEMSIZE

        dataset_dir = dataset_path.parent

        with open(dataset_path, encoding="utf-8") as dataset_file:
            for line_idx, line in enumerate(dataset_file):
                line = line.strip()
                if not line:
                    continue

                try:
                    utt = PiperDataset.load_utterance(line, dataset_dir)
                    if (max_phoneme_ids is not None) and (
                        len(utt.phoneme_ids) > max_phoneme_ids
                    ):
                        num_skipped_phoneme += 1
                        continue

                    # Filter by spectrogram length (frames = last dim).
                    if max_spec_length is not None:
                        file_size = os.path.getsize(utt.audio_spec_path)
                        if (file_size // min_bytes_per_frame > max_spec_length) and (
                            _spec_num_frames(utt.audio_spec_path) > max_spec_length
                        ):
                            num_skipped_spec += 1
                            continue

                    yield utt
                except Exception:
                    _LOGGER.exception(
                        "Error on line %s of %s: %s",
                        line_idx + 1,
                        dataset_path,
                        line,
                    )

        if num_skipped_phoneme > 0:
            _LOGGER.warning(
                "Skipped %s utterance(s) exceeding max_phoneme_ids", num_skipped_phoneme
            )
        if num_skipped_spec > 0:
            _LOGGER.warning(
                "Excluded %s utterance(s) of %s longer than max_spec_length=%s frames",
                num_skipped_spec,
                dataset_path,
                max_spec_length,
            )

    @staticmethod
    def load_utterance(line: str, dataset_dir: Path | None = None) -> Utterance:
        utt_dict = json.loads(line)

        def _resolve(p: str) -> Path:
            """Resolve a path: if relative and dataset_dir given, prepend it."""
            path = Path(p)
            if not path.is_absolute() and dataset_dir is not None:
                return dataset_dir / path
            return path

        spk_emb_path = utt_dict.get("speaker_embedding_path")
        f0_path = utt_dict.get("f0_path")
        return Utterance(
            phoneme_ids=utt_dict["phoneme_ids"],
            audio_norm_path=_resolve(utt_dict["audio_norm_path"]),
            audio_spec_path=_resolve(utt_dict["audio_spec_path"]),
            speaker_id=utt_dict.get("speaker_id"),
            language_id=utt_dict.get("language_id"),
            text=utt_dict.get("text"),
            prosody_features=utt_dict.get("prosody_features"),
            speaker_embedding_path=_resolve(spk_emb_path) if spk_emb_path else None,
            f0_path=_resolve(f0_path) if f0_path else None,
        )


class UtteranceCollate:
    def __init__(
        self,
        is_multispeaker: bool,
        segment_size: int,
        is_multilanguage: bool = False,
        with_f0: bool = False,
    ):
        self.is_multispeaker = is_multispeaker
        self.is_multilanguage = is_multilanguage
        self.segment_size = segment_size
        # Pad F0 / voicing onto the spectrogram grid (Issue #1448). Always
        # builds the tensors, so a batch without any F0 still has a mask
        # (all zero) and the loss graph stays the same on every rank.
        self.with_f0 = with_f0

    def __call__(self, utterances: Sequence[UtteranceTensors]) -> Batch:
        num_utterances = len(utterances)
        assert num_utterances > 0, "No utterances"

        max_phonemes_length = 0
        max_spec_length = 0
        max_audio_length = 0

        num_mels = 0
        has_prosody = False
        has_speaker_embedding = False

        # Determine lengths
        for _utt_idx, utt in enumerate(utterances):
            assert utt.spectrogram is not None
            assert utt.audio_norm is not None

            phoneme_length = utt.phoneme_ids.size(0)
            spec_length = utt.spectrogram.size(1)
            audio_length = utt.audio_norm.size(1)

            max_phonemes_length = max(max_phonemes_length, phoneme_length)
            max_spec_length = max(max_spec_length, spec_length)
            max_audio_length = max(max_audio_length, audio_length)

            num_mels = utt.spectrogram.size(0)
            if self.is_multispeaker:
                assert utt.speaker_id is not None, "Missing speaker id"

            if utt.prosody_features is not None:
                has_prosody = True

            if utt.speaker_embedding is not None:
                has_speaker_embedding = True

        # Audio cannot be smaller than segment size (8192)
        max_audio_length = max(max_audio_length, self.segment_size)

        # Create padded tensors
        phonemes_padded = LongTensor(num_utterances, max_phonemes_length)
        spec_padded = FloatTensor(num_utterances, num_mels, max_spec_length)
        audio_padded = FloatTensor(num_utterances, 1, max_audio_length)

        phonemes_padded.zero_()
        spec_padded.zero_()
        audio_padded.zero_()

        phoneme_lengths = LongTensor(num_utterances)
        spec_lengths = LongTensor(num_utterances)
        audio_lengths = LongTensor(num_utterances)

        speaker_ids: LongTensor | None = None
        if self.is_multispeaker:
            speaker_ids = LongTensor(num_utterances)

        language_ids: LongTensor | None = None
        if self.is_multilanguage:
            language_ids = LongTensor(num_utterances).zero_()

        # Create prosody tensor if any utterance has prosody features
        prosody_padded: LongTensor | None = None
        if has_prosody:
            prosody_padded = LongTensor(num_utterances, max_phonemes_length, 3)
            prosody_padded.zero_()

        f0_padded: FloatTensor | None = None
        vuv_padded: FloatTensor | None = None
        f0_mask: FloatTensor | None = None
        if self.with_f0:
            f0_padded = FloatTensor(num_utterances, 1, max_spec_length).zero_()
            vuv_padded = FloatTensor(num_utterances, 1, max_spec_length).zero_()
            f0_mask = FloatTensor(num_utterances, 1, max_spec_length).zero_()

        # Sort by decreasing spectrogram length
        sorted_utterances = sorted(
            utterances, key=lambda u: u.spectrogram.size(1), reverse=True
        )
        for utt_idx, utt in enumerate(sorted_utterances):
            phoneme_length = utt.phoneme_ids.size(0)
            spec_length = utt.spectrogram.size(1)
            audio_length = utt.audio_norm.size(1)

            phonemes_padded[utt_idx, :phoneme_length] = utt.phoneme_ids
            phoneme_lengths[utt_idx] = phoneme_length

            spec_padded[utt_idx, :, :spec_length] = utt.spectrogram
            spec_lengths[utt_idx] = spec_length

            audio_padded[utt_idx, :, :audio_length] = utt.audio_norm
            audio_lengths[utt_idx] = audio_length

            if self.is_multispeaker and utt.speaker_id is not None:
                assert speaker_ids is not None
                speaker_ids[utt_idx] = utt.speaker_id

            if utt.language_id is not None and language_ids is not None:
                language_ids[utt_idx] = utt.language_id

            if prosody_padded is not None and utt.prosody_features is not None:
                # prosody_features の長さが phoneme_length と異なる場合に対応
                prosody_length = min(len(utt.prosody_features), phoneme_length)
                if prosody_length > 0:
                    prosody_padded[utt_idx, :prosody_length, :] = utt.prosody_features[
                        :prosody_length
                    ]

            if f0_mask is not None and utt.f0 is not None:
                if utt.f0.numel() != spec_length or utt.voiced is None:
                    raise ValueError(
                        f"F0 has {utt.f0.numel()} frames, spectrogram {spec_length}"
                    )
                f0_padded[utt_idx, 0, :spec_length] = utt.f0
                vuv_padded[utt_idx, 0, :spec_length] = utt.voiced
                f0_mask[utt_idx, 0, :spec_length] = 1.0

        # Stack speaker embeddings (固定長のためパディング不要)
        speaker_embeddings: FloatTensor | None = None
        if has_speaker_embedding:
            emb_list = []
            for utt in sorted_utterances:
                if utt.speaker_embedding is not None:
                    emb_list.append(utt.speaker_embedding)
                else:
                    # Fallback: zero embedding if some utterances don't have it
                    emb_dim = next(
                        u.speaker_embedding.size(-1)
                        for u in sorted_utterances
                        if u.speaker_embedding is not None
                    )
                    emb_list.append(torch.zeros(emb_dim))
            speaker_embeddings = torch.stack(emb_list)

        return Batch(
            phoneme_ids=phonemes_padded,
            phoneme_lengths=phoneme_lengths,
            spectrograms=spec_padded,
            spectrogram_lengths=spec_lengths,
            audios=audio_padded,
            audio_lengths=audio_lengths,
            speaker_ids=speaker_ids,
            language_ids=language_ids,
            prosody_features=prosody_padded,
            speaker_embeddings=speaker_embeddings,
            f0=f0_padded,
            vuv=vuv_padded,
            f0_mask=f0_mask,
        )


class SpeakerBalancedBatchSampler:
    """
    各バッチに同一話者のサンプルが複数含まれるようにするサンプラー

    20話者モデルでDuration Predictor (SDP) が崩壊する問題の解決策として実装。
    従来のランダムサンプリングでは、バッチ内の同一話者サンプル数が少なく
    (20話者の場合約1.6件/バッチ)、SDPが話者埋め込みを安定して学習できない。

    このサンプラーは各バッチに同一話者からsamples_per_speaker個のサンプルを
    含めることで、SDPの学習を安定化させる。

    language_group_balance の動作:
        - True: 言語グループを均等にバランスする（強制有効化）
        - False: バランスしない（強制無効化）
        - None (デフォルト): 自動判定。言語間の話者数比が 3:1 以上の場合に自動有効化。
        EN 話者数 >> JA 話者数の場合に JA 音質が劣化するのを防ぐ。
        例: 20 JA話者 + 310 EN話者 → 各バッチで JA 5話者 + EN 5話者 を保証

    言語グループ均等の枠:
        samples_per_speaker 以上の発話を持つ話者がいる言語は、どれもエポックに入る。
        各バッチで言語ごとに speakers_per_batch // 言語数 の枠を持ち、余りの枠
        (speakers_per_batch < 言語数なら全部の枠) はバッチごとに言語を回して配る。
        回す順はエポックを seed にした乱数で混ぜるので、1 エポックで各言語が
        バッチに入れる話者の延べ数の差は 1 以内。使える話者が均等な取り分より
        少ない言語は、その全員を毎バッチに入れ、残りの枠をほかの言語で分ける。
        使える話者がいない言語は枠を持たない (警告を出す)。

    エポックの長さ:
        別々の話者を speakers_per_batch 人 (言語グループ均等なら言語ごとの枠の数) ずつ
        入れて作れるバッチの最大数。言語グループ均等なら、言語ごとの枠の延べ数を
        別々の話者で埋められる数のうち一番小さい言語で決まる。発話数が偏っていても
        おおむね「使える発話を 1 回ずつ」で、発話の少ない話者が 1 人いてもエポックは
        短くならない。入り切らない話者はエポックごとに別の部分集合を使う。
        samples_per_speaker 未満の発話しか無い話者は使わない。__len__ と __iter__ の
        バッチ数は一致する (Lightning は __len__ の数でエポックを打ち切るため)。

    DDP (Distributed Data Parallel) 対応:
    - torch.distributedが初期化されている場合、各GPUが異なるバッチを取得
    - 全GPUで同じseedを使用してバッチ生成順序を揃え、
      rank番目のバッチのみを各GPUが取得

    Args:
        dataset: PiperDataset (utterancesリストを持つ) または torch.utils.data.Subset
        batch_size: バッチサイズ
        samples_per_speaker: 各話者からのサンプル数 (デフォルト: 4)
        drop_last: 最後の不完全バッチを捨てるか (デフォルト: True)
        language_group_balance: 言語グループを均等にバランスするか (デフォルト: None=自動判定)

    Example:
        batch_size=32, samples_per_speaker=4 の場合:
        → 8話者 × 4サンプル = 32サンプル/バッチ

        language_group_balance=True の場合:
        → JA 4話者 × 4サンプル + EN 4話者 × 4サンプル = 32サンプル/バッチ
    """

    def __init__(
        self,
        dataset,
        batch_size: int,
        samples_per_speaker: int = 4,
        drop_last: bool = True,
        language_group_balance: bool | None = None,
    ):
        # 話者ごとにインデックスをグループ化
        # Subsetの場合は元のデータセットのutterancesを参照
        self.speaker_to_indices: dict[int, list[int]] = defaultdict(list)
        speaker_to_language: dict[int, int] = {}

        # datasetがSubsetの場合の対応
        if hasattr(dataset, "indices") and hasattr(dataset, "dataset"):
            # torch.utils.data.Subset
            original_dataset = dataset.dataset
            indices = dataset.indices
            for subset_idx, original_idx in enumerate(indices):
                utt = original_dataset.utterances[original_idx]
                speaker_id = utt.speaker_id if utt.speaker_id is not None else 0
                self.speaker_to_indices[speaker_id].append(subset_idx)
                if speaker_id not in speaker_to_language:
                    speaker_to_language[speaker_id] = (
                        utt.language_id if utt.language_id is not None else 0
                    )
        else:
            # PiperDataset または utterances属性を持つデータセット
            for idx, utt in enumerate(dataset.utterances):
                speaker_id = utt.speaker_id if utt.speaker_id is not None else 0
                self.speaker_to_indices[speaker_id].append(idx)
                if speaker_id not in speaker_to_language:
                    speaker_to_language[speaker_id] = (
                        utt.language_id if utt.language_id is not None else 0
                    )

        self.speakers = list(self.speaker_to_indices.keys())
        self.batch_size = batch_size
        self.samples_per_speaker = samples_per_speaker
        # 話者数が少ない場合は実際の話者数を使用
        calculated_speakers_per_batch = batch_size // samples_per_speaker
        self.speakers_per_batch = min(calculated_speakers_per_batch, len(self.speakers))
        # 実際のバッチサイズを調整
        self.effective_batch_size = self.speakers_per_batch * samples_per_speaker
        self.drop_last = drop_last

        # 自動判定: language_group_balance が None の場合
        if language_group_balance is None:
            lang_speaker_counts = Counter(speaker_to_language.values())
            if len(lang_speaker_counts) >= 2:
                majority = max(lang_speaker_counts.values())
                minority = min(lang_speaker_counts.values())
                ratio = majority / minority if minority > 0 else float("inf")
                if ratio >= 3.0:
                    language_group_balance = True
                    _LOGGER.info(
                        "Auto-enabled language-balanced sampling "
                        "(speaker ratio %.1f:1, threshold 3.0)",
                        ratio,
                    )
                else:
                    language_group_balance = False
            else:
                language_group_balance = False

        self.language_group_balance = language_group_balance

        # 言語グループ均等サンプリングの準備
        self.lang_groups: dict[int, list[int]] = defaultdict(list)
        # lang_slots: 各バッチで言語が必ず持つ枠の数 (使える話者のいる言語だけ)。
        # rotating_langs の言語は、これに加えて extra_slots 個の余りの枠を
        # バッチごとに回して受け取る
        self.lang_slots: dict[int, int] = {}
        self.rotating_langs: list[int] = []
        self.extra_slots = 0
        if language_group_balance:
            for spk_id in self.speakers:
                lang = speaker_to_language.get(spk_id, 0)
                self.lang_groups[lang].append(spk_id)
            self._plan_language_slots()

        # DDP対応: rank と world_size を取得
        if torch.distributed.is_initialized():
            self.rank = torch.distributed.get_rank()
            self.world_size = torch.distributed.get_world_size()
        else:
            self.rank = 0
            self.world_size = 1

        self.epoch = 0  # エポックごとにシャッフルを変えるため

        # バリデーション
        if self.speakers_per_batch <= 0:
            raise ValueError(
                f"batch_size ({batch_size}) must be >= samples_per_speaker ({samples_per_speaker})"
            )

        if len(self.speakers) < calculated_speakers_per_batch:
            _LOGGER.warning(
                "Number of speakers (%d) is less than requested speakers_per_batch (%d). "
                "Using %d speakers per batch (effective batch_size=%d).",
                len(self.speakers),
                calculated_speakers_per_batch,
                self.speakers_per_batch,
                self.effective_batch_size,
            )

        # 1 エポックのバッチ数。__len__ と __iter__ が同じ値を使う
        if language_group_balance:
            self._total_batches = self._max_language_batches()
            self._log_language_slots()
        else:
            self._total_batches = self._max_batches(
                [
                    len(self.speaker_to_indices[spk]) // samples_per_speaker
                    for spk in self.speakers
                ],
                self.speakers_per_batch,
            )
        too_few = [
            spk
            for spk, indices in self.speaker_to_indices.items()
            if len(indices) < samples_per_speaker
        ]
        if too_few:
            _LOGGER.warning(
                "%d speaker(s) have fewer than samples_per_speaker (%d) training "
                "utterances and are never sampled: %s",
                len(too_few),
                samples_per_speaker,
                sorted(too_few)[:20],
            )
        if self._total_batches == 0:
            _LOGGER.warning(
                "SpeakerBalancedBatchSampler cannot build a single batch of %d "
                "distinct speakers x %d utterances from this dataset.",
                self.speakers_per_batch,
                samples_per_speaker,
            )

    def set_epoch(self, epoch: int):
        """エポック番号を設定（DDP時のシャッフル制御用）"""
        self.epoch = epoch

    def _chunk_counts(self, speakers: list[int]) -> list[int]:
        """話者ごとの「samples_per_speaker 個の組」の数。"""
        return [
            len(self.speaker_to_indices[spk]) // self.samples_per_speaker
            for spk in speakers
        ]

    def _plan_language_slots(self) -> None:
        """言語ごとの枠 (lang_slots / rotating_langs / extra_slots) を決める。

        使える話者 (samples_per_speaker 以上の発話を持つ話者) のいる言語に
        speakers_per_batch を均等に分ける。使える話者が均等な取り分に満たない
        言語は全員を毎バッチの枠にし、残りをほかの言語で分け直す。
        """
        usable = {
            lang: sum(1 for c in self._chunk_counts(spks) if c > 0)
            for lang, spks in self.lang_groups.items()
        }
        for lang in sorted(lang for lang, n in usable.items() if n == 0):
            _LOGGER.warning(
                "Language-balanced sampling: language %d has no speaker with at "
                "least samples_per_speaker (%d) training utterances; it gets no "
                "slots and never appears in a batch",
                lang,
                self.samples_per_speaker,
            )
        rotating = sorted(lang for lang, n in usable.items() if n > 0)
        left = self.speakers_per_batch
        while rotating:
            share = -(-left // len(rotating))  # 1 バッチで取りうる最大の枠
            small = [lang for lang in rotating if usable[lang] < share]
            if not small:
                break
            for lang in small:
                self.lang_slots[lang] = usable[lang]
                left -= usable[lang]
                rotating.remove(lang)
                _LOGGER.warning(
                    "Language-balanced sampling: language %d has only %d usable "
                    "speaker(s), fewer than its equal share of the %d speakers per "
                    "batch; all of them go into every batch",
                    lang,
                    usable[lang],
                    self.speakers_per_batch,
                )
        self.rotating_langs = rotating
        if rotating:
            base, self.extra_slots = divmod(left, len(rotating))
            for lang in rotating:
                self.lang_slots[lang] = base
            self._unfilled_slots = 0
        else:
            self._unfilled_slots = left
        self.lang_slots = dict(sorted(self.lang_slots.items()))

    def _lang_extras(self, num_batches: int) -> int:
        """回す言語 1 つが num_batches バッチで受け取る余りの枠の最大数。"""
        if not self.rotating_langs:
            return 0
        return -(-num_batches * self.extra_slots // len(self.rotating_langs))

    def _max_language_batches(self) -> int:
        """言語グループ均等で作れるバッチの最大数。

        言語 l の t バッチ分の枠の延べ数は ``lang_slots[l] * t`` に、回す言語なら
        余りの枠 (最大 ``_lang_extras(t)``) を足した数。1 人は 1 バッチに 1 回
        までなので、延べ数を別々の話者で埋められるのは
        ``sum(min(組の数, t)) >= 延べ数`` のときで、そのときに限る
        (余りの枠のあるバッチと無いバッチがあっても、無いバッチを空の話者で
        埋めれば ``_max_batches`` と同じ条件になる)。t について単調なので
        二分探索する。
        """
        if self._unfilled_slots > 0 or not self.lang_slots:
            return 0
        chunks = {
            lang: np.asarray(self._chunk_counts(self.lang_groups[lang]), dtype=np.int64)
            for lang in self.lang_slots
        }

        def feasible(t: int) -> bool:
            for lang, slots in self.lang_slots.items():
                need = slots * t
                if lang in self.rotating_langs:
                    need += self._lang_extras(t)
                if int(np.minimum(chunks[lang], t).sum()) < need:
                    return False
            return True

        lo = 0
        hi = sum(int(c.sum()) for c in chunks.values()) // self.speakers_per_batch
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if feasible(mid):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _log_language_slots(self) -> None:
        t = self._total_batches
        per_epoch = {}
        for lang, slots in self.lang_slots.items():
            low = high = slots * t
            if lang in self.rotating_langs and self.extra_slots:
                low += t * self.extra_slots // len(self.rotating_langs)
                high += self._lang_extras(t)
            per_epoch[lang] = str(low) if low == high else f"{low}-{high}"
        lang_counts = {
            lang: len(spks) for lang, spks in sorted(self.lang_groups.items())
        }
        _LOGGER.info(
            "Language group balance enabled: speakers=%s, slots per batch=%s "
            "+ %d extra slot(s) rotated over languages %s; %d batches, "
            "speakers per epoch=%s (x %d utterances each)",
            lang_counts,
            self.lang_slots,
            self.extra_slots,
            self.rotating_langs,
            t,
            per_epoch,
            self.samples_per_speaker,
        )

    @staticmethod
    def _max_batches(chunk_counts: list[int], slots: int) -> int:
        """各バッチに別々の話者を ``slots`` 人ずつ入れて作れるバッチの最大数。

        ``chunk_counts`` は話者ごとの「samples_per_speaker 個の組」の数。
        1 人は 1 バッチに 1 回までなので、t バッチ作れるのは
        ``sum(min(c, t)) >= t * slots`` のときで、そのときに限る
        (十分なことは ``_group_schedule`` の割り当てが示す)。
        """
        lo, hi = 0, sum(chunk_counts) // slots
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if sum(min(c, mid) for c in chunk_counts) >= mid * slots:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _group_schedule(
        self,
        group_speakers: list[int],
        slots: int,
        num_batches: int,
        rng: np.random.Generator,
        extras: int = 0,
    ) -> list[list[int]]:
        """1 グループの話者を ``num_batches`` 個のバッチに割り当てる。

        各バッチに別々の話者が ``slots`` 人。``extras`` > 0 なら、そのうち
        ``extras`` 個のバッチは ``slots + 1`` 人 (戻り値の先頭 ``extras`` 個)。
        話者 s の参加回数は ``min(組の数, num_batches)`` を上限に、合計が枠の数
        ちょうどになるまでランダムに減らす (発話の多い話者はエポックごとに別の
        部分集合を使う)。残りのバッチ数と残りの参加回数が等しい話者を必ず入れ、
        残りの枠は残りの参加回数に比例した重みで選ぶので、途中で行き詰まらない。
        ``extras`` > 0 のときは、枠が ``slots`` のバッチに 1 回ずつ入る空の話者を
        足して全バッチ ``slots + 1`` 人として割り当て、あとで空の話者を除く。
        """
        speakers = np.asarray(group_speakers, dtype=np.int64)
        chunk_counts = np.asarray(self._chunk_counts(group_speakers), dtype=np.int64)
        remaining = np.minimum(chunk_counts, num_batches)
        excess = int(remaining.sum()) - num_batches * slots - extras
        if excess > 0:
            pool = np.repeat(np.arange(speakers.size), remaining)
            drop = rng.choice(pool.size, size=excess, replace=False)
            np.subtract.at(remaining, pool[drop], 1)
        dummy = -1
        if extras > 0:
            dummy = speakers.size
            remaining = np.append(remaining, num_batches - extras)
            slots += 1

        schedule = []
        for left in range(num_batches, 0, -1):
            forced = np.flatnonzero(remaining == left)
            need = slots - forced.size
            if need > 0:
                others = np.flatnonzero((remaining > 0) & (remaining < left))
                # 重み付きの非復元抽出 (Efraimidis-Spirakis)
                keys = np.log(1.0 - rng.random(others.size)) / remaining[others]
                chosen = others[np.argpartition(-keys, need - 1)[:need]]
                picked = np.concatenate([forced, chosen])
            else:
                picked = forced
            remaining[picked] -= 1
            picked = rng.permutation(picked)
            schedule.append(speakers[picked[picked != dummy]].tolist())
        if extras > 0:
            # 枠が slots + 1 (空の話者が入らなかった) のバッチを先頭に
            schedule.sort(key=len, reverse=True)
        return schedule

    def _language_batches(self, np_rng: np.random.Generator) -> list[list[int]]:
        """言語グループ均等で、バッチごとの話者のリストを作る。"""
        num_batches = self._total_batches
        # 余りの枠: 言語の順をエポックごとに混ぜ、バッチごとに順に回す
        order = np_rng.permutation(len(self.rotating_langs))
        extra_batches: dict[int, set[int]] = defaultdict(set)
        n_rot = len(self.rotating_langs)
        for batch_idx in range(num_batches):
            for j in range(self.extra_slots):
                pos = (batch_idx * self.extra_slots + j) % n_rot
                extra_batches[self.rotating_langs[order[pos]]].add(batch_idx)

        batches: list[list[int]] = [[] for _ in range(num_batches)]
        for lang, slots in self.lang_slots.items():
            extra_set = extra_batches.get(lang, set())
            schedule = self._group_schedule(
                self.lang_groups[lang], slots, num_batches, np_rng, len(extra_set)
            )
            extra_rows = iter(schedule[: len(extra_set)])
            base_rows = iter(schedule[len(extra_set) :])
            for batch_idx in range(num_batches):
                row = next(extra_rows) if batch_idx in extra_set else next(base_rows)
                batches[batch_idx].extend(row)
        return batches

    def __iter__(self):
        # DDP対応: エポックに基づいた固定シードを使用して全GPUで同じバッチ順序を生成
        # 各GPUは rank 番目のバッチのみを取得
        rng = random.Random(self.epoch)
        np_rng = np.random.default_rng(self.epoch)

        # 各話者のインデックスをシャッフル
        speaker_indices = {
            spk: rng.sample(indices, len(indices))
            for spk, indices in self.speaker_to_indices.items()
        }
        speaker_pointers = dict.fromkeys(self.speakers, 0)

        # 言語ごと (または全話者) に同じ数のバッチへ話者を割り当て、
        # バッチ番号ごとにつなぐ。数は __len__ と同じ self._total_batches
        if self.language_group_balance:
            speaker_batches = self._language_batches(np_rng)
        else:
            speaker_batches = self._group_schedule(
                self.speakers, self.speakers_per_batch, self._total_batches, np_rng
            )
        all_batches = []
        for batch_speakers in speaker_batches:
            batch = []
            for spk in batch_speakers:
                start = speaker_pointers[spk]
                end = start + self.samples_per_speaker
                batch.extend(speaker_indices[spk][start:end])
                speaker_pointers[spk] = end
            all_batches.append(batch)
        rng.shuffle(all_batches)

        # DDP: world_size の倍数に切り詰めて全 rank が同じバッチ数を受け取る
        usable = (len(all_batches) // self.world_size) * self.world_size
        for batch_idx in range(usable):
            if batch_idx % self.world_size == self.rank:
                yield all_batches[batch_idx]

    def __len__(self) -> int:
        # PyTorch Lightning は len(DataLoader) (= この値) のバッチで 1 エポックを
        # 打ち切るので、__iter__ が出す数と一致させる。DDP: 各GPUが担当する数
        return self._total_batches // self.world_size
