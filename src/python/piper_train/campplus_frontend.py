"""The 16 kHz resample of every CAM++ speaker-embedding input (Issue #1522).

The zs-v1 CAM++ encoder takes Kaldi fbank features of 16 kHz audio. The
runtimes (Rust ``kaldi_fbank::resample_kaiser_best``, Go
``ResampleKaiserBest``, C# ``KaldiFbank.ResampleKaiserBest``, WASM
``resampleKaiserBest``) and the HF Space resample with torchaudio's
"kaiser_best" sinc filter, and test/fixtures/zs_campplus_golden.json holds
their embeddings to it. Every Python path that makes a CAM++ input uses the
same filter from here: ``extract_speaker_embedding`` (``preprocess_audio``
for ``infer_onnx --reference-audio``, and the training extraction from the
preprocessed ``.pt`` tensors), the SCL encoder in ``vits/lightning.py``,
``scripts/public_base_runtime.py`` and ``test/generate_zs_campplus_golden.py``.

This module imports only the standard library, so the two scripts load it by
path (``importlib``) in environments without piper_train or torch installed.
"""

from __future__ import annotations

from types import MappingProxyType


CAMPPLUS_SAMPLE_RATE = 16000

#: ``torchaudio.functional.resample`` / ``torchaudio.transforms.Resample``
#: keyword arguments of librosa's "kaiser_best" preset.
KAISER_BEST = MappingProxyType(
    {
        "lowpass_filter_width": 64,
        "rolloff": 0.9475937167399596,
        "resampling_method": "sinc_interp_kaiser",
        "beta": 14.769656459379492,
    }
)
