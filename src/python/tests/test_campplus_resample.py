"""Every Python CAM++ input is resampled to 16 kHz with kaiser_best (Issue #1522).

The runtimes (Rust ``kaldi_fbank::resample_kaiser_best``, Go
``ResampleKaiserBest``, C# ``KaldiFbank.ResampleKaiserBest``, WASM
``resampleKaiserBest``) and the HF Space resample the reference audio with
torchaudio's "kaiser_best" sinc filter, and their parity tests hold the
embeddings of test/fixtures/zs_campplus_golden.json at cosine 0.9999. The
Python paths used other filters: ``preprocess_audio`` (``infer_onnx
--reference-audio``) soxr HQ, and the training extraction (``.pt`` ->
``_load_audio_from_pt`` / ``_FbankDataset``) and the SCL encoder the
torchaudio default (hann, width 6, rolloff 0.99).

These tests go through the production entry points with the golden inputs:

* the 16 kHz features each entry point hands to CAM++ are compared with
  features from an explicit kaiser_best resample (always runs: no model);
* with the pinned campplus.onnx (``PIPER_PLUS_CAMPPLUS_ONNX``, set by
  .github/actions/fetch-campplus), the embeddings are compared with the
  golden fixture at cosine 0.9999, as the four runtimes do.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest


torch = pytest.importorskip("torch")
torchaudio = pytest.importorskip("torchaudio")
sf = pytest.importorskip("soundfile")
pytest.importorskip("onnxruntime")

from piper_train import extract_speaker_embedding as ese  # noqa: E402


pytestmark = [pytest.mark.unit, pytest.mark.training]

REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = REPO_ROOT / "test" / "fixtures" / "zs_campplus_golden.json"
GENERATOR = REPO_ROOT / "test" / "generate_zs_campplus_golden.py"
COSINE_FLOOR = 0.9999

# The filter the runtimes implement, written out here rather than read from
# piper_train so that the comparison does not depend on the constant under
# test: src/rust/piper-core/src/kaldi_fbank.rs (module docs) and the
# generator of the golden fixture.
REFERENCE_KAISER_BEST = {
    "lowpass_filter_width": 64,
    "rolloff": 0.9475937167399596,
    "resampling_method": "sinc_interp_kaiser",
    "beta": 14.769656459379492,
}

# A soxr HQ / hann-width-6 resample moves the fbank of these inputs by more
# than 0.01 in the top mel bins; two implementations of the same kaiser_best
# filter agree to float32 rounding.
FBANK_ATOL = 1e-4


def _load_generator():
    spec = importlib.util.spec_from_file_location("_zs_campplus_golden", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("_zs_campplus_golden", module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def golden() -> dict:
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def generator():
    return _load_generator()


def _signal(generator, case: dict) -> np.ndarray:
    return generator.voiced_signal(
        case["sample_rate"],
        case["seconds"],
        case["f0"],
        case["vibrato_hz"],
        case["vibrato_depth_hz"],
    )


def _reference_fbank(audio: np.ndarray, rate: int) -> np.ndarray:
    waveform = torch.from_numpy(audio)
    if rate != 16000:
        waveform = torchaudio.functional.resample(
            waveform, rate, 16000, **REFERENCE_KAISER_BEST
        )
    features = torchaudio.compliance.kaldi.fbank(
        waveform.unsqueeze(0),
        sample_frequency=16000,
        num_mel_bins=80,
        frame_length=25,
        frame_shift=10,
        dither=0.0,
    )
    return (features - features.mean(dim=0, keepdim=True)).numpy()


def _write_float_wav(path: Path, audio: np.ndarray, rate: int) -> Path:
    sf.write(str(path), audio, rate, subtype="FLOAT")
    return path


def _save_pt(path: Path, audio: np.ndarray) -> Path:
    torch.save(torch.from_numpy(audio), path)
    return path


def _assert_same_fbank(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    assert actual.shape == expected.shape, f"{label}: {actual.shape}"
    diff = float(np.max(np.abs(actual - expected)))
    assert diff < FBANK_ATOL, f"{label}: max |fbank diff| {diff:.6f} (not kaiser_best)"


def _case_ids(golden_cases):
    return [c["name"] for c in golden_cases]


_CASES = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"]


def test_constant_is_the_runtime_kaiser_best():
    from piper_train.campplus_frontend import CAMPPLUS_SAMPLE_RATE, KAISER_BEST

    assert CAMPPLUS_SAMPLE_RATE == 16000
    assert dict(KAISER_BEST) == REFERENCE_KAISER_BEST


def test_golden_generator_reads_the_constant(generator):
    from piper_train.campplus_frontend import KAISER_BEST

    assert dict(generator.KAISER_BEST) == dict(KAISER_BEST)


class TestFeaturesUseKaiserBest:
    """The fbank each entry point hands to CAM++, against a kaiser_best one."""

    @pytest.mark.parametrize("case", _CASES, ids=_case_ids(_CASES))
    def test_preprocess_audio_reference_wav(self, case, generator, tmp_path):
        # infer_onnx --reference-audio: a wav at its own rate.
        audio = _signal(generator, case)
        rate = case["sample_rate"]
        wav = _write_float_wav(tmp_path / "ref.wav", audio, rate)
        _assert_same_fbank(
            ese.preprocess_audio(wav), _reference_fbank(audio, rate), case["name"]
        )

    def test_preprocess_audio_averages_stereo(self, generator, tmp_path):
        case = next(c for c in _CASES if c["name"] == "low_voice_48k")
        mono = _signal(generator, case)
        stereo = np.stack([mono * 1.5, mono * 0.5], axis=1)
        wav = _write_float_wav(tmp_path / "stereo.wav", stereo, case["sample_rate"])
        _assert_same_fbank(
            ese.preprocess_audio(wav),
            _reference_fbank(stereo.mean(axis=1).astype(np.float32), 48000),
            "stereo",
        )

    @pytest.mark.parametrize("case", _CASES, ids=_case_ids(_CASES))
    def test_load_audio_from_pt(self, case, generator, tmp_path):
        # extract_from_dataset / --dataset-dir: a preprocessed .pt tensor.
        audio = _signal(generator, case)
        rate = case["sample_rate"]
        pt = _save_pt(tmp_path / "utt.pt", audio)
        _assert_same_fbank(
            ese._load_audio_from_pt(pt, source_sr=rate),
            _reference_fbank(audio, rate),
            case["name"],
        )

    @pytest.mark.parametrize("case", _CASES, ids=_case_ids(_CASES))
    def test_per_utterance_worker_dataset(self, case, generator, tmp_path):
        # extract_per_utterance (--per-utterance): the DataLoader workers.
        audio = _signal(generator, case)
        rate = case["sample_rate"]
        pt = _save_pt(tmp_path / "utt.pt", audio)
        dataset = ese._FbankDataset([(0, pt, "utt")], source_sr=rate)
        _, fbank, _, ok = dataset[0]
        assert ok
        _assert_same_fbank(fbank.numpy(), _reference_fbank(audio, rate), case["name"])

    def test_scl_encoder_input(self, generator, monkeypatch):
        # SCL: VitsModel builds CamPPSpeakerEncoder(source_sr=sample_rate)
        # and training_step calls it on the generated batch.
        import onnxruntime

        from piper_train.vits import lightning

        seen: list[np.ndarray] = []

        class _Session:
            def __init__(self, *_args, **_kwargs):
                pass

            def get_providers(self):
                return ["CPUExecutionProvider"]

            def run(self, _outputs, feeds):
                seen.append(feeds["input"][0].copy())
                return [np.ones((1, 192), dtype=np.float32)]

        monkeypatch.setattr(onnxruntime, "InferenceSession", _Session)
        monkeypatch.setenv("PIPER_PLUS_FORCE_CPU_ORT", "1")
        case = next(c for c in _CASES if c["name"] == "low_voice_22k")
        audio = _signal(generator, case)
        encoder = lightning.CamPPSpeakerEncoder("campplus.onnx", source_sr=22050)
        batch = torch.from_numpy(np.stack([audio, audio * 0.5]))
        out = encoder(batch)
        assert out.shape == (2, 192)
        assert len(seen) == 2
        _assert_same_fbank(seen[0], _reference_fbank(audio, 22050), "scl[0]")
        _assert_same_fbank(
            seen[1], _reference_fbank((audio * 0.5).astype(np.float32), 22050), "scl[1]"
        )


def _campplus_session(pinned_sha256: str):
    path = os.environ.get("PIPER_PLUS_CAMPPLUS_ONNX")
    if not path:
        pytest.skip("PIPER_PLUS_CAMPPLUS_ONNX is not set")
    model = Path(path)
    assert model.is_file(), f"PIPER_PLUS_CAMPPLUS_ONNX={path} is missing"
    # The pin is the fixture's (scripts/check_sha256_copies.py lists it).
    assert hashlib.sha256(model.read_bytes()).hexdigest() == pinned_sha256
    import onnxruntime

    # Graph optimizations change the CAM++ output on some ORT versions; the
    # generator and the runtimes disable them for this model.
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = (
        onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    )
    return onnxruntime.InferenceSession(
        str(model), options, providers=["CPUExecutionProvider"]
    )


@pytest.fixture(scope="module")
def campplus(golden):
    return _campplus_session(golden["campplus_sha256"])


def _cosine(a: np.ndarray, b) -> float:
    b = np.asarray(b, dtype=np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class TestGoldenEmbeddings:
    """The production entry points against the runtimes' golden fixture."""

    @pytest.mark.parametrize("case", _CASES, ids=_case_ids(_CASES))
    def test_preprocess_audio(self, case, generator, campplus, tmp_path):
        audio = _signal(generator, case)
        wav = _write_float_wav(tmp_path / "ref.wav", audio, case["sample_rate"])
        embedding = ese.extract_embedding(campplus, ese.preprocess_audio(wav))
        cosine = _cosine(embedding, case["embedding"])
        assert cosine >= COSINE_FLOOR, f"{case['name']}: cosine {cosine:.6f}"

    @pytest.mark.parametrize("case", _CASES, ids=_case_ids(_CASES))
    def test_load_audio_from_pt(self, case, generator, campplus, tmp_path):
        audio = _signal(generator, case)
        pt = _save_pt(tmp_path / "utt.pt", audio)
        fbank = ese._load_audio_from_pt(pt, source_sr=case["sample_rate"])
        cosine = _cosine(ese.extract_embedding(campplus, fbank), case["embedding"])
        assert cosine >= COSINE_FLOOR, f"{case['name']}: cosine {cosine:.6f}"
