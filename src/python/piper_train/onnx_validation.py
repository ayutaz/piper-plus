"""Validate the actual exported bytes and execute deterministic warmup feeds."""

import importlib.util
import logging
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


_LOGGER = logging.getLogger(__name__)

# docs/spec/onnx-io-signature.toml and its checker live in the repository, not
# in the piper_train wheel. A non-editable install (the docker images) has
# neither, and validate_export then logs that the signature was not checked.
_REPO_ROOT = Path(__file__).resolve().parents[3]
SIGNATURE_SPEC = _REPO_ROOT / "docs" / "spec" / "onnx-io-signature.toml"
SIGNATURE_CHECKER = _REPO_ROOT / "scripts" / "check_onnx_inputs.py"


def export_kind(
    *, zero_shot: bool = False, multilingual: bool = False, prosody: bool = False
) -> str:
    """The onnx-io-signature.toml kind that export_onnx.py writes for these flags.

    zero_shot: a ``speaker_embedding`` input; multilingual: a ``lid`` input;
    prosody: a ``prosody_features`` input.
    """
    parts = ["zero-shot"] if zero_shot else []
    if multilingual:
        parts.append("multilingual")
    name = "-".join(parts) or "single-speaker"
    return f"{name}-prosody" if prosody else name


def _load_signature_checker():
    spec = importlib.util.spec_from_file_location(
        "_piper_check_onnx_inputs", SIGNATURE_CHECKER
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_signature(
    path: Path, signature: bool | str, spec_path: Path | None = None
) -> None:
    """Raise ValueError when ``path`` is not the named kind (or, with True, any kind).

    Uses ``scripts/check_onnx_inputs.py`` (``check_signature``) against
    ``docs/spec/onnx-io-signature.toml``: input / output names, dtype, rank,
    fixed and dynamic axes, opset and output order.
    """
    spec_path = Path(spec_path) if spec_path is not None else SIGNATURE_SPEC
    if not spec_path.is_file() or not SIGNATURE_CHECKER.is_file():
        _LOGGER.warning(
            "ONNX signature not checked for %s: %s or %s is not available "
            "(non-editable install)",
            path,
            spec_path,
            SIGNATURE_CHECKER,
        )
        return
    checker = _load_signature_checker()
    ok, message = checker.check_signature(
        Path(path),
        variant=None if signature is True else signature,
        spec=checker.load_signature_spec(spec_path),
    )
    if not ok:
        raise ValueError(f"Export does not match {spec_path.name}: {path}: {message}")


def validate_export(
    path: Path,
    feeds: dict[str, np.ndarray],
    *,
    signature: bool | str = False,
    spec_path: Path | None = None,
) -> list[np.ndarray]:
    """Fail on an invalid graph, an unloadable session, or empty/nonfinite output.

    ``signature``: a kind name of docs/spec/onnx-io-signature.toml the TTS
    export must be, or True for any kind found from its input / output names.
    export_onnx_streaming.py names "streaming-encoder" / "streaming-decoder".
    False (default) for graphs that are not one of those kinds (the speaker
    encoder).
    """
    onnx.checker.check_model(onnx.load(str(path)), full_check=True)
    if signature:
        check_signature(path, signature, spec_path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    inputs = {meta.name: feeds[meta.name] for meta in session.get_inputs()}
    outputs = session.run(None, inputs)
    if not outputs or any(
        value.size == 0 or not np.isfinite(value).all() for value in outputs
    ):
        raise ValueError(f"Export produced empty or nonfinite outputs: {path}")
    return outputs


def expected_output_samples(durations: np.ndarray, hop_length: int) -> int:
    """Audio samples of one utterance: ``max(1, sum(ceil(durations))) * hop``.

    ``durations`` is the graph's ``durations`` output for one batch item
    (float frames per phoneme, after length_scale, before rounding).
    SynthesizerTrn.infer rounds each up, sums them into the frame count (at
    least 1) and the decoder writes ``hop_length`` samples per frame.
    """
    frames = int(np.ceil(np.asarray(durations, dtype=np.float32)).sum())
    return max(1, frames) * hop_length


def check_output_length(
    audio: np.ndarray, durations: np.ndarray, hop_length: int
) -> list[str]:
    """Problems when the audio length is not what the durations promise.

    Phoneme timing (``(hop_length / sample_rate) * 1000`` per frame) and the
    runtimes' duration-based trimming assume this relation, so a graph that
    breaks it misplaces every phoneme boundary while still producing finite
    audio. ``audio`` and ``durations`` are one batch item each (size-1 axes
    of ``audio`` are ignored).
    """
    durations = np.asarray(durations)
    if not np.isfinite(durations).all():
        return [f"durations are not finite: {durations.tolist()}"]
    samples = int(np.asarray(audio).size)
    want = expected_output_samples(durations, hop_length)
    if samples != want:
        return [
            f"audio has {samples} samples ({samples / hop_length:g} frames of hop "
            f"{hop_length}), but max(1, sum(ceil(durations))) * hop = {want}"
        ]
    return []


def check_fp16_parity(
    reference: list[np.ndarray], converted: list[np.ndarray], tolerance: float = 1e-2
) -> bool:
    """Record warn-only parity, as specified by the export contract."""
    matches = len(reference) == len(converted) and all(
        before.shape == after.shape
        and np.max(np.abs(before.astype(np.float32) - after.astype(np.float32)))
        <= tolerance
        for before, after in zip(reference, converted, strict=False)
    )
    if not matches:
        _LOGGER.warning("FP32/FP16 warmup parity exceeds tolerance %s", tolerance)
    return matches
