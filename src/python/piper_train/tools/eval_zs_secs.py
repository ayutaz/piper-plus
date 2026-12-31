"""Cross-utterance speaker similarity, normalized by a ceiling and a floor.

Ported from the research branch ``feat/zero-shot-speaker-identity`` (issue
#1443, its ``eval_zs_secs``). A cosine between speaker embeddings has a
different scale for every encoder, so the raw value is placed between two
anchors measured on real recordings::

    normalized_transfer = (cross - floor) / (ceiling - floor)

``cross``
    mean cosine of every synthesized clip with every real utterance of the
    speaker. The utterances used to condition the synthesis (``--exclude-ref``,
    or ``references`` in a set) are removed first, by path and by sha256.
``ceiling``
    mean cosine of the remaining real utterances with each other (upper
    triangle, without the diagonal). Needs at least 2 of them.
``floor``
    mean cosine of the remaining real utterances with other speakers'
    utterances (``--floor-refs``). It depends on which speakers are chosen:
    pin the set by sha256 and compare only values measured on the same set.

``normalized_transfer`` is ``null`` when ``ceiling <= floor``.
``above_ceiling_flag`` marks ``cross > ceiling``: the synthesized clips are
closer to the speaker than the speaker's own recordings are to each other,
which points at copying the recording conditions, not at a better voice
match. Do not report a value with the flag set as an improvement.

Every encoder takes the Kaldi fbank (80 bins, 25 ms / 10 ms, mean
subtracted) of 16 kHz audio, ``[1, T, 80]``, as the CAM++ encoder of zs-v1
(``releases/zs-v1/campplus.onnx``). The 16 kHz conversion is chosen with
``--resampler`` and recorded in the report: ``soxr-hq`` (default) is what the
research branch and the #1443 baselines used, ``torchaudio-kaiser-best`` is
what the runtimes and ``extract_speaker_embedding`` use for CAM++ (#1522).
``--encoder2`` adds a second encoder (for example an ECAPA ONNX exported from
SpeechBrain with the same input); none is bundled.

Evaluation only: do not use it as a training loss or to select samples.

Usage::

    # one group
    python -m piper_train.tools.eval_zs_secs \\
        --synth-dir synth/ja_a --speaker-utts set/groups/ja_a/speaker \\
        --exclude-ref set/groups/ja_a/speaker/ref0.wav \\
        --floor-refs set/groups/ja_a/floor \\
        --encoder campplus.onnx [--encoder2 ecapa.onnx] --json-out report.json

    # every group of an evaluation set (see docs/benchmark-mos.md)
    python -m piper_train.tools.eval_zs_secs \\
        --set-dir set --synth-root synth --encoder campplus.onnx \\
        --json-out report.json
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ._eval_audio import (
    DEFAULT_RESAMPLER,
    RESAMPLERS,
    check_resampler,
    collect_wavs,
    file_entries,
    read_mono,
    resample,
    sha256_file,
)


_LOGGER = logging.getLogger(__name__)

SCHEMA = "piper-plus-zs-secs-v1"
ENCODER_SAMPLE_RATE = 16000
_VALUE_KEYS = ("normalized_transfer", "cross_utt_secs", "ceiling", "floor")

Embedder = Callable[[Path], np.ndarray]


def _l2(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=-1, keepdims=True)
    return rows / np.where(norms > 1e-8, norms, 1.0)


def _rows(values, what: str, minimum: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < minimum:
        raise ValueError(f"need at least {minimum} {what} embedding(s) [N, D]")
    return _l2(arr)


def compute_secs_report(synth_embs, speaker_embs, floor_embs) -> dict:
    """The report of one encoder from embeddings (rows are L2-normalized here).

    ``speaker_embs`` must already exclude the conditioning references.
    """
    synth = _rows(synth_embs, "synthesized", 1)
    speaker = _rows(speaker_embs, "real speaker", 2)  # the ceiling compares pairs
    floor = _rows(floor_embs, "floor", 1)

    cross = float(np.mean(synth @ speaker.T))
    upper = np.triu_indices(speaker.shape[0], k=1)
    ceiling = float((speaker @ speaker.T)[upper].mean())
    floor_value = float(np.mean(speaker @ floor.T))

    normalized = None
    if ceiling - floor_value > 1e-6:
        normalized = float((cross - floor_value) / (ceiling - floor_value))
    else:
        _LOGGER.warning(
            "ceiling (%.4f) <= floor (%.4f): the floor speakers are too close; "
            "normalized_transfer is null",
            ceiling,
            floor_value,
        )
    return {
        "normalized_transfer": normalized,
        "cross_utt_secs": cross,
        "ceiling": ceiling,
        "floor": floor_value,
        "above_ceiling_flag": bool(cross > ceiling),
        "n_synth": int(synth.shape[0]),
        "n_speaker": int(speaker.shape[0]),
        "n_floor": int(floor.shape[0]),
    }


def split_cross_set(
    speaker_files: list[Path], references: list[Path]
) -> tuple[list[Path], list[Path]]:
    """``(cross, excluded)``: a speaker file is excluded when its path or its
    sha256 is one of the references'."""
    ref_paths = {Path(p).resolve() for p in references}
    for p in ref_paths:
        if not p.is_file():
            raise ValueError(f"reference not found: {p}")
    ref_digests = {sha256_file(p) for p in ref_paths}
    cross, excluded = [], []
    for p in speaker_files:
        hit = Path(p).resolve() in ref_paths or sha256_file(p) in ref_digests
        (excluded if hit else cross).append(p)
    if len(cross) < 2:
        raise ValueError(
            "need at least 2 real speaker utterances after removing the "
            f"references (got {len(cross)}); the ceiling compares pairs"
        )
    return cross, excluded


def check_synth_not_real(synth_files: list[Path], real_files: list[Path]) -> None:
    """A synthesized file with the bytes of a real one means mixed-up inputs."""
    real = {sha256_file(p): p for p in real_files}
    for p in synth_files:
        twin = real.get(sha256_file(p))
        if twin is not None:
            raise ValueError(
                f"synthesized file {p} is byte-identical to real audio {twin}"
            )


def speaker_fbank(path: str | Path, resampler: str = DEFAULT_RESAMPLER) -> np.ndarray:
    """Kaldi fbank [T, 80] of ``path`` at 16 kHz, mean subtracted, no trimming."""
    check_resampler(resampler)
    import torch  # noqa: PLC0415
    import torchaudio  # noqa: PLC0415

    audio, sr = read_mono(path)
    audio = resample(audio, sr, ENCODER_SAMPLE_RATE, resampler)
    fbank = torchaudio.compliance.kaldi.fbank(
        torch.from_numpy(np.ascontiguousarray(audio)).unsqueeze(0),
        num_mel_bins=80,
        frame_length=25.0,
        frame_shift=10.0,
        sample_frequency=ENCODER_SAMPLE_RATE,
    )
    return (fbank - fbank.mean(dim=0, keepdim=True)).numpy()


def onnx_embedder(encoder_path: str | Path, resampler: str) -> Embedder:
    """An embedder that runs ``encoder_path`` on CPU, cached per file."""
    import onnxruntime  # noqa: PLC0415

    session = onnxruntime.InferenceSession(
        str(encoder_path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    cache: dict[Path, np.ndarray] = {}

    def embed(path: Path) -> np.ndarray:
        key = Path(path).resolve()
        if key not in cache:
            fbank = speaker_fbank(key, resampler)[None].astype(np.float32)
            cache[key] = np.squeeze(session.run(None, {input_name: fbank})[0])
        return cache[key]

    return embed


def evaluate_group(
    synth_files: list[Path],
    speaker_files: list[Path],
    references: list[Path],
    floor_files: list[Path],
    encoders: dict[str, Embedder],
) -> dict:
    if not synth_files:
        raise ValueError("no synthesized wav file")
    if not floor_files:
        raise ValueError("no floor wav file")
    cross, excluded = split_cross_set(speaker_files, references)
    check_synth_not_real(synth_files, [*speaker_files, *floor_files])
    blocks = {}
    for name, embed in encoders.items():
        blocks[name] = compute_secs_report(
            [embed(p) for p in synth_files],
            [embed(p) for p in cross],
            [embed(p) for p in floor_files],
        )
    return {
        "encoders": blocks,
        "above_ceiling_flag": any(b["above_ceiling_flag"] for b in blocks.values()),
        "files": {
            "synthesized": file_entries(synth_files),
            "speaker": file_entries(cross),
            "excluded_references": file_entries(excluded),
            "floor": file_entries(floor_files),
        },
    }


def _mean_block(groups: dict) -> dict:
    out: dict = {}
    names = {n for g in groups.values() for n in g["encoders"]}
    for name in sorted(names):
        out[name] = {}
        for key in _VALUE_KEYS:
            vals = [
                g["encoders"][name][key]
                for g in groups.values()
                if g["encoders"].get(name, {}).get(key) is not None
            ]
            out[name][key] = statistics.fmean(vals) if vals else None
        out[name]["n_groups"] = sum(1 for g in groups.values() if name in g["encoders"])
    return out


def evaluate_set(
    set_dir: str | Path, synth_root: str | Path, encoders: dict[str, Embedder]
) -> dict:
    """Groups present as ``<synth_root>/<group>`` and in ``<set_dir>/set.json``.

    Layout: ``set.json`` = ``{"groups": {group: {"references": [file, ...]}}}``
    (file names in the group's ``speaker`` directory), and
    ``groups/<group>/{speaker,floor}/*.wav``.
    """
    set_dir, synth_root = Path(set_dir), Path(synth_root)
    manifest = json.loads((set_dir / "set.json").read_text(encoding="utf-8"))
    groups = sorted(g for g in manifest.get("groups", {}) if (synth_root / g).is_dir())
    if not groups:
        raise ValueError(f"no group of {set_dir}/set.json is under {synth_root}")
    results = {}
    for g in groups:
        base = set_dir / "groups" / g
        refs = [base / "speaker" / name for name in manifest["groups"][g]["references"]]
        results[g] = evaluate_group(
            collect_wavs(synth_root / g),
            collect_wavs(base / "speaker"),
            refs,
            collect_wavs(base / "floor"),
            encoders,
        )
    return {
        "groups": results,
        "mean": _mean_block(results),
        "above_ceiling_groups": [
            g for g, r in results.items() if r["above_ceiling_flag"]
        ],
    }


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(
        prog="python -m piper_train.tools.eval_zs_secs",
        description=__doc__.splitlines()[0],
    )
    parser.add_argument("--synth-dir", type=Path, help="synthesized wavs of one group")
    parser.add_argument(
        "--speaker-utts", type=Path, help="real utterances of the same speaker"
    )
    parser.add_argument(
        "--exclude-ref",
        type=Path,
        action="append",
        default=[],
        help="a conditioning reference to remove from the speaker set (repeat)",
    )
    parser.add_argument("--floor-refs", type=Path, help="other speakers' utterances")
    parser.add_argument(
        "--set-dir", type=Path, help="evaluation set (set.json + groups/<group>/...)"
    )
    parser.add_argument(
        "--synth-root", type=Path, help="synthesized wavs as <synth-root>/<group>/*.wav"
    )
    parser.add_argument(
        "--encoder", type=Path, required=True, help="CAM++ ONNX (zs-v1 campplus.onnx)"
    )
    parser.add_argument("--encoder-name", default="campplus")
    parser.add_argument("--encoder2", type=Path, help="optional second encoder ONNX")
    parser.add_argument("--encoder2-name", default="ecapa")
    parser.add_argument(
        "--resampler",
        choices=RESAMPLERS,
        default=DEFAULT_RESAMPLER,
        help="16 kHz conversion before the fbank (default: %(default)s, as the research branch)",
    )
    parser.add_argument("--json-out", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)

    single = any(
        x is not None for x in (args.synth_dir, args.speaker_utts, args.floor_refs)
    )
    grouped = args.set_dir is not None or args.synth_root is not None
    if single == grouped:
        parser.error(
            "give either --synth-dir, --speaker-utts and --floor-refs, "
            "or --set-dir and --synth-root"
        )
    encoder_paths = {args.encoder_name: args.encoder}
    if args.encoder2 is not None:
        if args.encoder2_name == args.encoder_name:
            parser.error("--encoder2-name must differ from --encoder-name")
        encoder_paths[args.encoder2_name] = args.encoder2
    try:
        for path in encoder_paths.values():
            if not path.is_file():
                raise ValueError(f"encoder not found: {path}")
        encoders = {
            n: onnx_embedder(p, args.resampler) for n, p in encoder_paths.items()
        }
        if single:
            if (
                args.synth_dir is None
                or args.speaker_utts is None
                or args.floor_refs is None
            ):
                parser.error("--synth-dir, --speaker-utts and --floor-refs go together")
            synth = collect_wavs(args.synth_dir)
            if not synth:
                raise ValueError(f"no wav file in {args.synth_dir}")
            body = evaluate_group(
                synth,
                collect_wavs(args.speaker_utts),
                list(args.exclude_ref),
                collect_wavs(args.floor_refs),
                encoders,
            )
            rows = {"group": body}
            encoder_blocks = body.pop("encoders")
        else:
            if args.set_dir is None or args.synth_root is None:
                parser.error("--set-dir and --synth-root go together")
            body = evaluate_set(args.set_dir, args.synth_root, encoders)
            rows = body["groups"]
            encoder_blocks = None
    except ValueError as exc:
        raise SystemExit(f"eval_zs_secs: {exc}") from exc

    encoder_meta = {
        n: {"path": str(p), "sha256": sha256_file(p)} for n, p in encoder_paths.items()
    }
    if encoder_blocks is not None:
        for n, block in encoder_blocks.items():
            encoder_meta[n].update(block)
    report = {
        "schema": SCHEMA,
        "frontend": {
            "resampler": args.resampler,
            "sample_rate": ENCODER_SAMPLE_RATE,
            "features": "kaldi fbank 80 bins, 25 ms / 10 ms, mean subtracted, no trim",
        },
        "encoders": encoder_meta,
        **body,
    }
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    for name, row in rows.items():
        blocks = row.get("encoders", encoder_blocks or {})
        cells = "  ".join(
            f"{n} {_fmt(b['normalized_transfer'])}" for n, b in blocks.items()
        )
        flag = "  above-ceiling" if row["above_ceiling_flag"] else ""
        print(f"{name:16s} {cells}{flag}")
    if not single:
        cells = "  ".join(
            f"{n} {_fmt(b['normalized_transfer'])}" for n, b in report["mean"].items()
        )
        print(f"{'mean':16s} {cells}")
    return 0


def _fmt(value) -> str:
    return "null" if value is None else f"{value:.3f}"


if __name__ == "__main__":
    sys.exit(main())
