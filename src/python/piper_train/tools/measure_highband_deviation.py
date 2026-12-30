"""High-band energy deviation of synthesized audio from real audio of a voice.

Ported from the research branch ``feat/zero-shot-speaker-identity`` (issue
#1443). Its record (``docs/design/zero-shot-speaker-identity-plan-2026-10-29.md``
§7.9 on that branch) found that, of the measures it tried, only this one
agreed with every listening judgement about the roughness above 2.8 kHz.

For each file: the Welch spectrum (``nperseg=1024``), the power summed in
each 500 Hz band from 2750 to 10250 Hz (a band holds the bins with
``low <= f < high``) and divided by the total power of the file, in dB. The
bands are averaged over the files of a side in dB, and per band the
synthesized mean minus the real mean gives the difference.

``abs_mean_db``
    mean |difference| over the bands. A muffled voice that lacks high-band
    energy scores badly too.
``signed_mean_db``
    mean difference (> 0: more high-band energy than the real recordings).

The real recordings are resampled to the synthesized rate first
(``--resampler``, recorded in the report). Bands above Nyquist are dropped.
A file without any power is an error. A band without power is floored at
-200 dB, as on the research branch. Evaluation only: do not train on it.

Usage::

    # one voice
    python -m piper_train.tools.measure_highband_deviation \\
        --test synth/voice --real recordings/voice --out report.json

    # every group of an evaluation set (see docs/benchmark-mos.md)
    python -m piper_train.tools.measure_highband_deviation \\
        --set-dir eval-set --synth-root synth --out report.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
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
)


SCHEMA = "piper-plus-highband-deviation-v1"
LOW_EDGE_HZ = 2750
# Above this the soxr HQ resampler that made the training data (44.1 ->
# 22.05 kHz) rolls off, so real recordings carry no reference energy there.
HIGH_EDGE_HZ = 10250
BAND_HZ = 500
NPERSEG = 1024
SHARE_FLOOR = 1e-20
METHOD = (
    "welch nperseg=1024; power per 500 Hz band [low, high) from 2750 to "
    "10250 Hz divided by the file's total power, in dB; mean over the files "
    "in dB; synthesized mean minus real mean (real resampled to the "
    "synthesized rate)"
)


def high_band_edges(sample_rate: int) -> list[int]:
    top = min(HIGH_EDGE_HZ, sample_rate // 2)
    edges = list(range(LOW_EDGE_HZ, top + 1, BAND_HZ))
    if len(edges) < 2:
        raise ValueError(f"no 500 Hz band above {LOW_EDGE_HZ} Hz at {sample_rate} Hz")
    return edges


def band_shares_from_spectrum(
    freqs: np.ndarray, power: np.ndarray, edges: list[int]
) -> np.ndarray:
    """dB share of the total power in each band ``[edges[i], edges[i + 1])``."""
    freqs = np.asarray(freqs, dtype=np.float64)
    power = np.asarray(power, dtype=np.float64)
    total = power.sum()
    if not total > 0:
        raise ValueError("the signal has no power (silence)")
    shares = [
        power[(freqs >= lo) & (freqs < hi)].sum() / total
        for lo, hi in itertools.pairwise(edges)
    ]
    return 10 * np.log10(np.maximum(np.asarray(shares), SHARE_FLOOR))


def band_shares_db(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    from scipy.signal import welch  # noqa: PLC0415

    freqs, power = welch(
        np.asarray(audio, dtype=np.float64), sample_rate, nperseg=NPERSEG
    )
    return band_shares_from_spectrum(freqs, power, high_band_edges(sample_rate))


def deviation_from_shares(test_shares, real_shares) -> dict:
    test = np.asarray(test_shares, dtype=np.float64)
    real = np.asarray(real_shares, dtype=np.float64)
    if test.size == 0:
        raise ValueError("no synthesized file")
    if real.size == 0:
        raise ValueError("no real file")
    diff = test.mean(axis=0) - real.mean(axis=0)
    return {
        "abs_mean_db": float(np.abs(diff).mean()),
        "signed_mean_db": float(diff.mean()),
        "per_band_db": [float(v) for v in diff],
        "n_test": int(test.shape[0]),
        "n_real": int(real.shape[0]),
    }


def voice_deviation(test_wavs, real_wavs, sample_rate: int) -> dict:
    """Deviation of ``test_wavs`` from ``real_wavs``, all at ``sample_rate``."""
    if not len(test_wavs):
        raise ValueError("no synthesized file")
    if not len(real_wavs):
        raise ValueError("no real file")
    return deviation_from_shares(
        [band_shares_db(w, sample_rate) for w in test_wavs],
        [band_shares_db(w, sample_rate) for w in real_wavs],
    )


def _load(paths: list[Path], target_sr: int | None, resampler: str):
    wavs, rates = [], set()
    for p in paths:
        data, sr = read_mono(p)
        if target_sr is not None and sr != target_sr:
            data = resample(data, sr, target_sr, resampler)
            sr = target_sr
        wavs.append(data)
        rates.add(sr)
    if len(rates) > 1:
        raise ValueError(f"expected one sample rate, got {sorted(rates)}")
    return wavs, rates.pop()


def measure_voice(
    test_dir: str | Path, real_dir: str | Path, resampler: str = DEFAULT_RESAMPLER
) -> dict:
    check_resampler(resampler)
    test_paths = collect_wavs(test_dir)
    real_paths = collect_wavs(real_dir)
    if not test_paths:
        raise ValueError(f"no wav file in {test_dir}")
    if not real_paths:
        raise ValueError(f"no wav file in {real_dir}")
    test, sr = _load(test_paths, None, resampler)
    real, _ = _load(real_paths, sr, resampler)
    out = voice_deviation(test, real, sr)
    out.update(
        sample_rate=sr,
        band_edges_hz=high_band_edges(sr),
        resampler=resampler,
        files={
            "synthesized": file_entries(test_paths),
            "real": file_entries(real_paths),
        },
    )
    return out


def measure_set(
    set_dir: str | Path, synth_root: str | Path, resampler: str = DEFAULT_RESAMPLER
) -> dict:
    """Every group present as ``<synth_root>/<group>`` and
    ``<set_dir>/groups/<group>/speaker`` (all its files, references included)."""
    check_resampler(resampler)
    set_dir, synth_root = Path(set_dir), Path(synth_root)
    groups = sorted(
        d.name
        for d in synth_root.iterdir()
        if d.is_dir() and (set_dir / "groups" / d.name / "speaker").is_dir()
    )
    if not groups:
        raise ValueError(f"no group is under both {synth_root} and {set_dir}/groups")
    per_group = {
        g: measure_voice(
            synth_root / g, set_dir / "groups" / g / "speaker", resampler=resampler
        )
        for g in groups
    }
    return {
        "abs_mean_db": float(np.mean([r["abs_mean_db"] for r in per_group.values()])),
        "signed_mean_db": float(
            np.mean([r["signed_mean_db"] for r in per_group.values()])
        ),
        "resampler": resampler,
        "groups": per_group,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m piper_train.tools.measure_highband_deviation",
        description=__doc__.splitlines()[0],
    )
    parser.add_argument("--test", type=Path, help="synthesized wavs of one voice")
    parser.add_argument("--real", type=Path, help="real recordings of the same voice")
    parser.add_argument(
        "--set-dir", type=Path, help="evaluation set (groups/<group>/speaker/*.wav)"
    )
    parser.add_argument(
        "--synth-root", type=Path, help="synthesized wavs as <synth-root>/<group>/*.wav"
    )
    parser.add_argument(
        "--resampler",
        choices=RESAMPLERS,
        default=DEFAULT_RESAMPLER,
        help="resampler for the real recordings (default: %(default)s, as the research branch)",
    )
    parser.add_argument("--out", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)

    single = args.test is not None or args.real is not None
    grouped = args.set_dir is not None or args.synth_root is not None
    if single == grouped:
        parser.error("give either --test and --real, or --set-dir and --synth-root")
    try:
        if single:
            if args.test is None or args.real is None:
                parser.error("--test and --real go together")
            report = measure_voice(args.test, args.real, resampler=args.resampler)
            rows = {"voice": report}
        else:
            if args.set_dir is None or args.synth_root is None:
                parser.error("--set-dir and --synth-root go together")
            report = measure_set(
                args.set_dir, args.synth_root, resampler=args.resampler
            )
            rows = report["groups"]
    except ValueError as exc:
        raise SystemExit(f"measure_highband_deviation: {exc}") from exc

    report = {"schema": SCHEMA, "method": METHOD, **report}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    for name, r in rows.items():
        print(
            f"{name:16s} abs {r['abs_mean_db']:5.2f} dB  "
            f"signed {r['signed_mean_db']:+5.2f} dB"
        )
    if not single:
        print(
            f"{'mean':16s} abs {report['abs_mean_db']:5.2f} dB  "
            f"signed {report['signed_mean_db']:+5.2f} dB"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
