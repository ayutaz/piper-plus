"""Character error rate of synthesized clips against their reference texts.

Ported from the research branch ``feat/zero-shot-speaker-identity`` (issue
#1443, its ``eval_cer`` in the diagnostic mode). Both texts are normalized
with NFKC, then every character of the Unicode categories P (punctuation),
Z (separators, spaces included) and S (symbols) is removed. The CER of a clip
is the character Levenshtein distance divided by the length of the
normalized reference. It is not capped at 1, so a long nonsense transcript
still shows. The report gives every clip and the median.

The recognizer is swappable:

``--asr whisper`` (default)
    ``transformers`` Whisper, ``openai/whisper-small`` with ``language=ja``
    and ``task=transcribe`` as on the research branch, on the CPU by
    default. ``transformers`` is in the ``train`` extra and is imported only
    here; the weights are downloaded by Hugging Face on first use. Pin
    ``--asr-revision`` to compare runs.
``--transcripts FILE``
    precomputed transcripts (``id<TAB>text``) from any recognizer.

From Python, ``evaluate_clips(pairs, transcribe_fn)`` takes any function from
a wav path to a transcript. ``scripts/audio_quality_metrics.py`` measures CER
with whisper.cpp on its own corpus; use this tool to score the clips of an
evaluation set the same way as the research record.

Usage::

    python -m piper_train.tools.eval_cer \\
        --clips-dir synth/ja_a --texts texts.tsv --json-out cer.json \\
        [--asr-model openai/whisper-small --asr-revision <commit>] [--language ja]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path

from ._eval_audio import collect_wavs


SCHEMA = "piper-plus-cer-v1"
DEFAULT_ASR_MODEL = "openai/whisper-small"
_STRIP_CATEGORIES = ("P", "Z", "S")
NORMALIZATION = (
    "NFKC, then remove Unicode categories P, Z and S; character Levenshtein "
    "distance / normalized reference length, not capped"
)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        ch for ch in text if unicodedata.category(ch)[0] not in _STRIP_CATEGORIES
    )


def levenshtein(a: str, b: str) -> int:
    """Character edit distance (insertion, deletion, substitution = 1)."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    ref = normalize_text(reference)
    if not ref:
        raise ValueError(f"reference text is empty after normalization: {reference!r}")
    return levenshtein(ref, normalize_text(hypothesis)) / len(ref)


def evaluate_clips(
    pairs: list[tuple[Path, str]], transcribe_fn: Callable[[Path], str]
) -> dict:
    """Transcribe every ``(wav, reference text)`` pair and score it."""
    if not pairs:
        raise ValueError("no clip to evaluate")
    per_file: dict[str, dict] = {}
    for wav, ref in pairs:
        hyp = transcribe_fn(wav)
        if not isinstance(hyp, str):
            raise TypeError(f"{wav}: the recognizer must return a string, got {hyp!r}")
        per_file[Path(wav).stem] = {
            "cer": cer(ref, hyp),
            "transcript": hyp,
            "reference": ref,
        }
    values = [r["cer"] for r in per_file.values()]
    return {
        "per_file": per_file,
        "cer_median": statistics.median(values),
        "cer_mean": statistics.fmean(values),
        "n_clips": len(values),
    }


def build_whisper_transcribe_fn(
    model_name: str = DEFAULT_ASR_MODEL,
    language: str = "ja",
    revision: str | None = None,
    device: str = "cpu",
) -> Callable[[Path], str]:
    from transformers import pipeline  # noqa: PLC0415

    pipe = pipeline(
        "automatic-speech-recognition",
        model=model_name,
        device=device,
        **({"revision": revision} if revision is not None else {}),
    )

    def transcribe(wav: Path) -> str:
        out = pipe(
            str(wav), generate_kwargs={"language": language, "task": "transcribe"}
        )
        return out["text"]

    return transcribe


def read_tsv(path: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        if "\t" not in line:
            raise ValueError(f"{path}:{n}: expected id<TAB>text")
        key, text = line.split("\t", 1)
        if key in rows:
            raise ValueError(f"{path}:{n}: duplicate id {key!r}")
        rows[key] = text
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m piper_train.tools.eval_cer",
        description=__doc__.splitlines()[0],
    )
    parser.add_argument("--clips-dir", type=Path, required=True, help="<id>.wav files")
    parser.add_argument(
        "--texts", type=Path, required=True, help="reference texts, id<TAB>text"
    )
    parser.add_argument(
        "--transcripts",
        type=Path,
        help="precomputed transcripts (id<TAB>text) instead of running an ASR",
    )
    parser.add_argument("--asr", choices=("whisper",), default="whisper")
    parser.add_argument("--asr-model", default=DEFAULT_ASR_MODEL)
    parser.add_argument("--asr-revision")
    parser.add_argument("--asr-device", default="cpu")
    parser.add_argument("--language", default="ja")
    parser.add_argument("--json-out", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)

    try:
        wavs = collect_wavs(args.clips_dir)
        if not wavs:
            raise ValueError(f"no wav file in {args.clips_dir}")
        refs = read_tsv(args.texts)
        missing = [w.stem for w in wavs if w.stem not in refs]
        if missing:
            raise ValueError(f"no reference text for {', '.join(missing)}")
        pairs = [(w, refs[w.stem]) for w in wavs]
        if args.transcripts is not None:
            hyps = read_tsv(args.transcripts)
            absent = [w.stem for w in wavs if w.stem not in hyps]
            if absent:
                raise ValueError(f"no transcript for {', '.join(absent)}")
            transcribe = lambda wav: hyps[Path(wav).stem]  # noqa: E731
            asr = {"backend": "transcripts", "path": str(args.transcripts)}
        else:
            transcribe = build_whisper_transcribe_fn(
                args.asr_model, args.language, args.asr_revision, args.asr_device
            )
            asr = {
                "backend": "transformers-whisper",
                "model": args.asr_model,
                "revision": args.asr_revision,
                "device": args.asr_device,
                "language": args.language,
            }
        result = evaluate_clips(pairs, transcribe)
    except ValueError as exc:
        raise SystemExit(f"eval_cer: {exc}") from exc

    report = {"schema": SCHEMA, "normalization": NORMALIZATION, "asr": asr, **result}
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(
        f"cer median {result['cer_median']:.3f}  mean {result['cer_mean']:.3f}  "
        f"(n={result['n_clips']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
