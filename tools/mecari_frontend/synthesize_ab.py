"""Comparison 2: synthesize with an existing model, swapping only the JA frontend.

One frontend per process, so the phonemizer registry never mixes the two.

    PYTHONPATH=tools uv run python -m mecari_frontend.synthesize_ab \
        --model tsukuyomi --frontend mecari --devoice rules \
        --texts ../mecari-eval/results/piper_frontend/texts.jsonl \
        --out ../mecari-eval/results/piper_frontend/ab/tsukuyomi/mecari-rules
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from piper_plus_g2p import get_phonemizer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="alias (tsukuyomi) or .onnx path")
    ap.add_argument("--frontend", choices=("ojt", "mecari"), required=True)
    ap.add_argument("--devoice", choices=("none", "rules"), default="none")
    ap.add_argument("--texts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--noise-scale", type=float, default=1e-3)
    ap.add_argument("--noise-w", type=float, default=0.0)
    ap.add_argument("--length-scale", type=float, default=1.0)
    args = ap.parse_args()

    backend = None
    if args.frontend == "mecari":
        from .backend import MecariWasmBackend
        from .phonemizer import use_mecari_for_ja

        backend = MecariWasmBackend()
        use_mecari_for_ja(backend, args.devoice)

    from piper_plus.api.api import PiperPlus

    # Defaults are near-deterministic for A/B; noise_scale must be > 0 in PiperPlus.
    tts = PiperPlus(
        args.model,
        noise_scale=args.noise_scale,
        noise_scale_w=args.noise_w,
        length_scale=args.length_scale,
    )
    # Record tokens from the same phonemizer PiperPlus._phonemize resolves:
    # multilingual models use the composite code (MultilingualPhonemizer, which
    # may route kana-less kanji text to zh).
    lang_map = tts._language_id_map if tts._has_lid else {}
    ja = get_phonemizer("-".join(sorted(lang_map)) if len(lang_map) > 1 else "ja")
    items = [
        json.loads(line)
        for line in args.texts.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        with (args.out / "tokens.jsonl").open("w", encoding="utf-8") as f:
            for item in items:
                result = tts.synthesize(item["text"], language="ja")
                result.save(str(args.out / f"{item['id']}.wav"))
                f.write(
                    json.dumps(
                        {"id": item["id"], "tokens": ja.phonemize(item["text"])},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if backend is not None:
            backend.close()
    print(
        f"{len(items)} files ({type(ja).__name__}) in "
        f"{time.perf_counter() - t0:.1f} s -> {args.out}"
    )


if __name__ == "__main__":
    main()
