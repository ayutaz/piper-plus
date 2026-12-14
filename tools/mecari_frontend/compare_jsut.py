"""Comparison 1: OpenJTalk vs Mecari frontends against JSUT hand labels.

Gold = jsut-label full-context labels run through ``labels_to_tokens``, so the
gold, OpenJTalk and Mecari token streams all share one symbol-insertion path.

    PYTHONPATH=tools uv run python -m mecari_frontend.compare_jsut \
        --data ../mecari-eval/data/jsut5000.jsonl \
        --jsut-label ../mecari-eval/data/external/jsut-label \
        --out ../mecari-eval/results/piper_frontend/jsut_compare.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from piper_plus_g2p.japanese import (
    JapanesePhonemizer,
    _get_question_type,
    labels_to_tokens,
)

from .backend import MecariWasmBackend
from .metrics import Counts, devoice_agreement, score_sentence, summarize
from .phonemizer import MecariJapanesePhonemizer


SYSTEMS = ("ojt", "mecari_none", "mecari_rules")


def load_gold(lab_path: Path, text: str):
    lines = lab_path.read_text(encoding="utf-8").splitlines()
    labels = [line.split(maxsplit=2)[2] for line in lines if line.strip()]
    return labels_to_tokens(labels, _get_question_type(text))


def _f1(c: Counts) -> dict:
    p = c.tp / (c.tp + c.fp) if c.tp + c.fp else 0.0
    r = c.tp / (c.tp + c.fn) if c.tp + c.fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": p, "recall": r, "f1": f, "tp": c.tp, "fp": c.fp, "fn": c.fn}


def to_markdown(summary: dict) -> str:
    rows = [
        "| system | phoneme exact | PER | `[` F1 | `]` F1 | `_` F1 | `#` F1 (ref) | A1/A2/A3 match |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in SYSTEMS:
        s = summary[name]
        sym = s["symbols"]
        rows.append(
            f"| {name} | {s['phoneme_exact']:.1%} | {s['per']:.2%} | "
            f"{sym['[']['f1']:.3f} | {sym[']']['f1']:.3f} | {sym['_']['f1']:.3f} | "
            f"{sym['#']['f1']:.3f} | {s['a123']:.1%} |"
        )
    dv = summary["devoice_vs_ojt"]
    rows.append("")
    rows.append(
        f"Devoicing (mecari_rules vs OpenJTalk): P {dv['precision']:.3f} / "
        f"R {dv['recall']:.3f} / F1 {dv['f1']:.3f}"
    )
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--jsut-label", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    items = [
        json.loads(line)
        for line in args.data.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        items = items[: args.limit]
    lab_dir = args.jsut_label / "labels" / "basic5000"

    ojt = JapanesePhonemizer()
    scores: dict[str, list] = {name: [] for name in SYSTEMS}
    devoice = Counts()
    sentences = []
    t0 = time.perf_counter()
    with MecariWasmBackend() as backend:
        phonemizers = {
            "ojt": ojt,
            "mecari_none": MecariJapanesePhonemizer(backend, "none"),
            "mecari_rules": MecariJapanesePhonemizer(backend, "rules"),
        }
        for item in items:
            gold = load_gold(lab_dir / f"{item['id']}.lab", item["text"])
            preds = {
                name: ph.phonemize_with_prosody(item["text"])
                for name, ph in phonemizers.items()
            }
            row = {"id": item["id"]}
            for name in SYSTEMS:
                sc = score_sentence(preds[name], gold)
                scores[name].append(sc)
                row[name] = sc.phoneme_exact
            dv = devoice_agreement(preds["mecari_rules"][0], preds["ojt"][0])
            devoice.tp += dv.tp
            devoice.fp += dv.fp
            devoice.fn += dv.fn
            sentences.append(row)

    summary = {name: summarize(scores[name]) for name in SYSTEMS}
    summary["devoice_vs_ojt"] = _f1(devoice)
    summary["n"] = len(items)
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {"summary": summary, "sentences": sentences}, ensure_ascii=False, indent=1
        ),
        encoding="utf-8",
    )
    md = to_markdown(summary)
    args.out.with_suffix(".md").write_text(md + "\n", encoding="utf-8")
    print(md)
    print(f"\n{len(items)} sentences in {summary['seconds']} s -> {args.out}")


if __name__ == "__main__":
    main()
