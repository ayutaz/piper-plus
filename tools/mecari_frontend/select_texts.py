"""Pick the sentences for the OpenJTalk vs Mecari listening comparison.

Groups (written to a JSONL of ``{"id", "group", "text"}``):

- ``eval``: every line of scripts/evaluation/evaluation_texts_ja.txt
  (comments and blank lines skipped)
- ``yomi_mecari_wins``: yomi300 sentences Mecari reads correctly and
  OpenJTalk (``ojt_plus``) does not, first ``--yomi-n`` by id
- ``jsut_accent_wins``: JSUT sentences whose accent Mecari gets right
  (``accent_exact_lenient``) and ``ojt_plus`` does not, first ``--jsut-n`` by id

Usage::

    PYTHONPATH=tools uv run python -m mecari_frontend.select_texts \\
        --mecari-eval ../mecari-eval \\
        --out ../mecari-eval/results/piper_frontend/texts.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVAL_TEXTS = REPO_ROOT / "scripts" / "evaluation" / "evaluation_texts_ja.txt"


def _read_jsonl(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r for r in rows}


def eval_texts(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    texts = [s.strip() for s in lines if s.strip() and not s.lstrip().startswith("#")]
    return [
        {"id": f"eval-{i:03d}", "group": "eval", "text": t}
        for i, t in enumerate(texts, 1)
    ]


def mecari_wins(preds_dir: Path, field: str, group: str, limit: int) -> list[dict]:
    """Sentences where ``mecari_prons_pitch`` has ``field`` true and ``ojt_plus`` not."""
    mecari = _read_jsonl(preds_dir / "mecari_prons_pitch.jsonl")
    ojt = _read_jsonl(preds_dir / "ojt_plus.jsonl")
    ids = sorted(
        i
        for i, r in mecari.items()
        if r.get(field) and i in ojt and not ojt[i].get(field)
    )
    return [{"id": i, "group": group, "text": mecari[i]["text"]} for i in ids[:limit]]


def select(mecari_eval: Path, eval_path: Path, yomi_n: int, jsut_n: int) -> list[dict]:
    preds = mecari_eval / "results" / "preds"
    return (
        eval_texts(eval_path)
        + mecari_wins(preds / "yomi300", "match", "yomi_mecari_wins", yomi_n)
        + mecari_wins(
            preds / "jsut5000", "accent_exact_lenient", "jsut_accent_wins", jsut_n
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mecari-eval", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--eval-texts", type=Path, default=DEFAULT_EVAL_TEXTS)
    ap.add_argument("--yomi-n", type=int, default=30)
    ap.add_argument("--jsut-n", type=int, default=20)
    args = ap.parse_args()

    rows = select(args.mecari_eval, args.eval_texts, args.yomi_n, args.jsut_n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = Counter(r["group"] for r in rows)
    print(f"wrote {len(rows)} texts to {args.out}: {dict(counts)}")


if __name__ == "__main__":
    main()
