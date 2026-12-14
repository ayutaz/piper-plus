"""Build an HTML page to listen to the frontends side by side.

Expects ``<root>/<model>/<frontend>/{<id>.wav, tokens.jsonl}`` as written by
``synthesize_ab`` and writes ``<root>/index.html``: one table per model, one
row per text, one audio player (with its tokens) per frontend.

Usage::

    PYTHONPATH=tools uv run python -m mecari_frontend.build_listening_page \\
        --root ../mecari-eval/results/piper_frontend/ab \\
        --texts ../mecari-eval/results/piper_frontend/texts.jsonl
"""

from __future__ import annotations

import argparse
import json
from html import escape
from pathlib import Path


_STYLE = """
body { font-family: sans-serif; margin: 1.5rem; }
table { border-collapse: collapse; margin-bottom: 2rem; }
th, td { border: 1px solid #ccc; padding: 0.4rem; vertical-align: top; }
th { background: #f4f4f4; }
td.text { max-width: 22rem; }
.tokens { font-family: monospace; font-size: 0.75rem; color: #444;
          max-width: 22rem; word-break: break-all; }
.group { color: #888; font-size: 0.8rem; }
"""


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _model_table(root: Path, model_dir: Path, texts: list[dict]) -> str:
    frontends = sorted(d for d in model_dir.iterdir() if d.is_dir())
    tokens = {
        fe.name: {r["id"]: r["tokens"] for r in _read_jsonl(fe / "tokens.jsonl")}
        for fe in frontends
    }
    head = "".join(f"<th>{escape(fe.name)}</th>" for fe in frontends)
    rows = []
    for t in texts:
        cells = []
        for fe in frontends:
            wav = fe / f"{t['id']}.wav"
            if not wav.exists():
                cells.append("<td>-</td>")
                continue
            src = wav.relative_to(root).as_posix()
            toks = " ".join(tokens[fe.name].get(t["id"], []))
            cells.append(
                f'<td><audio controls preload="none" src="{escape(src)}"></audio>'
                f'<div class="tokens">{escape(toks)}</div></td>'
            )
        rows.append(
            f'<tr><td>{escape(t["id"])}<div class="group">{escape(t["group"])}</div></td>'
            f'<td class="text">{escape(t["text"])}</td>{"".join(cells)}</tr>'
        )
    return (
        f"<h2>{escape(model_dir.name)}</h2>\n<table>\n"
        f"<tr><th>id</th><th>text</th>{head}</tr>\n" + "\n".join(rows) + "\n</table>"
    )


def build_page(root: Path, texts_path: Path) -> Path:
    texts = _read_jsonl(texts_path)
    models = sorted(d for d in root.iterdir() if d.is_dir())
    body = "\n".join(_model_table(root, m, texts) for m in models)
    html = (
        '<!DOCTYPE html>\n<html lang="ja">\n<head>\n<meta charset="utf-8">\n'
        "<title>OpenJTalk vs Mecari</title>\n"
        f"<style>{_STYLE}</style>\n</head>\n<body>\n"
        "<h1>OpenJTalk vs Mecari（既存モデルのまま入力を差し替え）</h1>\n"
        f"{body}\n</body>\n</html>\n"
    )
    out = root / "index.html"
    out.write_text(html, encoding="utf-8", newline="\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--texts", type=Path, required=True)
    args = ap.parse_args()
    print(build_page(args.root, args.texts))


if __name__ == "__main__":
    main()
