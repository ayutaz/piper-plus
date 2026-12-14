"""Tests for the A/B listening page builder."""

import json

from mecari_frontend.build_listening_page import build_page


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def test_build_page(tmp_path):
    root = tmp_path / "ab"
    texts = tmp_path / "texts.jsonl"
    _write_jsonl(
        texts,
        [
            {"id": "eval-001", "group": "eval", "text": "橋と箸<b>"},
            {"id": "eval-002", "group": "eval", "text": "missing audio"},
        ],
    )
    for frontend, toks in [("ojt", "h a [ sh i"), ("mecari-none", "h a sh i ]")]:
        d = root / "tsukuyomi" / frontend
        d.mkdir(parents=True)
        (d / "eval-001.wav").write_bytes(b"RIFF")
        _write_jsonl(d / "tokens.jsonl", [{"id": "eval-001", "tokens": toks.split()}])

    out = build_page(root, texts)

    assert out == root / "index.html"
    html = out.read_text(encoding="utf-8")
    assert "tsukuyomi" in html
    assert html.count("<audio") == 2
    assert 'src="tsukuyomi/ojt/eval-001.wav"' in html
    assert 'src="tsukuyomi/mecari-none/eval-001.wav"' in html
    assert "h a [ sh i" in html
    assert "橋と箸&lt;b&gt;" in html  # text is escaped
    assert "eval-002" in html  # rows without audio still listed
