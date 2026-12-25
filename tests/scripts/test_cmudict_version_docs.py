"""The documented CMU Pronouncing Dictionary version matches the bundled data.

The JSON mirrors (``src/rust/piper-plus-g2p/data/cmudict_data.json`` and its
byte copies) are generated from g2p-en's cmudict accessor, which reads the
NLTK ``cmudict`` corpus. That corpus is ``cmudict.0.7a`` (its README header,
Copyright 1993-2008, 123,455 distinct words). The spec and the license
notices used to call it ``0.7b`` (Copyright 1993-2015), a later release with
a different word list and license text (Issue #1084, item 10).

This test reads the real repository files: the spec's ``canonical_version``
must be ``0.7a``, and every tracked doc that names a cmudict version must
name that same version.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC = REPO_ROOT / "docs" / "spec" / "dictionary-versions.toml"
JSON_MIRROR = REPO_ROOT / "src" / "rust" / "piper-plus-g2p" / "data" / "cmudict_data.json"

# The NLTK cmudict corpus (= cmudict.0.7a) has this many distinct words.
NLTK_CMUDICT_0_7A_WORDS = 123_455

# "cmudict.0.7b", "cmudict 0.7b", "Dictionary v0.7b", "Dictionary\n0.7b".
VERSION_RE = re.compile(
    r"(?:cmudict[ .]|Pronouncing Dictionary\s+v?)(0\.7[a-z])",
    re.IGNORECASE,
)

# Text the bump procedure uses as a hypothetical example, not a claim about
# the bundled data.
EXAMPLE_RE = re.compile(r"cmudict 0\.7[a-z] → 0\.7[a-z]")


def _spec_cmudict() -> dict:
    with SPEC.open("rb") as fh:
        return tomllib.load(fh)["english"]["cmudict"]


def test_spec_names_the_nltk_release() -> None:
    cmudict = _spec_cmudict()
    assert cmudict["canonical_version"] == "0.7a"
    assert cmudict["copyright_years"] == "1993-2008"


def test_json_mirror_has_the_nltk_word_count() -> None:
    data = json.loads(JSON_MIRROR.read_text(encoding="utf-8"))
    assert len(data) == NLTK_CMUDICT_0_7A_WORDS


def test_every_doc_names_the_spec_version() -> None:
    canonical = _spec_cmudict()["canonical_version"]
    tracked = subprocess.run(
        ["git", "ls-files", "*.md", "*.toml", "*.js"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    wrong: list[str] = []
    for rel in tracked:
        if "node_modules" in rel:
            continue
        text = (REPO_ROOT / rel).read_text(encoding="utf-8", errors="replace")
        text = EXAMPLE_RE.sub("", text)
        for match in VERSION_RE.finditer(text):
            if match.group(1) != canonical:
                line = text.count("\n", 0, match.start()) + 1
                wrong.append(f"{rel}:{line}: {match.group(0)!r}")
    assert not wrong, f"cmudict version is not {canonical}:\n" + "\n".join(wrong)
