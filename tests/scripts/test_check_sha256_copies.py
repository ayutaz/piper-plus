"""Tests for scripts/check_sha256_copies.py (Issue #1083 items 1 and 7).

The gate compares every hex run in the tree with the SHA-256 values pinned in
docs/spec/model-sha256-manifest.toml. It reports a run that is close to a
pinned value but not equal (a truncated or mistyped copy, like the 61-char
``config_sha256`` once recorded by audio-mos-proxy.yml), a file that copies a
pinned value without being registered as a copy site, and a registered copy
site that still holds a value the manifest no longer pins.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_sha256_copies.py"

PINNED = "055a837f6b77294789f8600ec0d0d6183b128e99023dca20f20f7f662b881b8b"
OTHER_PINNED = "5fcef335c2bd69a4d2b5512e46d971427a653bf252097e2fb73618e7a584f331"
UNRELATED = "422f1ae452ade6f30a004d7e5c6a43195e4433bc370bf23fac9cc591f01a8898"


def _load_module():
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("check_sha256_copies", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def mod():
    return _load_module()


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    manifest = tmp_path / "docs" / "spec" / "model-sha256-manifest.toml"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(
        "[[models]]\n"
        'name = "m"\n'
        "[[models.artifacts]]\n"
        'filename = "a.onnx"\n'
        f'sha256 = "{OTHER_PINNED}"\n'
        "[[models.artifacts]]\n"
        'filename = "a.onnx.json"\n'
        f'sha256 = "{PINNED}"\n'
        "[[models.artifacts]]\n"
        'filename = "b.onnx"\n'
        'sha256 = "<computed-on-publish>"\n',
        encoding="utf-8",
    )
    for rel, text in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


def _run(mod, root: Path, copy_sites: dict[str, dict[str, str]] | None = None):
    return mod.check_tree(root, copy_sites=copy_sites or {})


def test_pinned_values_come_from_the_manifest(mod, tmp_path):
    root = _tree(tmp_path, {})
    assert mod.pinned_hashes(root / "docs/spec/model-sha256-manifest.toml") == {
        PINNED,
        OTHER_PINNED,
    }


def test_truncated_copy_is_reported_with_its_line(mod, tmp_path):
    # The Issue #1083 case: "f20" dropped from the middle, 61 chars left.
    truncated = PINNED.replace("f20", "", 1)
    assert len(truncated) == 61
    root = _tree(
        tmp_path,
        {"wf.yml": f'a: 1\nb: {{"config_sha256":"{truncated}"}}\n'},
    )
    errors = _run(mod, root)
    assert len(errors) == 1
    assert errors[0].startswith("wf.yml:2:")
    assert PINNED in errors[0]
    assert "61" in errors[0]


@pytest.mark.parametrize(
    "bad",
    [
        PINNED[:-1] + "0",  # last char mistyped
        "1" + PINNED[1:],  # first char mistyped
        PINNED + "ab",  # extended
        PINNED.upper()[:63],  # upper-case and truncated
    ],
)
def test_other_near_copies_are_reported(mod, tmp_path, bad):
    root = _tree(tmp_path, {"x.txt": f"sha = {bad}\n"})
    errors = _run(mod, root)
    assert len(errors) == 1, errors
    assert errors[0].startswith("x.txt:1:")


def test_exact_and_unrelated_values_pass_the_near_copy_check(mod, tmp_path):
    root = _tree(
        tmp_path,
        {
            "x.txt": f"{UNRELATED}\n{'a' * 40}\n{'b' * 128}\n",
            "registered.txt": f"{PINNED}\n",
        },
    )
    assert _run(mod, root, {"registered.txt": {}}) == []


def test_unregistered_copy_site_is_reported(mod, tmp_path):
    root = _tree(tmp_path, {"src/copy.js": f'const H = "{PINNED}";\n'})
    errors = _run(mod, root)
    assert errors == [
        "src/copy.js: copies a manifest SHA-256 but is not listed in COPY_SITES"
    ]


def test_dated_records_are_not_copy_sites(mod, tmp_path):
    root = _tree(
        tmp_path,
        {
            "docs/design/release-2026-10-10.md": f"{PINNED}\n",
            "CHANGELOG.md": f"{PINNED}\n",
        },
    )
    assert _run(mod, root) == []


def test_dated_records_still_get_the_near_copy_check(mod, tmp_path):
    root = _tree(tmp_path, {"docs/design/r.md": f"{PINNED[:60]}\n"})
    assert len(_run(mod, root)) == 1


def test_copy_site_with_a_stale_value_is_reported(mod, tmp_path):
    # A republish changed the manifest; this copy still holds the old bytes'
    # hash, which shares nothing with the new value.
    root = _tree(
        tmp_path,
        {"site.py": f'A = "{PINNED}"\nB = "{UNRELATED}"\n'},
    )
    errors = _run(mod, root, {"site.py": {}})
    assert errors == [
        f"site.py:2: {UNRELATED} is not pinned in the manifest "
        "(update the copy, or allow it in COPY_SITES with a reason)"
    ]


def test_allowed_non_manifest_value_passes(mod, tmp_path):
    root = _tree(
        tmp_path,
        {"site.py": f'A = "{PINNED}"\nB = "{UNRELATED}"\n'},
    )
    assert _run(mod, root, {"site.py": {UNRELATED: "whisper.cpp model"}}) == []


def test_allowed_value_that_no_longer_appears_is_reported(mod, tmp_path):
    root = _tree(tmp_path, {"site.py": f'A = "{PINNED}"\n'})
    errors = _run(mod, root, {"site.py": {UNRELATED: "whisper.cpp model"}})
    assert errors == [f"site.py: allowed value {UNRELATED} no longer appears"]


def test_copy_site_that_lost_every_pinned_value_is_reported(mod, tmp_path):
    root = _tree(tmp_path, {"site.py": "nothing here\n"})
    errors = _run(mod, root, {"site.py": {}})
    assert errors == ["site.py: listed in COPY_SITES but copies no manifest SHA-256"]


def test_missing_copy_site_is_reported(mod, tmp_path):
    root = _tree(tmp_path, {})
    errors = _run(mod, root, {"gone.py": {}})
    assert errors == ["gone.py: listed in COPY_SITES but does not exist"]


def test_lockfiles_and_binaries_are_skipped(mod, tmp_path):
    root = _tree(tmp_path, {"uv.lock": f"{PINNED[:60]}\n"})
    (root / "blob.bin").write_bytes(b"\x00" + PINNED[:60].encode())
    assert _run(mod, root) == []


def test_main_exit_codes(mod, tmp_path, capsys):
    root = _tree(tmp_path, {"x.txt": f"{PINNED[:63]}\n"})
    assert mod.main(["--root", str(root), "--no-copy-sites"]) == 1
    assert "x.txt:1:" in capsys.readouterr().err
    (root / "x.txt").write_text("fine\n", encoding="utf-8")
    assert mod.main(["--root", str(root), "--no-copy-sites"]) == 0


def test_main_reports_missing_manifest(mod, tmp_path):
    assert mod.main(["--root", str(tmp_path)]) == 2


def test_repository_passes(mod):
    assert mod.check_tree(REPO_ROOT, copy_sites=mod.COPY_SITES) == []


def test_copy_sites_name_a_reason_for_every_allowed_value(mod):
    for path, allowed in mod.COPY_SITES.items():
        for value, reason in allowed.items():
            assert len(value) == 64, (path, value)
            assert reason.strip(), (path, value)
