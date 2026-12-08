"""No active WASM runtime, demo, package or Pages bundle depends on eSpeak (#997).

The browser runtime phonemizes with the Rust WASM G2P and `@piper-plus/g2p`.
The tracked eSpeak NG build (GPL), its download/build scripts and the demos
named after it were leftovers. These tests keep them from coming back:

* the gate script itself (`scripts/check_wasm_no_espeak.py`), on small trees;
* the source directories the Pages workflow copies into its bundle;
* every tracked file of the WASM packages, minus history kept on purpose;
* the deploy workflow, which must run the gate on the assembled bundle.

The npm tarball is checked from `npm pack --dry-run` in
`src/wasm/openjtalk-web/test/js/test-npm-package.js`.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_wasm_no_espeak.py"
WEB = ROOT / "src" / "wasm" / "openjtalk-web"
DEPLOY_WORKFLOW = ROOT / ".github" / "workflows" / "deploy-webassembly-demo.yml"

# What `deploy-webassembly-demo.yml` copies into `deploy/` from the checkout.
# `dist/rust-wasm` is build output and is checked by the workflow step itself.
PAGES_SOURCES = [
    "src/wasm/openjtalk-web/test/multilingual-demo",
    "src/wasm/openjtalk-web/src",
    "src/wasm/openjtalk-web/assets",
    "src/wasm/openjtalk-web/models",
    "src/wasm/g2p/src",
    "src/wasm/g2p/data",
]

# Tracked WASM package trees that must not carry eSpeak assets or loaders.
TRACKED_ROOTS = ["src/wasm/openjtalk-web", "src/wasm/g2p", "src/rust/piper-wasm"]

# Files that may name the removed assets, with the reason.
TRACKED_ALLOWLIST = {
    # Release history of the npm package: describes what was removed and when.
    "src/wasm/openjtalk-web/CHANGELOG.md",
    # Migration guide: tells users of the removed eSpeak API what replaces it.
    "src/wasm/openjtalk-web/MIGRATION.md",
    # The npm package test asserts these names are NOT shipped, so it spells them.
    "src/wasm/openjtalk-web/test/js/test-npm-package.js",
}


def load_checker():
    spec = importlib.util.spec_from_file_location("check_wasm_no_espeak", SCRIPT)
    assert spec and spec.loader, f"{SCRIPT} is missing"
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# The gate on small trees
# ---------------------------------------------------------------------------


def test_flags_espeak_file_and_directory_names(tmp_path):
    checker = load_checker()
    write(tmp_path / "dist/espeak-ng/worker.js", "// worker\n")
    write(tmp_path / "multilingual-demo/piper-espeak-english.html", "<html></html>\n")
    write(tmp_path / "scripts/setup-eSpeak.sh", "#!/bin/sh\n")

    problems = checker.check_tree(tmp_path)

    assert any("dist/espeak-ng/worker.js" in p for p in problems)
    assert any("multilingual-demo/piper-espeak-english.html" in p for p in problems)
    assert any("scripts/setup-eSpeak.sh" in p for p in problems)


def test_flags_references_that_load_espeak(tmp_path):
    checker = load_checker()
    write(tmp_path / "a.html", '<script src="dist/espeakng.js"></script>\n')
    write(tmp_path / "b.js", "tts = new eSpeakNG('js/espeakng.worker.js');\n")
    write(tmp_path / "c.html", '<a href="piper-espeak-complete.html">old demo</a>\n')
    write(tmp_path / "d.js", 'import x from "https://unpkg.com/espeak-ng@1.0.0/x.js";\n')
    write(tmp_path / "e.sh", "cp -r dist/espeak-ng/ deploy/\n")

    problems = checker.check_tree(tmp_path)

    for name in ("a.html", "b.js", "c.html", "d.js", "e.sh"):
        assert any(p.startswith(name + ":") for p in problems), (name, problems)


def test_allows_statements_of_absence_and_model_config_fields(tmp_path):
    checker = load_checker()
    # The G2P docs say it works without eSpeak; model configs keep the
    # upstream Piper `espeak.voice` field; `createSpeakerFeeds` contains the
    # letters "eSpeak". None of these load eSpeak.
    write(tmp_path / "index.js", "// 8 languages without eSpeak-ng dependency.\n")
    write(tmp_path / "en.js", "// stress is removed to match espeak-ng behavior.\n")
    write(tmp_path / "model.onnx.json", '{"espeak": {"voice": "ja"}}\n')
    write(tmp_path / "feeds.js", "Object.assign(feeds, createSpeakerFeeds(ort));\n")
    write(tmp_path / "README.md", "| espeak-ng dependency | None (GPL-free) |\n")
    (tmp_path / "model.onnx").write_bytes(b"\x00espeakng\xff\xfe")

    assert checker.check_tree(tmp_path) == []


def test_cli_exit_codes(tmp_path):
    clean = tmp_path / "clean"
    write(clean / "index.html", "<html></html>\n")
    dirty = tmp_path / "dirty"
    write(dirty / "espeakng.js", "function eSpeakNG() {}\n")

    def run(*args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    assert run(str(clean)).returncode == 0
    result = run(str(dirty))
    assert result.returncode == 1
    assert "espeakng.js" in result.stdout
    assert run().returncode == 2
    assert run(str(tmp_path / "missing")).returncode == 2


# ---------------------------------------------------------------------------
# The real tree
# ---------------------------------------------------------------------------


def test_pages_bundle_sources_have_no_espeak():
    checker = load_checker()
    problems = []
    for rel in PAGES_SOURCES:
        path = ROOT / rel
        assert path.is_dir(), f"{rel} no longer exists; update PAGES_SOURCES"
        problems += [f"{rel}/{p}" for p in checker.check_tree(path)]
    assert problems == []


def test_tracked_wasm_packages_have_no_espeak():
    checker = load_checker()
    # Tracked plus new (not ignored) files, as they are on disk: a path the
    # index still lists but the working tree has deleted is not checked.
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *TRACKED_ROOTS],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    files = [
        f
        for f in dict.fromkeys(listed.split("\0"))
        if f and f not in TRACKED_ALLOWLIST and (ROOT / f).is_file()
    ]
    assert files, "git ls-files returned nothing"

    problems = []
    for rel in files:
        problems += checker.check_file(ROOT / rel, rel)
    assert problems == []


def test_allowlisted_files_still_exist():
    missing = [rel for rel in TRACKED_ALLOWLIST if not (ROOT / rel).is_file()]
    assert missing == []


def test_deploy_workflow_gates_the_bundle_before_upload():
    data = yaml.load(DEPLOY_WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    steps = data["jobs"]["build"]["steps"]
    runs = [step.get("run", "") for step in steps]
    names = [step.get("name", "") for step in steps]

    gate = [i for i, run in enumerate(runs) if "scripts/check_wasm_no_espeak.py deploy" in run]
    assert gate, "the deploy workflow does not run scripts/check_wasm_no_espeak.py on deploy/"
    prepare = names.index("Prepare deployment directory")
    upload = next(i for i, s in enumerate(steps) if "upload-pages-artifact" in s.get("uses", ""))
    assert prepare < gate[0] < upload

    # A change to the gate must re-run the workflow (check_trigger_coverage).
    assert "scripts/check_wasm_no_espeak.py" in data["on"]["push"]["paths"]
