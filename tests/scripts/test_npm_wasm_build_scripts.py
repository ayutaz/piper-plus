"""The npm ``build:wasm*`` scripts must build what the release CI builds.

``build-wasm-reusable.yml`` builds the four WASM variants that the npm package
ships.  ``src/wasm/openjtalk-web/package.json`` has one script per variant for
building them from a source checkout.  The two drifted: the scripts put
``--features <f>`` before wasm-pack's own ``--out-dir``.  wasm-pack 0.15.0 (the
version CI pins) hands everything from the first option it does not know to
``cargo build``, so cargo received ``--out-dir`` and stopped with "the
`--artifact-dir` flag is unstable".  The CI matrix passes cargo's options after
``--`` (or as the last arguments) and so kept working.

These tests pin each script to its matrix entry: the same cargo arguments,
wasm-pack's own options only before ``--``, the output in the same
``dist/<dist_subdir>``, and the ``.gitignore`` that wasm-pack writes removed
(it would make ``npm pack`` drop the directory; see
``scripts/check_npm_exports_shipped.py``).
"""

import json
import shlex
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = ROOT / "src" / "wasm" / "openjtalk-web"
CRATE_DIR = ROOT / "src" / "rust" / "piper-wasm"
WORKFLOW = ROOT / ".github" / "workflows" / "build-wasm-reusable.yml"

# Matrix entry name in build-wasm-reusable.yml -> npm script that builds it.
SCRIPT_FOR_VARIANT = {
    "multilingual": "build:wasm:multilingual",
    "ja-only": "build:wasm:ja",
    "ja-lite": "build:wasm:ja-lite",
    "multilingual-external": "build:wasm:multilingual-external",
}

# The only wasm-pack options a script may pass (before ``--``), and whether the
# option takes a value.  Everything for cargo goes after ``--``.
WASM_PACK_OPTIONS = {"--target": True, "--release": False, "--out-dir": True}


def _matrix():
    data = yaml.load(WORKFLOW.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    include = data["jobs"]["build"]["strategy"]["matrix"]["include"]
    return {entry["name"]: entry for entry in include}


def _scripts():
    package = json.loads((PKG_DIR / "package.json").read_text(encoding="utf-8"))
    return package["scripts"]


def _ci_cargo_args(features):
    """Arguments the CI step's ``wasm-pack build`` forwards to cargo."""
    tokens = shlex.split(features)
    if tokens and tokens[0] == "--":
        tokens = tokens[1:]
    return tokens


def _commands(script):
    return [shlex.split(part) for part in script.split("&&")]


def _parse_build(script):
    """Return (wasm-pack options, cargo args, out-dir, other commands)."""
    commands = _commands(script)
    assert commands[0] == ["cd", "../../rust/piper-wasm"], script
    builds = [c for c in commands if c[:2] == ["wasm-pack", "build"]]
    assert len(builds) == 1, script
    build = builds[0]
    rest = build[2:]
    if "--" in rest:
        split = rest.index("--")
        own, cargo = rest[:split], rest[split + 1 :]
    else:
        own, cargo = rest, []
    options = {}
    i = 0
    while i < len(own):
        name = own[i]
        assert name in WASM_PACK_OPTIONS, (
            f"{name!r} is not a wasm-pack option this script may pass before "
            f"'--'; wasm-pack 0.15.0 forwards it and everything after it to "
            f"cargo. Put cargo's options after '--': {script}"
        )
        if WASM_PACK_OPTIONS[name]:
            options[name] = own[i + 1]
            i += 2
        else:
            options[name] = True
            i += 1
    others = [c for c in commands[1:] if c is not build]
    return options, cargo, options.get("--out-dir"), others


def test_every_ci_variant_has_a_script():
    assert set(_matrix()) == set(SCRIPT_FOR_VARIANT)
    scripts = _scripts()
    for name in SCRIPT_FOR_VARIANT.values():
        assert name in scripts


def test_scripts_pass_the_ci_arguments_in_an_order_wasm_pack_accepts():
    matrix = _matrix()
    scripts = _scripts()
    for variant, script_name in SCRIPT_FOR_VARIANT.items():
        options, cargo, _, _ = _parse_build(scripts[script_name])
        assert options.get("--target") == "web", script_name
        assert options.get("--release") is True, script_name
        assert cargo == _ci_cargo_args(matrix[variant]["features"]), script_name


def test_scripts_write_where_ci_puts_the_variant():
    matrix = _matrix()
    scripts = _scripts()
    for variant, script_name in SCRIPT_FOR_VARIANT.items():
        _, _, out_dir, _ = _parse_build(scripts[script_name])
        assert out_dir is not None, script_name
        # wasm-pack resolves --out-dir against the crate directory (the cd).
        resolved = (CRATE_DIR / out_dir).resolve()
        expected = (PKG_DIR / "dist" / matrix[variant]["dist_subdir"]).resolve()
        assert resolved == expected, script_name
        # One spelling for every script, the one CI's `mv` uses.
        assert out_dir == f"../../wasm/openjtalk-web/dist/{matrix[variant]['dist_subdir']}"


def test_scripts_remove_the_gitignore_wasm_pack_writes():
    # CI runs `rm -f pkg/.gitignore`; without it npm packs 0 files from the
    # directory (scripts/check_npm_exports_shipped.py).
    scripts = _scripts()
    for script_name in SCRIPT_FOR_VARIANT.values():
        _, _, out_dir, others = _parse_build(scripts[script_name])
        assert ["rm", "-f", f"{out_dir}/.gitignore"] in others, script_name


def test_no_other_script_runs_wasm_pack():
    # Any other build:wasm* script is an alias of a variant script, so it
    # cannot drift from CI on its own.  `build:wasm` builds the variant that
    # dist/rust-wasm (exports "./wasm/multilingual") holds.
    scripts = _scripts()
    variant_scripts = set(SCRIPT_FOR_VARIANT.values())
    for name, script in scripts.items():
        if name in variant_scripts:
            continue
        assert "wasm-pack" not in script, name
    assert scripts["build:wasm"] == "npm run build:wasm:multilingual"
