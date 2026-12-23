"""Keep the Clang module name of each Apple xcframework in step with SwiftPM.

A SwiftPM ``binaryTarget`` is imported under the module name its
``module.modulemap`` declares, not under the target name. Package.swift names
the engine binary target ``PiperPlusBinary`` and Sources/PiperPlus imports
``PiperPlusBinary``, so the modulemap that cmake/PiperPlusShared.cmake writes
must say ``module PiperPlusBinary``. v2.1.0 shipped ``module PiperPlus``, which
no Swift code could import and which clashed with the ``PiperPlus`` wrapper
target.

The G2P xcframework already follows this shape (``module PiperPlusG2PBinary``
in the release-shared-lib.yml heredoc); both products are checked the same way.
"""

import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
CMAKE = ROOT / "cmake/PiperPlusShared.cmake"
WORKFLOW = ROOT / ".github/workflows/release-shared-lib.yml"
PACKAGE = ROOT / "Package.swift"

MODULE_DECL = re.compile(r"^\s*module\s+(\w+)\s*\{", re.MULTILINE)


def _read(path):
    return path.read_text(encoding="utf-8")


def _first_module(text, where):
    match = MODULE_DECL.search(text)
    assert match, f"no `module <Name> {{` declaration in {where}"
    return match.group(1)


def engine_modulemap_module():
    """Module name in the modulemap the iOS branch of the cmake file writes."""
    text = _read(CMAKE)
    match = re.search(
        r'file\(WRITE\s+"\$\{CMAKE_BINARY_DIR\}/module\.modulemap"\s*"(.*?)"\)',
        text,
        re.DOTALL,
    )
    assert match, f"no file(WRITE .../module.modulemap ...) in {CMAKE.name}"
    return _first_module(match.group(1), CMAKE.name)


def g2p_modulemap_module():
    """Module name in the heredoc the G2P slice step of the workflow writes."""
    text = _read(WORKFLOW)
    match = re.search(
        r"cat > g2p-slice-out/include/module\.modulemap <<'EOF'\n(.*?)\n\s*EOF\n",
        text,
        re.DOTALL,
    )
    assert match, f"no G2P module.modulemap heredoc in {WORKFLOW.name}"
    return _first_module(match.group(1), f"{WORKFLOW.name} (G2P heredoc)")


def binary_targets():
    """Map each binaryTarget name in Package.swift to its download URL."""
    # The URLs interpolate `\(version)`, so the block cannot be cut at `)`.
    text = _read(PACKAGE)
    targets = dict(
        re.findall(r'\.binaryTarget\(\s*name:\s*"(\w+)",\s*url:\s*"([^"]+)"', text)
    )
    assert len(targets) == text.count(".binaryTarget("), (
        "every binaryTarget in Package.swift must start with name: then url:"
    )
    return targets


def swift_target_names():
    # A declaration goes on after its name; a dependency `.target(name: "X")`
    # closes right after it.
    return set(re.findall(r'\.target\(\s*name:\s*"(\w+)"\s*,', _read(PACKAGE)))


def swift_imports(directory):
    imports = set()
    for source in sorted((ROOT / directory).glob("*.swift")):
        imports.update(
            re.findall(r"^\s*(?:@_exported\s+)?import\s+(\w+)", _read(source), re.M)
        )
    return imports


PRODUCTS = [
    pytest.param(
        engine_modulemap_module,
        "libpiper_plus-ios-",
        "Sources/PiperPlus",
        id="engine",
    ),
    pytest.param(
        g2p_modulemap_module,
        "libpiper_plus_g2p-apple-",
        "Sources/PiperPlusG2P",
        id="g2p",
    ),
]


def _binary_target_for(asset_prefix):
    matches = [
        name for name, url in binary_targets().items() if f"/{asset_prefix}" in url
    ]
    assert len(matches) == 1, (
        f"expected one binaryTarget downloading {asset_prefix}*, got {matches}"
    )
    return matches[0]


@pytest.mark.parametrize(("modulemap_module", "asset_prefix", "sources"), PRODUCTS)
def test_modulemap_module_matches_binary_target(modulemap_module, asset_prefix, sources):
    assert modulemap_module() == _binary_target_for(asset_prefix)


@pytest.mark.parametrize(("modulemap_module", "asset_prefix", "sources"), PRODUCTS)
def test_wrapper_imports_the_modulemap_module(modulemap_module, asset_prefix, sources):
    module = modulemap_module()
    imports = swift_imports(sources)
    assert module in imports, (
        f"{sources}/*.swift imports {sorted(imports)}, "
        f"but the xcframework module is {module}"
    )


@pytest.mark.parametrize(("modulemap_module", "asset_prefix", "sources"), PRODUCTS)
def test_modulemap_module_does_not_clash_with_a_swift_target(
    modulemap_module, asset_prefix, sources
):
    module = modulemap_module()
    assert module not in swift_target_names(), (
        f"the xcframework module {module} has the name of a Swift target in "
        "Package.swift; the wrapper target and the binary module would clash"
    )


def test_engine_slice_ships_the_cmake_modulemap():
    # The engine modulemap must come from the cmake file checked above, not
    # from a second copy in the workflow that could drift.
    text = _read(WORKFLOW)
    assert "cp build-ios/module.modulemap slice-out/include/" in text
    assert "slice-out/include/module.modulemap <<" not in text.replace(
        "g2p-slice-out", ""
    )
