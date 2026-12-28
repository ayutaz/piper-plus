#!/usr/bin/env python3
"""C++ build pipeline / GitHub Actions / 各ランタイム依存ファイルの ORT
バージョン整合性 lint。

Issue #383 follow-up で ORT 1.17.0 → 1.20.0 に上げた際、6 ファイル + sha256
を同時更新する必要があり、`build-piper.yml` の URL を取りこぼす実例が
あった。Issue #372 follow-up で、各ランタイム ecosystem (Python / C# / Go
/ WASM) の floor pin が canonical を下回らないことも CI gate に組み込む。

正本 (Source of truth): ``cmake/OnnxRuntime.cmake`` の
``set(ONNXRUNTIME_VERSION "X.Y.Z")``。

検査対象 (2 種類):

1. **Exact-match group** — canonical と完全一致するべき (C++ パイプライン
    の hard-coded URL / env / cache key / Dockerfile)。drift があれば fail。

    * ``cmake/find_onnxruntime_windows.cmake`` (Windows pre-built)
    * ``.github/workflows/release-shared-lib.yml`` (iOS xcframework + Android release)
    * ``.github/workflows/release-kotlin-g2p.yml`` (Kotlin G2P AAR release)
    * ``.github/workflows/kotlin-g2p-ci.yml`` (Kotlin G2P PR CI)
    * ``.github/workflows/build-piper.yml`` (Linux/macOS source build)
    * ``.github/workflows/_build-test-cpp.yml`` (Linux/macOS arm64/x86_64/Windows pre-built)
    * ``.github/workflows/bundle-size-gate.yml`` (Android shared lib build for AAR size measure)
    * ``.github/workflows/cpp-abi-check.yml`` (C ABI check, NuGet package; Issue #1048)
    * ``.github/actions/build-cli/action.yml`` (the C++ CLI that
      multi-runtime-rtf.yml, public-base-runtime.yml and cli-help-extract.yml
      build; multi-runtime-rtf.yml pinned it in its own C++ step before)
    * ``docker/cpp-dev/Dockerfile`` (CPU-only dev image; Issue #372)
    * ``scripts/build_ort_armv7.sh`` (armv7 release fallback NuGet headers; Issue #1048)

    Every target must yield **at least one** version (Issue #1048). A target
    whose pins all moved to a shape no pattern knows (as the NuGet
    ``install_onnxruntime_nuget.sh X.Y.Z`` form did) used to print
    ``(no matches)`` and pass.

2. **Floor-check group** — canonical より低い floor pin は禁止 (Issue
    #372 Option C 方針)。pinned version の場合も canonical 以上を要求。

    * ``src/python/pyproject.toml`` (train / inference / inference-gpu extras)
    * ``src/python_run/pyproject.toml`` (runtime CPU/GPU extras)
    * ``src/python_run/requirements_gpu.txt`` (runtime GPU)
    * ``src/csharp/PiperPlus.{Core,Cli,Cli.Tests,Core.Tests,Bench}.csproj``
    * ``src/go/go.mod``
    * ``src/wasm/openjtalk-web/package.json`` (peerDependencies)

3. **Go shared-library group** (Issue #1133) — the Go runtime does not get
    ORT from a package manager: ``onnxruntime_go`` (floor group, ``go.mod``)
    dlopens the ORT shared library that CI and the Docker image download from
    the official NuGet package. That version is written out in six places.
    Source of truth: ``env.ORT_VERSION`` of ``.github/workflows/go-ci.yml``.

    * ``.github/workflows/go-ci.yml`` (source; Go unit / integration CI)
    * ``.github/workflows/runtime-parity-deep.yml`` (top-level ``ORT_VERSION``)
    * ``.github/workflows/public-base-runtime.yml`` (top-level ``ORT_VERSION``)
    * ``.github/workflows/multi-runtime-rtf.yml`` — only the
      ``Download ONNX Runtime for Go`` step
    * ``.github/workflows/onnx-released-runtime.yml`` (top-level
      ``ORT_VERSION``; the released Go CLI, #1442)
    * ``src/go/docker/Dockerfile`` (``ARG ORT_VERSION``)

    Every site must yield exactly the source version, the source must be
    ``>= canonical``, and ``scripts/install_onnxruntime_nuget.sh`` must carry
    a SHA-512 for ``<source>:linux-x64`` (the six sites download that RID;
    a version without one passes a looser gate and fails CI at download
    time). A site that yields no version fails, as in the groups above.

検査範囲外:

* Rust ``src/rust/piper-core/Cargo.toml`` の ``ort`` Rust package
    — ``ort`` のバージョンは upstream ORT と 1:1 対応せず (RC 系列の
    ``2.0.0-rc.X`` は ORT 1.20 系をラップ)、また stable 版が未公開
    (2026-05 時点)。``docs/reference/ort-versions.md`` で別途トラッキング。
* ``docs/`` (history を含むため自動検査せず、人間がレビューする)

Usage:

    python scripts/check_ort_versions.py            # check (CI 用)
    python scripts/check_ort_versions.py --verbose  # 抽出した全 version を表示

Exit codes:

* 0: すべて canonical / floor / Go shared-library の条件を満たす
* 1: 1 つ以上で drift / floor 違反を検出
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from platform_utils import force_utf8_output


force_utf8_output()

# Files this gate reads (Issue #1053). The trigger-coverage gate requires the
# hook's files: and the paths: of each workflow that runs this gate to match
# them, and the gate-inputs audit test runs this script and fails on a
# tracked file it opens that is not declared here.
INPUTS = (
    "cmake/OnnxRuntime.cmake",
    # Extensionless, so the literal-path scan does not see them.
    "docker/cpp-dev/Dockerfile",
    "src/go/docker/Dockerfile",
    # check_ort_cache_callers scans every workflow and composite action.
    ".github/workflows/*.yml",
    ".github/actions/*/action.yml",
)
CMAKE_FILE = Path("cmake/OnnxRuntime.cmake")

# ---------------------------------------------------------------------------
# Exact-match group: canonical と完全一致を要求 (C++ パイプライン)
# ---------------------------------------------------------------------------

TARGETS: list[Path] = [
    Path("cmake/find_onnxruntime_windows.cmake"),
    Path(".github/workflows/release-shared-lib.yml"),
    Path(".github/workflows/release-kotlin-g2p.yml"),
    Path(".github/workflows/kotlin-g2p-ci.yml"),
    Path(".github/workflows/build-piper.yml"),
    Path(".github/workflows/_build-test-cpp.yml"),
    Path(".github/workflows/bundle-size-gate.yml"),
    Path(".github/workflows/cpp-abi-check.yml"),
    # The shared ORT download cache it saves must match what the readers pin.
    Path(".github/workflows/cache-warm.yml"),
    # The C++ CLI build shared by multi-runtime-rtf.yml, public-base-runtime.yml
    # and cli-help-extract.yml.
    Path(".github/actions/build-cli/action.yml"),
    Path("docker/cpp-dev/Dockerfile"),
    Path("scripts/build_ort_armv7.sh"),
]

# Targets where only one GitHub Actions step belongs to the exact-match
# group: {path: step name}. The rest of the file is not scanned. A step that
# cannot be found is a hard failure (a rename must not empty the scope).
# Empty today: multi-runtime-rtf.yml, whose C++ step was scoped here, now
# builds its C++ CLI through ./.github/actions/build-cli (a whole target).
TARGET_SCOPES: dict[Path, str] = {}

# Patterns that should always reference the canonical C++ ORT version.
# We scan generously and intersect against an "ORT context" check —
# isolated `1.20.0` strings unrelated to ORT (e.g. unrelated tool
# versions) are not matched because the patterns explicitly include
# `onnxruntime`, `ONNXRUNTIME_VERSION`, or the Microsoft download URLs.
VERSION_PATTERNS: list[re.Pattern[str]] = [
    # set(ONNXRUNTIME_VERSION "1.20.0") — CMake
    re.compile(r'set\s*\(\s*ONNXRUNTIME_VERSION\s+"(\d+\.\d+\.\d+)"\s*\)'),
    # ONNXRUNTIME_VERSION: "1.20.0" — GitHub Actions env
    re.compile(r'ONNXRUNTIME_VERSION\s*:\s*"(\d+\.\d+\.\d+)"'),
    # GitHub releases URL
    re.compile(
        r"github\.com/microsoft/onnxruntime/releases/download/v(\d+\.\d+\.\d+)/"
    ),
    # archive file names: onnxruntime-{linux,osx,win}-*-1.20.0.{tgz,zip}
    # The arch segment allows hyphens (e.g. ``x64-gpu``) so suffix variants
    # such as ``onnxruntime-linux-x64-gpu-1.20.0.tgz`` (GPU build) or
    # ``onnxruntime-win-x64-cuda-1.20.0.zip`` are still picked up by the
    # gate; otherwise a workflow could drift on a GPU/CUDA archive name
    # while keeping the surrounding ``vX.Y.Z`` URL aligned.
    re.compile(r"onnxruntime-(?:linux|osx|win|android)-[a-z0-9_-]+-(\d+\.\d+\.\d+)"),
    # Microsoft CDN pod-archive
    re.compile(r"download\.onnxruntime\.ai/pod-archive-onnxruntime-c-(\d+\.\d+\.\d+)"),
    # Maven Central onnxruntime-android/<version>/onnxruntime-android-<version>.aar
    re.compile(
        r"/onnxruntime-android/(\d+\.\d+\.\d+)/onnxruntime-android-(\d+\.\d+\.\d+)\.aar"
    ),
    # Cache keys like `onnxruntime-1.20.0-v3`
    re.compile(r'onnxruntime[-_](\d+\.\d+\.\d+)(?:[-_]|"|$|\s|/)'),
    # Issue #1048: NuGet package shapes. The C++ test / dev pipelines moved
    # to the official NuGet package and none of the patterns above matched.
    #   bash scripts/install_onnxruntime_nuget.sh 1.20.0 linux-x64 /tmp/ort
    re.compile(r'install_onnxruntime_nuget\.sh\s+["\']?(\d+\.\d+\.\d+)'),
    #   microsoft.ml.onnxruntime.1.20.0.nupkg
    #   https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.20.0/...
    re.compile(r"microsoft\.ml\.onnxruntime[./](\d+\.\d+\.\d+)", re.IGNORECASE),
    #   ORT_VERSION=1.20.0 (shell / Dockerfile ARG / ENV) or ORT_VERSION: '1.20.0'
    re.compile(r'\bORT_VERSION\s*[=:]\s*["\']?(\d+\.\d+\.\d+)'),
    #   libonnxruntime.so.1.20.0 / libonnxruntime.1.20.0.dylib
    re.compile(r"libonnxruntime\.(?:so\.)?(\d+\.\d+\.\d+)"),
    # Issue #1099: a literal version passed to the shared download cache
    #   uses: ./.github/actions/ort-cache
    #   with:
    #     version: '1.20.0'
    # Only the indented lines of the same step are read (a line starting a
    # new `- ` step ends the search). The usual shape passes
    # ${{ env.ONNXRUNTIME_VERSION }}, which the env pattern above covers.
    re.compile(
        r"actions/ort-cache[ \t]*\n(?:[ \t]+(?![ \t])(?!- )[^\n]*\n){0,8}?"
        r"[ \t]+version:[ \t]*[\"']?(\d+\.\d+\.\d+)"
    ),
]

# Issue #1099: every workflow that downloads ORT through the shared cache
# composite pins the version it asks for, so it must be an exact-match target;
# otherwise a version drift there (and in cache-warm.yml, which saves the
# entries) would pass unseen. A composite action that calls it (build-cli)
# pins a version just the same.
WORKFLOW_DIR = Path(".github/workflows")
ACTION_DIR = Path(".github/actions")
ORT_CACHE_USES_RE = re.compile(
    r"^[ \t-]*uses:[ \t]*\./(?:[^/\s]+/)*?\.github/actions/ort-cache[ \t]*$", re.M
)


def check_ort_cache_callers(targets: list[Path]) -> list[str]:
    """Workflows and composite actions that use ./.github/actions/ort-cache
    but are not in ``targets`` (TARGETS, or GO_SHARED_LIB_TARGETS for the Go
    shared library that go-ci.yml / runtime-parity-deep.yml fetch through the
    same cache)."""
    known = {Path(t).as_posix() for t in targets}
    callers = [
        *sorted(WORKFLOW_DIR.glob("*.y*ml")),
        *sorted(ACTION_DIR.glob("*/action.y*ml")),
    ]
    return [
        f"{path.as_posix()}: uses ./.github/actions/ort-cache but is not in "
        "TARGETS or GO_SHARED_LIB_TARGETS in scripts/check_ort_versions.py, so "
        "its ORT version is not checked"
        for path in callers
        if ORT_CACHE_USES_RE.search(path.read_text(encoding="utf-8"))
        and path.as_posix() not in known
    ]

# ---------------------------------------------------------------------------
# Floor-check group: canonical 以上を要求 (Issue #372 Option C)
# ---------------------------------------------------------------------------

# Each ecosystem has its own version-spec syntax. Regex captures the
# package name (``pkg``) and the LOWER-BOUND version (``ver``) via named
# groups so the floor check can attribute violations to a specific
# dependency line regardless of attribute order (csproj XML) or
# operator (==, >=, ~=, ^, ~, exact pin).
#
# We deliberately capture only operators that constrain the LOW end of
# the resolvable range. ``<`` / ``<=`` are upper bounds and a `<1.20.0`
# pin can still resolve to a very old release, so a separate gate would
# be needed to detect those (out of scope for Issue #372 — none of the
# tracked files use upper-bound-only specs today).
FLOOR_PATTERNS_BY_ECOSYSTEM: dict[str, list[re.Pattern[str]]] = {
    # PEP 508 / pip requirements:
    #   onnxruntime>=1.20.0 / onnxruntime-gpu>=1.20.0,<2 (range)
    #   onnxruntime==1.20.0 (exact pin)
    #   onnxruntime~=1.20.0 (compatible release: >=1.20.0, <1.21.0)
    # Also matches setup.py extras_require strings like
    # "onnxruntime-gpu>=1.20.0,<2".
    "python": [
        re.compile(
            r"\b(?P<pkg>onnxruntime(?:-gpu)?)\s*(?:==|>=|~=)\s*(?P<ver>\d+(?:\.\d+){0,2})"
        ),
    ],
    # C# csproj: <PackageReference Include="Microsoft.ML.OnnxRuntime[.Managed]" Version="X.Y.Z" />
    # XML attribute order is NOT semantically significant. Accept both
    # ``Include`` first and ``Version`` first orderings so a future
    # csproj edit (or tooling that reorders attributes) cannot bypass
    # the gate.
    "csharp": [
        # Include then Version
        re.compile(
            r"<PackageReference\b[^>]*?"
            r'Include="(?P<pkg>Microsoft\.ML\.OnnxRuntime(?:\.Managed)?)"'
            r"[^>]*?"
            r'Version="(?P<ver>\d+\.\d+\.\d+)"'
        ),
        # Version then Include (attribute order swapped)
        re.compile(
            r"<PackageReference\b[^>]*?"
            r'Version="(?P<ver>\d+\.\d+\.\d+)"'
            r"[^>]*?"
            r'Include="(?P<pkg>Microsoft\.ML\.OnnxRuntime(?:\.Managed)?)"'
        ),
    ],
    # Go go.mod: github.com/yalue/onnxruntime_go vX.Y.Z
    "go": [
        re.compile(
            r"(?P<pkg>github\.com/yalue/onnxruntime_go)\s+v(?P<ver>\d+\.\d+\.\d+)"
        ),
    ],
    # npm package.json peerDependencies. Accept the four common range
    # specifiers + bare exact pins:
    #   "onnxruntime-web": ">=1.20.0"  (range)
    #   "onnxruntime-web": "^1.21.0"   (caret: >=1.21.0, <2.0.0)
    #   "onnxruntime-web": "~1.21.0"   (tilde: >=1.21.0, <1.22.0)
    #   "onnxruntime-web": "1.21.0"    (exact pin)
    "npm": [
        re.compile(
            r'"(?P<pkg>onnxruntime-web)"\s*:\s*"(?:>=|\^|~)?\s*(?P<ver>\d+\.\d+\.\d+)"'
        ),
    ],
}

FLOOR_TARGETS: list[tuple[Path, str]] = [
    # Python (training + runtime)
    (Path("src/python/pyproject.toml"), "python"),
    (Path("src/python_run/pyproject.toml"), "python"),
    (Path("src/python_run/requirements_gpu.txt"), "python"),
    # NOTE: `src/python_run/setup.py` is deliberately absent. It stopped
    # declaring dependencies in Issue #418 — it now reads requirements.txt
    # into `install_requires` — so it carried no ORT pin to check and the
    # gate printed `(no matches)` on every run while still passing. The
    # floor loop below now treats an empty target as a hard failure.
    # C# (Core + CLI + tests + bench)
    (Path("src/csharp/PiperPlus.Core/PiperPlus.Core.csproj"), "csharp"),
    (Path("src/csharp/PiperPlus.Cli/PiperPlus.Cli.csproj"), "csharp"),
    (Path("src/csharp/PiperPlus.Cli.Tests/PiperPlus.Cli.Tests.csproj"), "csharp"),
    (Path("src/csharp/PiperPlus.Core.Tests/PiperPlus.Core.Tests.csproj"), "csharp"),
    (Path("src/csharp/PiperPlus.Bench/PiperPlus.Bench.csproj"), "csharp"),
    # Go
    (Path("src/go/go.mod"), "go"),
    # JS/WASM
    (Path("src/wasm/openjtalk-web/package.json"), "npm"),
]

# ---------------------------------------------------------------------------
# Go shared-library group: the six sites must agree (Issue #1133)
# ---------------------------------------------------------------------------

# Source of truth for the ORT shared library the Go runtime loads. The other
# sites follow it (runtime-parity-deep.yml says so in its own comment).
GO_SHARED_LIB_SOURCE = Path(".github/workflows/go-ci.yml")

GO_SHARED_LIB_TARGETS: list[Path] = [
    GO_SHARED_LIB_SOURCE,
    Path(".github/workflows/runtime-parity-deep.yml"),
    Path(".github/workflows/public-base-runtime.yml"),
    Path(".github/workflows/multi-runtime-rtf.yml"),
    Path(".github/workflows/onnx-released-runtime.yml"),
    Path("src/go/docker/Dockerfile"),
]

# Same meaning as TARGET_SCOPES. Only the Go step of multi-runtime-rtf.yml is
# read, so an ORT pin added to another of its steps is not taken for the Go
# version.
GO_SHARED_LIB_SCOPES: dict[Path, str] = {
    Path(".github/workflows/multi-runtime-rtf.yml"): "Download ONNX Runtime for Go",
}

# The NuGet download script refuses any version:RID it has no SHA-512 for.
NUGET_INSTALL_SCRIPT = Path("scripts/install_onnxruntime_nuget.sh")
GO_SHARED_LIB_RID = "linux-x64"
_NUGET_CASE_LABEL_RE = re.compile(r"(\d+\.\d+\.\d+):([a-z0-9-]+)")


def parse_version(v: str) -> tuple[int, ...]:
    """Parse a SemVer-ish string into a tuple for ordered comparison.

    Strips a leading ``v`` and any pre-release / build-metadata suffix.
    Pads short versions (e.g. ``1.20`` → ``(1, 20, 0)``) so they compare
    consistently against three-segment canonical versions.
    """
    v = v.lstrip("v")
    v = re.split(r"[-+]", v, maxsplit=1)[0]
    parts = [int(x) for x in v.split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def extract_cmake_version(path: Path) -> str:
    if not path.exists():
        raise SystemExit(f"[FATAL] canonical file missing: {path}")
    text = path.read_text(encoding="utf-8")
    m = re.search(r'set\s*\(\s*ONNXRUNTIME_VERSION\s+"([^"]+)"\s*\)', text)
    if not m:
        raise SystemExit(f"[FATAL] ONNXRUNTIME_VERSION not found in {path}")
    return m.group(1)


_STEP_NAME_RE = re.compile(r"^(?P<indent>\s*)-\s+name:\s*(?P<name>.+?)\s*$")


def extract_scope(text: str, step_name: str) -> str | None:
    """Return the text of the GitHub Actions step called ``step_name``.

    The step runs from its ``- name:`` line to the next line at the same or a
    smaller indentation that starts a list item or a key. Returns ``None``
    when no step has that name, so the caller can fail instead of scanning
    an empty scope.
    """
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = _STEP_NAME_RE.match(line)
        if not m or m.group("name").strip("\"'") != step_name:
            continue
        indent = len(m.group("indent"))
        block = [line]
        for nxt in lines[i + 1 :]:
            stripped = nxt.lstrip()
            if stripped and len(nxt) - len(stripped) <= indent:
                break
            block.append(nxt)
        return "\n".join(block)
    return None


def find_versions(text: str) -> dict[str, list[str]]:
    """Return {version: [matched_patterns]} for the exact-match group."""
    found: dict[str, list[str]] = {}
    for pat in VERSION_PATTERNS:
        for m in pat.finditer(text):
            for grp in m.groups():
                if grp:
                    found.setdefault(grp, []).append(pat.pattern)
    return found


def find_floor_violations(
    text: str, ecosystem: str, floor: str
) -> list[tuple[str, str]]:
    """Return [(package, version), ...] entries that fail the floor check.

    A floor violation is any matched (package, version) pair whose version
    sorts strictly below ``floor``. Equal-or-greater versions pass (this
    permits C# 1.24.3 / Go 1.27.0 to coexist with C++ canonical 1.20.0
    under Option C).

    All floor patterns use named groups (``pkg`` / ``ver``), which lets
    the C# csproj patterns capture either attribute order without
    swapping positional groups.
    """
    floor_tuple = parse_version(floor)
    violations: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for pat in FLOOR_PATTERNS_BY_ECOSYSTEM[ecosystem]:
        for m in pat.finditer(text):
            pkg, ver = m.group("pkg"), m.group("ver")
            key = (pkg, ver)
            if key in seen:
                continue
            seen.add(key)
            if parse_version(ver) < floor_tuple:
                violations.append(key)
    return violations


def find_floor_versions(text: str, ecosystem: str) -> list[tuple[str, str]]:
    """Return [(package, version), ...] for verbose reporting (no filtering)."""
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for pat in FLOOR_PATTERNS_BY_ECOSYSTEM[ecosystem]:
        for m in pat.finditer(text):
            key = (m.group("pkg"), m.group("ver"))
            if key in seen:
                continue
            seen.add(key)
            out.append(key)
    return out


def read_target(
    target: Path, scopes: dict[Path, str], scopes_name: str, list_name: str
) -> tuple[str, str] | str:
    """Return ``(label, text)`` for a gate target, or a failure message.

    ``text`` is the whole file, or only the step ``scopes[target]`` names.
    A missing file or a missing step is a failure: either would let the gate
    check nothing and pass.
    """
    if not target.exists():
        return (
            f"{target}: required file missing — gate cannot verify drift "
            "(if this file was intentionally renamed/removed, update "
            f"{list_name} in scripts/check_ort_versions.py)"
        )
    text = target.read_text(encoding="utf-8")
    scope = scopes.get(target)
    if scope is None:
        return str(target), text
    section = extract_scope(text, scope)
    if section is None:
        return (
            f"{target}: step {scope!r} not found — gate cannot verify "
            f"drift (if the step was renamed, update {scopes_name} in "
            "scripts/check_ort_versions.py)"
        )
    return f"{target} [step: {scope}]", section


def nuget_versions(text: str, rid: str) -> set[str]:
    """Versions that ``install_onnxruntime_nuget.sh`` has a SHA-512 for."""
    return {v for v, r in _NUGET_CASE_LABEL_RE.findall(text) if r == rid}


def check_go_shared_lib(canonical: str, verbose: bool = False) -> list[str]:
    """Issue #1133: the six Go ORT shared-library pins agree with the
    source, the source is >= canonical, and the NuGet script can fetch it."""
    failures: list[str] = []
    if GO_SHARED_LIB_SOURCE not in GO_SHARED_LIB_TARGETS:
        return [
            f"{GO_SHARED_LIB_SOURCE}: GO_SHARED_LIB_SOURCE is not one of "
            "GO_SHARED_LIB_TARGETS in scripts/check_ort_versions.py"
        ]
    found: dict[Path, tuple[str, set[str]]] = {}
    for target in GO_SHARED_LIB_TARGETS:
        read = read_target(
            target, GO_SHARED_LIB_SCOPES, "GO_SHARED_LIB_SCOPES", "GO_SHARED_LIB_TARGETS"
        )
        if isinstance(read, str):
            failures.append(read)
            continue
        label, text = read
        versions = set(find_versions(text))
        if verbose:
            print(f"[info] {label} (Go shared lib): {sorted(versions) or '(no matches)'}")
        if not versions:
            failures.append(
                f"{label}: no ORT version found — gate cannot verify drift. "
                "Either the pin moved to a shape VERSION_PATTERNS does not know "
                "(add a pattern) or this file no longer pins the Go ORT shared "
                "library (drop it from GO_SHARED_LIB_TARGETS in "
                "scripts/check_ort_versions.py)."
            )
            continue
        found[target] = (label, versions)

    if GO_SHARED_LIB_SOURCE not in found:
        return failures
    source_label, source_versions = found[GO_SHARED_LIB_SOURCE]
    if len(source_versions) != 1:
        failures.append(
            f"{source_label}: the source of truth pins more than one version: "
            f"{sorted(source_versions)}"
        )
        return failures
    (source,) = source_versions
    print(f"[info] Go ORT shared library: {source} (source: {source_label})")

    for target, (label, versions) in found.items():
        unexpected = versions - {source}
        if unexpected:
            failures.append(
                f"{label}:\n  drift: {sorted(unexpected)}\n"
                f"  expected: {source!r} (from {source_label})"
            )

    if parse_version(source) < parse_version(canonical):
        failures.append(
            f"{source_label}: Go ORT shared library {source} is below the "
            f"canonical floor\n  required: >= {canonical}"
        )

    if not NUGET_INSTALL_SCRIPT.exists():
        failures.append(f"{NUGET_INSTALL_SCRIPT}: required file missing")
    else:
        known = nuget_versions(
            NUGET_INSTALL_SCRIPT.read_text(encoding="utf-8"), GO_SHARED_LIB_RID
        )
        if source not in known:
            failures.append(
                f"{NUGET_INSTALL_SCRIPT}: no SHA-512 for "
                f"{source}:{GO_SHARED_LIB_RID} (known: {sorted(known)}) — the Go "
                "CI download would fail. Add the package's SHA-512 to the script."
            )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    canonical = extract_cmake_version(CMAKE_FILE)
    print(f"[info] canonical ORT version (from {CMAKE_FILE}): {canonical}")

    # ----- Exact-match group ------------------------------------------------
    # Missing files are a HARD failure: every TARGETS entry is a known
    # in-repo file the gate must verify. A file moved/renamed/deleted
    # without updating the gate's TARGETS list silently disables drift
    # detection for that file, which is the failure mode this gate
    # exists to prevent.
    failures: list[str] = []
    for target in TARGETS:
        read = read_target(target, TARGET_SCOPES, "TARGET_SCOPES", "TARGETS")
        if isinstance(read, str):
            failures.append(read)
            continue
        label, text = read
        versions = find_versions(text)

        if args.verbose:
            print(f"[info] {label}: {sorted(versions.keys()) or '(no matches)'}")

        # Issue #1048: an exact-match target that yields no version is a HARD
        # failure, like the floor group below. `_build-test-cpp.yml` and
        # `docker/cpp-dev/Dockerfile` moved to NuGet-shaped pins that no
        # pattern matched, printed `(no matches)` and passed.
        if not versions:
            failures.append(
                f"{label}: no ORT version found — gate cannot verify drift. "
                "Either the pin moved to a shape VERSION_PATTERNS does not "
                "know (add a pattern) or this file no longer pins ORT (drop "
                "it from TARGETS in scripts/check_ort_versions.py)."
            )
            continue

        unexpected = {v: pats for v, pats in versions.items() if v != canonical}
        if unexpected:
            failures.append(
                f"{label}:\n  drift: {sorted(unexpected.keys())}\n"
                f"  expected: {canonical!r}"
            )

    failures.extend(check_ort_cache_callers(TARGETS + GO_SHARED_LIB_TARGETS))

    # ----- Floor-check group ------------------------------------------------
    # Missing files are a HARD failure here too: the FLOOR_TARGETS list
    # enumerates every in-repo dependency manifest the gate must verify.
    # A silent skip on missing would let a refactor accidentally exempt
    # a runtime from the floor check.
    floor_failures: list[str] = []
    for target, ecosystem in FLOOR_TARGETS:
        if not target.exists():
            floor_failures.append(
                f"{target} ({ecosystem}): required file missing — gate "
                "cannot verify floor (if this file was intentionally "
                "renamed/removed, update FLOOR_TARGETS in "
                "scripts/check_ort_versions.py)"
            )
            continue
        text = target.read_text(encoding="utf-8")

        found = find_floor_versions(text, ecosystem)
        if args.verbose:
            pretty = ", ".join(f"{p}={v}" for p, v in found) or "(no matches)"
            print(f"[info] {target} ({ecosystem}): {pretty}")

        # An empty target is a HARD failure, symmetrically with the missing-file
        # case above. Previously the file only had to *exist*: a target whose
        # pin had been deleted printed `(no matches)` and passed, so the gate
        # went green precisely when it stopped guarding anything.
        # `src/python_run/setup.py` sat in this state from Issue #418 until
        # 2026-08-26.
        if not found:
            floor_failures.append(
                f"{target} ({ecosystem}): no ORT pin found — gate cannot "
                "verify floor. Either the pin was removed (restore it) or this "
                "manifest no longer declares ORT (drop it from FLOOR_TARGETS in "
                "scripts/check_ort_versions.py)."
            )
            continue

        violations = find_floor_violations(text, ecosystem, canonical)
        if violations:
            pretty = ", ".join(f"{p}={v}" for p, v in violations)
            floor_failures.append(
                f"{target} ({ecosystem}):\n  below floor: {pretty}\n"
                f"  required: >= {canonical}"
            )

    # ----- Go shared-library group -----------------------------------------
    go_failures = check_go_shared_lib(canonical, verbose=args.verbose)

    # ----- Report -----------------------------------------------------------
    if failures or floor_failures or go_failures:
        if failures:
            print("\n[FAIL] ORT version drift detected (exact-match group):")
            for f in failures:
                print(f"  - {f}")
        if floor_failures:
            print("\n[FAIL] ORT floor violation detected (floor-check group):")
            for f in floor_failures:
                print(f"  - {f}")
        if go_failures:
            print("\n[FAIL] Go ORT shared-library drift detected (Issue #1133):")
            for f in go_failures:
                print(f"  - {f}")
        print(
            "\nFix by aligning all targets with the canonical version, or "
            "update cmake/OnnxRuntime.cmake if the canonical itself should "
            "change. Run with --verbose for per-file detail."
        )
        return 1

    print("[OK] all ORT version references match canonical / floor / Go shared lib.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
