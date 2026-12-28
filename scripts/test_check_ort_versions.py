"""Unit tests for ``scripts/check_ort_versions.py``.

These tests pin the regex contract — Issue #383 follow-up review on
PR #403 flagged that the archive-filename pattern would silently miss
``-`` containing arch segments such as ``onnxruntime-linux-x64-gpu``,
letting a workflow drift on a GPU/CUDA archive while keeping the
surrounding ``vX.Y.Z`` URL aligned. The tests below exercise both the
shapes used today and the GPU/CUDA suffix shapes that motivated the
fix, so future regex changes cannot silently regress detection.

Issue #372 follow-up: extend the suite to cover the floor-check group
(Python / C# / Go / WASM dependency files). The floor-check enforces
``ecosystem version >= canonical`` so a future careless edit cannot
silently lower the pin below the C++ canonical (``cmake/OnnxRuntime.cmake``).
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest


_SCRIPT_PATH = Path(__file__).parent / "check_ort_versions.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_ort_versions", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("check_ort_versions", mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cov():
    return _load_module()


# ---------------------------------------------------------------------------
# Archive filename pattern (the one PR #403 review fixed).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    [
        # Currently-used archives (cmake / workflows)
        "onnxruntime-linux-x64-1.20.0.tgz",
        "onnxruntime-linux-aarch64-1.20.0.tgz",
        "onnxruntime-osx-arm64-1.20.0.tgz",
        "onnxruntime-osx-x86_64-1.20.0.tgz",
        "onnxruntime-osx-universal2-1.20.0.tgz",
        "onnxruntime-win-x64-1.20.0.zip",
        "onnxruntime-win-arm64-1.20.0.zip",
        # GPU / CUDA suffix shapes that the original ``[a-z0-9_]+`` pattern
        # silently dropped — the fix must keep these visible so a workflow
        # cannot drift on the archive name alone.
        "onnxruntime-linux-x64-gpu-1.20.0.tgz",
        "onnxruntime-win-x64-gpu-1.20.0.zip",
        "onnxruntime-linux-x64-cuda-1.20.0.tgz",
    ],
)
def test_archive_pattern_extracts_version(cov, filename):
    found = cov.find_versions(filename)
    assert "1.20.0" in found, (
        f"archive pattern failed to detect 1.20.0 in {filename!r}; "
        f"matches were {sorted(found.keys())}"
    )


def test_archive_pattern_does_not_match_unrelated_strings(cov):
    """Pattern must remain anchored to ``onnxruntime-{platform}-`` so an
    unrelated tool name like ``llama-runtime-linux-x64-1.20.0`` does not
    trigger a false-positive."""
    text = "llama-runtime-linux-x64-1.20.0.tgz"
    found = cov.find_versions(text)
    # No archive-shaped version should be picked up. The cache-key fallback
    # pattern (``onnxruntime[-_]<ver>``) also does not apply here because
    # the prefix is wrong.
    assert "1.20.0" not in found, f"unexpected match against unrelated string: {found}"


# ---------------------------------------------------------------------------
# Other patterns — keep them pinned so the fix above does not accidentally
# weaken them.
# ---------------------------------------------------------------------------


def test_cmake_set_pattern(cov):
    found = cov.find_versions('set(ONNXRUNTIME_VERSION "1.20.0")')
    assert "1.20.0" in found


def test_actions_env_pattern(cov):
    found = cov.find_versions('  ONNXRUNTIME_VERSION: "1.20.0"')
    assert "1.20.0" in found


def test_release_url_pattern(cov):
    found = cov.find_versions(
        "https://github.com/microsoft/onnxruntime/releases/download/v1.20.0/"
        "onnxruntime-linux-x64-1.20.0.tgz"
    )
    assert "1.20.0" in found


def test_maven_android_pattern(cov):
    found = cov.find_versions(
        "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/"
        "onnxruntime-android/1.20.0/onnxruntime-android-1.20.0.aar"
    )
    assert "1.20.0" in found


def test_pod_archive_pattern(cov):
    found = cov.find_versions(
        "https://download.onnxruntime.ai/pod-archive-onnxruntime-c-1.20.0.zip"
    )
    assert "1.20.0" in found


# ---------------------------------------------------------------------------
# Drift detection: a mismatched version inside an archive name must surface.
# ---------------------------------------------------------------------------


def test_drift_in_archive_name_is_visible(cov):
    """If a workflow keeps ``v1.20.0`` in the URL but the archive name
    drifts to ``...x64-gpu-1.19.0.tgz``, both versions should now be
    reported so the gate can fail. The pre-fix pattern would have hidden
    the archive-name drift entirely."""
    mixed = (
        "https://github.com/microsoft/onnxruntime/releases/download/v1.20.0/"
        "onnxruntime-linux-x64-gpu-1.19.0.tgz"
    )
    found = cov.find_versions(mixed)
    assert "1.20.0" in found
    assert "1.19.0" in found, (
        f"archive-name version drift must remain detectable; got {sorted(found.keys())}"
    )


# ---------------------------------------------------------------------------
# Issue #372: parse_version + floor-check semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1.20.0", (1, 20, 0)),
        ("v1.20.0", (1, 20, 0)),  # Go-style leading 'v'
        ("1.20", (1, 20, 0)),  # short form gets padded
        ("1", (1, 0, 0)),  # very short form gets padded
        ("1.24.3", (1, 24, 3)),
        ("2.0.0-rc.12", (2, 0, 0)),  # pre-release stripped
        ("1.20.0+build.5", (1, 20, 0)),  # build metadata stripped
    ],
)
def test_parse_version_normalizes(cov, raw, expected):
    assert cov.parse_version(raw) == expected


def test_parse_version_orders_correctly(cov):
    """SemVer ordering must be tuple-comparison correct so the floor
    check accepts ``1.24.3 >= 1.20.0`` but rejects ``1.11.0 < 1.20.0``."""
    pv = cov.parse_version
    assert pv("1.20.0") == pv("1.20.0")
    assert pv("1.24.3") > pv("1.20.0")
    assert pv("1.11.0") < pv("1.20.0")
    assert pv("1.20.1") > pv("1.20.0")
    assert pv("1.21.0") > pv("1.20.99")  # minor beats patch
    assert pv("2.0.0") > pv("1.99.99")  # major beats minor


# ---------------------------------------------------------------------------
# Floor patterns per ecosystem.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "ecosystem", "expected"),
    [
        # Python: PEP 508 style, both onnxruntime and onnxruntime-gpu
        ("onnxruntime>=1.20.0", "python", [("onnxruntime", "1.20.0")]),
        ("onnxruntime-gpu>=1.20.0,<2", "python", [("onnxruntime-gpu", "1.20.0")]),
        # quoted form (pyproject extras / setup.py extras)
        (
            '    "onnxruntime>=1.20.0",',
            "python",
            [("onnxruntime", "1.20.0")],
        ),
        # short version form
        ("onnxruntime>=1.17", "python", [("onnxruntime", "1.17")]),
        # PR #404 review feedback (Comment 1): also accept ``==`` (exact pin)
        # and ``~=`` (compatible release) operators so a future edit using
        # those PEP 440 specifiers does not silently bypass the gate.
        ("onnxruntime==1.20.0", "python", [("onnxruntime", "1.20.0")]),
        ("onnxruntime~=1.20.0", "python", [("onnxruntime", "1.20.0")]),
        # C# csproj — Include first (canonical order in this repo)
        (
            '<PackageReference Include="Microsoft.ML.OnnxRuntime" Version="1.24.3" />',
            "csharp",
            [("Microsoft.ML.OnnxRuntime", "1.24.3")],
        ),
        (
            '<PackageReference Include="Microsoft.ML.OnnxRuntime.Managed" Version="1.24.3" />',
            "csharp",
            [("Microsoft.ML.OnnxRuntime.Managed", "1.24.3")],
        ),
        # PR #404 review feedback (Comment 3): XML attribute order is not
        # semantically significant. Version-first must extract the same
        # (pkg, ver) pair so a tooling-driven attribute reorder cannot
        # silently disable the floor check.
        (
            '<PackageReference Version="1.24.3" Include="Microsoft.ML.OnnxRuntime" />',
            "csharp",
            [("Microsoft.ML.OnnxRuntime", "1.24.3")],
        ),
        (
            '<PackageReference Version="1.24.3" Include="Microsoft.ML.OnnxRuntime.Managed" />',
            "csharp",
            [("Microsoft.ML.OnnxRuntime.Managed", "1.24.3")],
        ),
        # csproj with an unrelated attribute between Include and Version
        (
            '<PackageReference Include="Microsoft.ML.OnnxRuntime" '
            'PrivateAssets="all" Version="1.24.3" />',
            "csharp",
            [("Microsoft.ML.OnnxRuntime", "1.24.3")],
        ),
        # Go go.mod
        (
            "require github.com/yalue/onnxruntime_go v1.27.0",
            "go",
            [("github.com/yalue/onnxruntime_go", "1.27.0")],
        ),
        # npm package.json peerDep, ``>=`` form
        (
            '"onnxruntime-web": ">=1.21.0"',
            "npm",
            [("onnxruntime-web", "1.21.0")],
        ),
        # PR #404 review feedback (Comment 1): also accept npm caret /
        # tilde / exact pin so a future package.json edit using those
        # standard SemVer range specifiers does not bypass the gate.
        (
            '"onnxruntime-web": "^1.21.0"',
            "npm",
            [("onnxruntime-web", "1.21.0")],
        ),
        (
            '"onnxruntime-web": "~1.21.0"',
            "npm",
            [("onnxruntime-web", "1.21.0")],
        ),
        (
            '"onnxruntime-web": "1.21.0"',
            "npm",
            [("onnxruntime-web", "1.21.0")],
        ),
    ],
)
def test_floor_pattern_extracts_package_and_version(cov, text, ecosystem, expected):
    found = cov.find_floor_versions(text, ecosystem)
    assert found == expected, f"ecosystem={ecosystem} text={text!r}"


# ---------------------------------------------------------------------------
# PR #404 review feedback (Comment 1): operator-level drift detection.
# A pin below the floor must be flagged regardless of which lower-bound
# operator is used (``>=``, ``==``, ``~=`` for Python; bare / ``^`` / ``~``
# for npm).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "ecosystem", "expected_violation"),
    [
        ("onnxruntime==1.19.0", "python", ("onnxruntime", "1.19.0")),
        ("onnxruntime~=1.17.0", "python", ("onnxruntime", "1.17.0")),
        ('"onnxruntime-web": "^1.19.0"', "npm", ("onnxruntime-web", "1.19.0")),
        ('"onnxruntime-web": "~1.18.0"', "npm", ("onnxruntime-web", "1.18.0")),
        ('"onnxruntime-web": "1.10.0"', "npm", ("onnxruntime-web", "1.10.0")),
    ],
)
def test_floor_violation_detected_across_operators(
    cov, text, ecosystem, expected_violation
):
    violations = cov.find_floor_violations(text, ecosystem, floor="1.20.0")
    assert violations == [expected_violation]


def test_floor_violation_detected(cov):
    """A pin below the canonical floor (1.20.0) must be flagged."""
    text = "onnxruntime>=1.11.0"  # below floor
    violations = cov.find_floor_violations(text, "python", floor="1.20.0")
    assert violations == [("onnxruntime", "1.11.0")]


def test_floor_pin_at_canonical_passes(cov):
    """A pin equal to the canonical floor must pass (>=1.20.0 satisfies floor 1.20.0)."""
    text = "onnxruntime>=1.20.0"
    violations = cov.find_floor_violations(text, "python", floor="1.20.0")
    assert violations == []


def test_floor_pin_above_canonical_passes(cov):
    """C# 1.24.3 / Go 1.27.0 must pass under Option C (>= canonical)."""
    csproj = '<PackageReference Include="Microsoft.ML.OnnxRuntime" Version="1.24.3" />'
    assert cov.find_floor_violations(csproj, "csharp", floor="1.20.0") == []

    gomod = "github.com/yalue/onnxruntime_go v1.27.0"
    assert cov.find_floor_violations(gomod, "go", floor="1.20.0") == []


def test_floor_pin_short_version_at_canonical_passes(cov):
    """``onnxruntime>=1.20`` (short form) must pass against floor 1.20.0
    after padding semantics in ``parse_version``."""
    text = "onnxruntime>=1.20"
    violations = cov.find_floor_violations(text, "python", floor="1.20.0")
    assert violations == []


def test_floor_pin_short_version_below_canonical_fails(cov):
    """``onnxruntime>=1.17`` (short form) must fail against floor 1.20.0."""
    text = "onnxruntime>=1.17"
    violations = cov.find_floor_violations(text, "python", floor="1.20.0")
    assert violations == [("onnxruntime", "1.17")]


def test_floor_dedup_within_file(cov):
    """If a file lists the same (package, version) on multiple lines (e.g.
    pyproject.toml extras), the violation should be reported once."""
    text = """
    train = ["onnxruntime>=1.11.0"]
    inference = ["onnxruntime>=1.11.0"]
    """
    violations = cov.find_floor_violations(text, "python", floor="1.20.0")
    assert violations == [("onnxruntime", "1.11.0")]


# ---------------------------------------------------------------------------
# PR #404 review feedback (Comment 2): missing required files must fail
# the gate. The previous behaviour was warn + skip, which silently
# disabled drift / floor verification for moved or renamed files.
# ---------------------------------------------------------------------------


def _setup_main_with_canonical(monkeypatch, tmp_path, cov, canonical: str = "1.20.0"):
    """Point ``cov.CMAKE_FILE`` at a fake canonical and stub argv so
    ``cov.main()`` can be invoked from a unit test."""
    fake_cmake = tmp_path / "OnnxRuntime.cmake"
    fake_cmake.write_text(f'set(ONNXRUNTIME_VERSION "{canonical}")\n')
    monkeypatch.setattr(cov, "CMAKE_FILE", fake_cmake)
    monkeypatch.setattr(sys, "argv", ["check_ort_versions.py"])
    # The Go shared-library group and the ort-cache caller scan read
    # repository paths relative to the working directory; tests of the other
    # groups leave them out.
    monkeypatch.setattr(cov, "check_go_shared_lib", lambda *_a, **_k: [], raising=False)
    monkeypatch.setattr(cov, "check_ort_cache_callers", lambda *_a, **_k: [], raising=False)


def test_missing_exact_match_target_fails(cov, monkeypatch, tmp_path, capsys):
    """If a TARGETS path no longer exists (file moved/renamed), the
    gate must FAIL, not silently warn."""
    _setup_main_with_canonical(monkeypatch, tmp_path, cov)
    monkeypatch.setattr(cov, "TARGETS", [tmp_path / "absent.cmake"])
    monkeypatch.setattr(cov, "FLOOR_TARGETS", [])

    rc = cov.main()
    captured = capsys.readouterr()
    assert rc == 1, f"expected fail, stdout was: {captured.out}"
    assert "required file missing" in captured.out
    assert "absent.cmake" in captured.out


def test_missing_floor_target_fails(cov, monkeypatch, tmp_path, capsys):
    """Same as above for FLOOR_TARGETS — a missing floor file must FAIL
    so the gate cannot silently exempt a runtime."""
    _setup_main_with_canonical(monkeypatch, tmp_path, cov)
    monkeypatch.setattr(cov, "TARGETS", [])
    monkeypatch.setattr(
        cov, "FLOOR_TARGETS", [(tmp_path / "absent_pyproject.toml", "python")]
    )

    rc = cov.main()
    captured = capsys.readouterr()
    assert rc == 1, f"expected fail, stdout was: {captured.out}"
    assert "required file missing" in captured.out
    assert "absent_pyproject.toml" in captured.out


def test_all_targets_present_passes(cov, monkeypatch, tmp_path, capsys):
    """Sanity check the missing-file logic is not over-eager: a real
    file with canonical content must still pass when it's the only
    target (regression guard for the warn → fail flip)."""
    _setup_main_with_canonical(monkeypatch, tmp_path, cov)
    fake_target = tmp_path / "fake_workflow.yml"
    fake_target.write_text('  ONNXRUNTIME_VERSION: "1.20.0"\n')
    monkeypatch.setattr(cov, "TARGETS", [fake_target])

    fake_floor = tmp_path / "fake_pyproject.toml"
    fake_floor.write_text('"onnxruntime>=1.20.0",\n')
    monkeypatch.setattr(cov, "FLOOR_TARGETS", [(fake_floor, "python")])

    rc = cov.main()
    captured = capsys.readouterr()
    assert rc == 0, f"expected pass, stdout was: {captured.out}"
    assert "all ORT version references match" in captured.out


# ---------------------------------------------------------------------------
# Issue #1048: the C++ test / dev-image pins moved to the NuGet package
# (``scripts/install_onnxruntime_nuget.sh X.Y.Z``) and no pattern matched
# them. ``_build-test-cpp.yml`` and ``docker/cpp-dev/Dockerfile`` printed
# ``(no matches)`` under ``--verbose`` and the gate still passed, so changing
# their version to 1.19.0 exited 0.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent

# NuGet-shaped pins only: the install script argument, the package / URL
# segment and the shell variable. Used to drift a real file without touching
# shapes the gate already understood (cache keys, release URLs).
_NUGET_PIN = re.compile(
    r"(install_onnxruntime_nuget\.sh \"?|microsoft\.ml\.onnxruntime[./]|ORT_VERSION=)"
    r"1\.20\.0"
)


@pytest.mark.parametrize(
    "text",
    [
        "bash scripts/install_onnxruntime_nuget.sh 1.19.0 linux-x64 /tmp/onnxruntime",
        'bash ../scripts/install_onnxruntime_nuget.sh "1.19.0" linux-x64 /tmp/o',
        '$package = "microsoft.ml.onnxruntime.1.19.0.nupkg"',
        "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.19.0/x",
        "    ORT_VERSION=1.19.0; \\",
        "ARG ORT_VERSION=1.19.0",
        "piper-plus/lib/libonnxruntime.so.1.19.0 \\",
        "@rpath/libonnxruntime.1.19.0.dylib",
    ],
)
def test_nuget_shapes_are_extracted(cov, text):
    found = cov.find_versions(text)
    assert "1.19.0" in found, f"no version extracted from {text!r}: {found}"


def test_ort_version_pattern_ignores_onnxruntime_version(cov):
    """``ORT_VERSION`` must not match inside ``ONNXRUNTIME_VERSION``'s name in
    a way that double-reports or misattributes; and an ``ORT_VERSION`` that
    is an expression (no literal) extracts nothing."""
    assert cov.find_versions("ORT_VERSION: ${{ matrix.ort }}") == {}


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/cpp-abi-check.yml",
        "scripts/build_ort_armv7.sh",
        ".github/actions/build-cli/action.yml",
    ],
)
def test_issue_1048_files_are_targets(cov, path):
    assert Path(path) in cov.TARGETS, f"{path} is not checked by the gate"


def _run_main_on(cov, monkeypatch, tmp_path, targets, scopes=None):
    _setup_main_with_canonical(monkeypatch, tmp_path, cov)
    monkeypatch.setattr(cov, "TARGETS", targets)
    monkeypatch.setattr(cov, "TARGET_SCOPES", scopes or {}, raising=False)
    monkeypatch.setattr(cov, "FLOOR_TARGETS", [])
    return cov.main()


def test_target_with_zero_matches_fails(cov, monkeypatch, tmp_path, capsys):
    """An exact-match target that yields no version is a hard failure, the
    same rule the floor group already follows."""
    empty = tmp_path / "workflow.yml"
    empty.write_text("steps:\n  - run: echo no ort here\n", encoding="utf-8")
    rc = _run_main_on(cov, monkeypatch, tmp_path, [empty])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "no ORT version found" in out


@pytest.mark.parametrize(
    "path",
    [
        ".github/workflows/_build-test-cpp.yml",
        "docker/cpp-dev/Dockerfile",
        "scripts/build_ort_armv7.sh",
    ],
)
def test_nuget_drift_in_real_file_fails(cov, monkeypatch, tmp_path, capsys, path):
    """Copy the real file, move only its NuGet-shaped ``1.20.0`` pins to
    ``1.19.0`` (other shapes such as cache keys stay), and the gate must
    fail. Before #1048 this exited 0."""
    text = (_REPO_ROOT / path).read_text(encoding="utf-8")
    drifted_text, n = _NUGET_PIN.subn(r"\g<1>1.19.0", text)
    assert n > 0, f"{path} has no NuGet-shaped pin to drift"
    drifted = tmp_path / Path(path).name
    drifted.write_text(drifted_text, encoding="utf-8")
    rc = _run_main_on(cov, monkeypatch, tmp_path, [drifted])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "1.19.0" in out


# Issue #1099: build-piper.yml and cpp-abi-check.yml moved their ORT pin from
# NuGet-shaped install commands to a job `ONNXRUNTIME_VERSION` env that they
# pass to ./.github/actions/ort-cache; cache-warm.yml saves the same entries.
_ENV_PIN = re.compile(r'(ONNXRUNTIME_VERSION:\s*")1\.20\.0(")')
ORT_CACHE_WORKFLOWS = [
    ".github/workflows/_build-test-cpp.yml",
    ".github/workflows/build-piper.yml",
    ".github/workflows/bundle-size-gate.yml",
    ".github/workflows/cache-warm.yml",
    ".github/workflows/cpp-abi-check.yml",
    ".github/workflows/kotlin-g2p-ci.yml",
    ".github/workflows/release-kotlin-g2p.yml",
]
# An ort-cache caller that passes a literal version in a scoped step: the Go
# step of multi-runtime-rtf.yml (Go shared-library group).
ORT_CACHE_LITERAL_WORKFLOWS = [
    ".github/workflows/multi-runtime-rtf.yml",
]
# Composite actions that call ort-cache with a literal version: the C++ CLI
# build shared by three workflows (exact-match group).
ORT_CACHE_LITERAL_ACTIONS = [
    ".github/actions/build-cli/action.yml",
]


@pytest.mark.parametrize("path", ORT_CACHE_WORKFLOWS)
def test_env_pin_drift_in_real_file_fails(cov, monkeypatch, tmp_path, capsys, path):
    """Move only the ``ONNXRUNTIME_VERSION`` env pin of a workflow that
    downloads ORT through ort-cache to ``1.19.0``: the gate must fail."""
    text = (_REPO_ROOT / path).read_text(encoding="utf-8")
    assert cov.ORT_CACHE_USES_RE.search(text)
    drifted_text, n = _ENV_PIN.subn(r"\g<1>1.19.0\g<2>", text)
    assert n > 0, f"{path} has no ONNXRUNTIME_VERSION env pin to drift"
    drifted = tmp_path / Path(path).name
    drifted.write_text(drifted_text, encoding="utf-8")
    rc = _run_main_on(cov, monkeypatch, tmp_path, [drifted])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "1.19.0" in out


@pytest.mark.parametrize(
    "path", ORT_CACHE_WORKFLOWS + ORT_CACHE_LITERAL_WORKFLOWS + ORT_CACHE_LITERAL_ACTIONS
)
def test_ort_cache_versions_come_from_the_checked_env(path):
    """Each ort-cache call passes the env the gate checks (or a literal the
    ort-cache pattern reads), never a value the gate cannot see."""
    text = (_REPO_ROOT / path).read_text(encoding="utf-8")
    calls = re.findall(
        r"actions/ort-cache[ \t]*\n(?:[ \t]+(?![ \t])(?!- )[^\n]*\n)*?[ \t]+version:[ \t]*([^\n]+)",
        text,
    )
    assert calls, f"{path}: no ort-cache call with a version"
    for value in calls:
        assert value.strip() == "${{ env.ONNXRUNTIME_VERSION }}" or re.fullmatch(
            r"[\"']?\d+\.\d+\.\d+[\"']?", value.strip()
        ), f"{path}: ort-cache version {value!r} is not visible to the gate"


def test_literal_ort_cache_version_drift_fails(cov, monkeypatch, tmp_path, capsys):
    """A literal version passed to ort-cache is a pin of its own."""
    text = (_REPO_ROOT / ".github/workflows/build-piper.yml").read_text(
        encoding="utf-8"
    )
    needle = "version: ${{ env.ONNXRUNTIME_VERSION }}"
    assert needle in text
    drifted = tmp_path / "build-piper.yml"
    drifted.write_text(text.replace(needle, "version: '1.19.0'", 1), encoding="utf-8")
    rc = _run_main_on(cov, monkeypatch, tmp_path, [drifted])
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "1.19.0" in out


def test_ort_cache_pattern_stays_inside_its_step(cov):
    found = cov.find_versions(
        "      - uses: ./.github/actions/ort-cache\n"
        "        with:\n"
        "          package: nuget\n"
        "          platform: linux-x64\n"
        "      - uses: example/setup-tool@v1.0.0\n"
        "        with:\n"
        "          version: 1.19.0\n"
    )
    assert "1.19.0" not in found
    found = cov.find_versions(
        "      - uses: ./head/.github/actions/ort-cache\n"
        "        with:\n"
        "          package: nuget\n"
        "          version: '1.19.0'\n"
    )
    assert "1.19.0" in found


# The Go shared library (1.24.4, not the C++ canonical) through the same
# cache composite; the Go group checks their version.
ORT_CACHE_GO_WORKFLOWS = [
    ".github/workflows/go-ci.yml",
    ".github/workflows/public-base-runtime.yml",
    ".github/workflows/runtime-parity-deep.yml",
    # The released Go CLI of the ONNX compatibility check (#1442).
    ".github/workflows/onnx-released-runtime.yml",
]


def test_ort_cache_callers_are_targets(cov):
    """Every real workflow that uses ort-cache is a checked target: an
    exact-match target, or a Go shared-library site."""
    assert cov.check_ort_cache_callers(cov.TARGETS + cov.GO_SHARED_LIB_TARGETS) == []
    callers = {
        p.relative_to(_REPO_ROOT).as_posix()
        for p in (_REPO_ROOT / ".github/workflows").glob("*.yml")
        if cov.ORT_CACHE_USES_RE.search(p.read_text(encoding="utf-8"))
    }
    assert callers == (
        set(ORT_CACHE_WORKFLOWS) | set(ORT_CACHE_GO_WORKFLOWS) | set(ORT_CACHE_LITERAL_WORKFLOWS)
    )
    action_callers = {
        p.relative_to(_REPO_ROOT).as_posix()
        for p in (_REPO_ROOT / ".github/actions").glob("*/action.yml")
        if cov.ORT_CACHE_USES_RE.search(p.read_text(encoding="utf-8"))
    }
    assert action_callers == set(ORT_CACHE_LITERAL_ACTIONS)
    assert {str(p) for p in cov.GO_SHARED_LIB_TARGETS} >= set(ORT_CACHE_GO_WORKFLOWS)
    # Without the Go group the Go callers would be unchecked.
    unchecked = cov.check_ort_cache_callers(cov.TARGETS)
    assert sorted(line.split(":")[0] for line in unchecked) == sorted(
        ORT_CACHE_GO_WORKFLOWS + ORT_CACHE_LITERAL_WORKFLOWS
    )


@pytest.mark.parametrize("path", ORT_CACHE_GO_WORKFLOWS)
def test_go_ort_cache_version_comes_from_the_go_pin(path):
    text = (_REPO_ROOT / path).read_text(encoding="utf-8")
    calls = re.findall(
        r"actions/ort-cache[ \t]*\n(?:[ \t]+(?![ \t])(?!- )[^\n]*\n)*?[ \t]+version:[ \t]*([^\n]+)",
        text,
    )
    assert calls == ["${{ env.ORT_VERSION }}"], f"{path}: {calls}"


@pytest.mark.parametrize("site", ORT_CACHE_GO_WORKFLOWS)
def test_go_ort_cache_literal_version_drift_fails(
    cov, monkeypatch, tmp_path, capsys, site
):
    """A literal passed to ort-cache in a Go site is a pin the Go group reads."""
    needle = "version: ${{ env.ORT_VERSION }}"

    def edit(rel, text):
        if rel != site:
            return text
        assert needle in text
        return text.replace(needle, "version: '1.24.5'")

    rc = _go_fixture(cov, monkeypatch, tmp_path, edit)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "1.24.5" in out


def test_main_accepts_go_shared_lib_sites_as_ort_cache_callers(cov, monkeypatch):
    """main() checks the callers against both lists, not TARGETS alone."""
    seen = []
    monkeypatch.chdir(_REPO_ROOT)
    monkeypatch.setattr(sys, "argv", ["check_ort_versions.py"])
    monkeypatch.setattr(
        cov, "check_ort_cache_callers", lambda targets: seen.append(list(targets)) or []
    )
    cov.main()
    assert seen, "main() no longer checks the ort-cache callers"
    assert {p.as_posix() for p in seen[0]} >= {
        p.as_posix() for p in [*cov.TARGETS, *cov.GO_SHARED_LIB_TARGETS]
    }


def test_go_ort_cache_steps_pin_the_go_version(cov):
    """The Go steps that moved to ort-cache still yield the Go version."""
    for path, step in cov.GO_SHARED_LIB_SCOPES.items():
        section = cov.extract_scope((_REPO_ROOT / path).read_text(encoding="utf-8"), step)
        assert section is not None, (path, step)
        assert "actions/ort-cache" in section, (path, step)
        assert set(cov.find_versions(section)) == {_GO_VERSION_NOW}, (path, step)


def test_ort_cache_caller_outside_targets_fails(cov, monkeypatch, tmp_path):
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "new.yml").write_text(
        "jobs:\n  a:\n    steps:\n"
        "      - uses: ./.github/actions/ort-cache\n"
        "        with:\n          version: ${{ env.ONNXRUNTIME_VERSION }}\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    problems = cov.check_ort_cache_callers([])
    assert len(problems) == 1 and "new.yml" in problems[0]
    assert cov.check_ort_cache_callers([Path(".github/workflows/new.yml")]) == []


def test_composite_action_ort_cache_caller_outside_targets_fails(cov, monkeypatch, tmp_path):
    """A composite action pins the version it passes just like a workflow
    (build-cli builds the C++ CLI of three workflows)."""
    action = tmp_path / ".github" / "actions" / "build-x"
    action.mkdir(parents=True)
    (action / "action.yml").write_text(
        "runs:\n  using: composite\n  steps:\n"
        "    - uses: ./.github/actions/ort-cache\n"
        "      with:\n        version: '1.20.0'\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    problems = cov.check_ort_cache_callers([])
    assert len(problems) == 1 and "build-x/action.yml" in problems[0]
    assert cov.check_ort_cache_callers([Path(".github/actions/build-x/action.yml")]) == []


def test_partial_nuget_drift_in_build_test_cpp_fails(
    cov, monkeypatch, tmp_path, capsys
):
    """Only the Windows NuGet package name drifts; the env pin that the
    Linux / macOS ort-cache steps read stays at the canonical."""
    text = (_REPO_ROOT / ".github/workflows/_build-test-cpp.yml").read_text(
        encoding="utf-8"
    )
    needle = '$package = "microsoft.ml.onnxruntime.1.20.0.nupkg"'
    assert needle in text
    drifted = tmp_path / "_build-test-cpp.yml"
    drifted.write_text(
        text.replace(needle, '$package = "microsoft.ml.onnxruntime.1.19.0.nupkg"'),
        encoding="utf-8",
    )
    rc = _run_main_on(cov, monkeypatch, tmp_path, [drifted])
    assert rc == 1, capsys.readouterr().out


# multi-runtime-rtf.yml carries two ORT pins: the Go cell (1.24.4, the shared
# library onnxruntime_go loads; Go shared-library group, Issue #1133) and the
# C++ cell (canonical). Only the C++ step is part of the exact-match group.

_RTF = """\
jobs:
  rtf:
    steps:
      - name: Download ONNX Runtime for Go
        if: matrix.runtime == 'go'
        run: |
          ORT_VERSION=1.24.4
          bash scripts/install_onnxruntime_nuget.sh "${ORT_VERSION}" linux-x64 onnxruntime

      - name: Download ONNX Runtime for C++
        if: matrix.runtime == 'cpp'
        run: |
          ORT_VERSION=1.20.0
          bash scripts/install_onnxruntime_nuget.sh "${ORT_VERSION}" linux-x64 /tmp/ort

      - name: Compile C++ CLI
        run: cmake -S . -B build -DONNXRUNTIME_DIR=/tmp/ort-1.31.0
"""


def test_scoped_target_checks_only_its_step(cov, monkeypatch, tmp_path, capsys):
    rtf = tmp_path / "multi-runtime-rtf.yml"
    rtf.write_text(_RTF, encoding="utf-8")
    rc = _run_main_on(
        cov, monkeypatch, tmp_path, [rtf], {rtf: "Download ONNX Runtime for C++"}
    )
    out = capsys.readouterr().out
    assert rc == 0, out


def test_scoped_target_drift_fails(cov, monkeypatch, tmp_path, capsys):
    rtf = tmp_path / "multi-runtime-rtf.yml"
    rtf.write_text(
        _RTF.replace("ORT_VERSION=1.20.0", "ORT_VERSION=1.19.0"), encoding="utf-8"
    )
    rc = _run_main_on(
        cov, monkeypatch, tmp_path, [rtf], {rtf: "Download ONNX Runtime for C++"}
    )
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "1.19.0" in out


def test_scoped_target_missing_step_fails(cov, monkeypatch, tmp_path, capsys):
    """A renamed step must not silently empty the scope."""
    rtf = tmp_path / "multi-runtime-rtf.yml"
    rtf.write_text(
        _RTF.replace("Download ONNX Runtime for C++", "Fetch ORT (C++)"),
        encoding="utf-8",
    )
    rc = _run_main_on(
        cov, monkeypatch, tmp_path, [rtf], {rtf: "Download ONNX Runtime for C++"}
    )
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "Download ONNX Runtime for C++" in out


def test_real_cpp_cli_build_pins_the_canonical(cov):
    """The C++ CLI that multi-runtime-rtf.yml benchmarks is built by
    ./.github/actions/build-cli, which pins the canonical version; the
    workflow itself keeps only its Go pin."""
    action = Path(".github/actions/build-cli/action.yml")
    assert action in cov.TARGETS and action not in cov.TARGET_SCOPES
    text = (_REPO_ROOT / action).read_text(encoding="utf-8")
    assert set(cov.find_versions(text)) == {
        cov.extract_cmake_version(_REPO_ROOT / cov.CMAKE_FILE)
    }
    rtf = Path(".github/workflows/multi-runtime-rtf.yml")
    assert rtf not in cov.TARGETS
    assert cov.extract_scope((_REPO_ROOT / rtf).read_text(encoding="utf-8"),
                             "Download ONNX Runtime for C++") is None


def test_real_repository_passes(cov, monkeypatch, capsys):
    """Today's tree passes the strengthened gate (no known drift)."""
    monkeypatch.chdir(_REPO_ROOT)
    monkeypatch.setattr(sys, "argv", ["check_ort_versions.py", "--verbose"])
    rc = cov.main()
    out = capsys.readouterr().out
    assert rc == 0, out
    assert "(no matches)" not in out


# ---------------------------------------------------------------------------
# Issue #1133: the Go runtime loads the ORT shared library from the official
# NuGet package, and its version (1.24.4 today) was written out in five
# places that no gate compared (six since onnx-released-runtime.yml, #1442). The Go floor check only reads go.mod, which
# pins the ``onnxruntime_go`` binding, not the library it dlopens.
# ---------------------------------------------------------------------------

_GO_SITES = [
    ".github/workflows/go-ci.yml",
    ".github/workflows/runtime-parity-deep.yml",
    ".github/workflows/public-base-runtime.yml",
    ".github/workflows/multi-runtime-rtf.yml",
    ".github/workflows/onnx-released-runtime.yml",
    "src/go/docker/Dockerfile",
]
_GO_VERSION_NOW = "1.24.4"


def test_go_shared_lib_targets_are_the_six_sites(cov):
    assert sorted(str(p) for p in cov.GO_SHARED_LIB_TARGETS) == sorted(_GO_SITES)
    assert cov.GO_SHARED_LIB_SOURCE in cov.GO_SHARED_LIB_TARGETS


def _go_fixture(cov, monkeypatch, tmp_path, edit=None, nuget_edit=None):
    """Copy the six real Go sites and the NuGet install script into
    ``tmp_path``, apply ``edit(rel_path, text) -> text`` to each, point the
    gate at the copies and run ``main()`` with only the Go group active."""
    remap: dict[Path, Path] = {}
    for i, rel in enumerate(_GO_SITES):
        text = (_REPO_ROOT / rel).read_text(encoding="utf-8")
        if edit is not None:
            text = edit(rel, text)
        dst = tmp_path / f"{i}_{Path(rel).name}"
        dst.write_text(text, encoding="utf-8")
        remap[Path(rel)] = dst
    nuget = (_REPO_ROOT / "scripts/install_onnxruntime_nuget.sh").read_text(
        encoding="utf-8"
    )
    if nuget_edit is not None:
        nuget = nuget_edit(nuget)
    nuget_dst = tmp_path / "install_onnxruntime_nuget.sh"
    nuget_dst.write_text(nuget, encoding="utf-8")

    real_check = cov.check_go_shared_lib
    _setup_main_with_canonical(monkeypatch, tmp_path, cov)
    monkeypatch.setattr(cov, "check_go_shared_lib", real_check)
    monkeypatch.setattr(cov, "TARGETS", [])
    monkeypatch.setattr(cov, "TARGET_SCOPES", {})
    monkeypatch.setattr(cov, "FLOOR_TARGETS", [])
    monkeypatch.setattr(
        cov, "GO_SHARED_LIB_TARGETS", [remap[p] for p in cov.GO_SHARED_LIB_TARGETS]
    )
    monkeypatch.setattr(cov, "GO_SHARED_LIB_SOURCE", remap[cov.GO_SHARED_LIB_SOURCE])
    monkeypatch.setattr(
        cov,
        "GO_SHARED_LIB_SCOPES",
        {remap[p]: step for p, step in cov.GO_SHARED_LIB_SCOPES.items()},
    )
    monkeypatch.setattr(cov, "NUGET_INSTALL_SCRIPT", nuget_dst)
    return cov.main()


def test_go_shared_lib_real_copies_pass(cov, monkeypatch, tmp_path, capsys):
    rc = _go_fixture(cov, monkeypatch, tmp_path)
    out = capsys.readouterr().out
    assert rc == 0, out


@pytest.mark.parametrize("site", _GO_SITES)
def test_go_shared_lib_one_site_drift_fails(cov, monkeypatch, tmp_path, capsys, site):
    """Only one of the six sites moves to another version."""

    def edit(rel, text):
        if rel != site:
            return text
        assert _GO_VERSION_NOW in text
        return text.replace(_GO_VERSION_NOW, "1.24.5")

    rc = _go_fixture(cov, monkeypatch, tmp_path, edit)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "1.24.5" in out


def test_go_shared_lib_below_canonical_fails(cov, monkeypatch, tmp_path, capsys):
    """All six agree, the NuGet table knows the version, but it is below the
    C++ canonical (1.20.0)."""
    rc = _go_fixture(
        cov,
        monkeypatch,
        tmp_path,
        lambda _rel, text: text.replace(_GO_VERSION_NOW, "1.19.0"),
        lambda text: text.replace(f"{_GO_VERSION_NOW}:", "1.19.0:"),
    )
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "1.19.0" in out
    assert "below" in out


@pytest.mark.parametrize("site", _GO_SITES)
def test_go_shared_lib_site_with_zero_matches_fails(
    cov, monkeypatch, tmp_path, capsys, site
):
    """A site whose pin moved to a shape the gate does not read must fail,
    not print ``(no matches)`` and pass."""

    def edit(rel, text):
        if rel != site:
            return text
        return text.replace(_GO_VERSION_NOW, "latest")

    rc = _go_fixture(cov, monkeypatch, tmp_path, edit)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "no ORT version found" in out


def test_go_shared_lib_scoped_step_missing_fails(cov, monkeypatch, tmp_path, capsys):
    def edit(rel, text):
        if rel != ".github/workflows/multi-runtime-rtf.yml":
            return text
        return text.replace("Download ONNX Runtime for Go", "Fetch ORT (Go)")

    rc = _go_fixture(cov, monkeypatch, tmp_path, edit)
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "Download ONNX Runtime for Go" in out


def test_go_shared_lib_version_missing_from_nuget_table_fails(
    cov, monkeypatch, tmp_path, capsys
):
    """All six moved together to a version whose SHA-512 the install script
    does not have: CI would fail at download time, so the gate must too."""
    rc = _go_fixture(
        cov,
        monkeypatch,
        tmp_path,
        lambda _rel, text: text.replace(_GO_VERSION_NOW, "1.25.0"),
    )
    out = capsys.readouterr().out
    assert rc == 1, out
    assert "install_onnxruntime_nuget.sh" in out
    assert "1.25.0" in out


def test_go_shared_lib_scope_ignores_other_steps(cov, monkeypatch, tmp_path, capsys):
    """A C++ ORT pin (canonical 1.20.0) added to another step of
    multi-runtime-rtf.yml is outside the Go scope and must not count as Go
    drift."""

    def edit(rel, text):
        if rel != ".github/workflows/multi-runtime-rtf.yml":
            return text
        return text + (
            "      - name: Download ONNX Runtime for C++\n"
            "        uses: ./.github/actions/ort-cache\n"
            "        with:\n"
            "          package: nuget\n"
            "          version: '1.20.0'\n"
        )

    rc = _go_fixture(cov, monkeypatch, tmp_path, edit)
    assert rc == 0, capsys.readouterr().out


def test_go_shared_lib_source_outside_targets_fails(cov, monkeypatch, tmp_path):
    monkeypatch.setattr(cov, "GO_SHARED_LIB_TARGETS", [])
    failures = cov.check_go_shared_lib("1.20.0")
    assert failures and "GO_SHARED_LIB_SOURCE" in failures[0]


def test_nuget_versions_reads_case_labels(cov):
    text = (_REPO_ROOT / "scripts/install_onnxruntime_nuget.sh").read_text(
        encoding="utf-8"
    )
    assert {"1.20.0", _GO_VERSION_NOW} <= cov.nuget_versions(text, "linux-x64")
    assert "1.24.4" not in cov.nuget_versions(text, "osx-x64")


def test_real_repository_reports_go_shared_lib(cov, monkeypatch, capsys):
    monkeypatch.chdir(_REPO_ROOT)
    monkeypatch.setattr(sys, "argv", ["check_ort_versions.py", "--verbose"])
    rc = cov.main()
    out = capsys.readouterr().out
    assert rc == 0, out
    assert f"Go ORT shared library: {_GO_VERSION_NOW}" in out
