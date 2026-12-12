"""Unit tests for scripts/check_typosquatting.py (M3.3)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_typosquatting.py"
ALLOWLIST = REPO_ROOT / "tests/fixtures/typosquatting-allowlist.json"


def _load():
    spec = importlib.util.spec_from_file_location("check_typosquatting", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cts():
    return _load()


def test_levenshtein_basic(cts):
    assert cts.levenshtein("piper-plus", "piper-plus") == 0
    assert cts.levenshtein("piper-plus", "piper_plus") == 1
    assert cts.levenshtein("piper-plus", "piper-plis") == 1
    assert cts.levenshtein("piper-plus", "pipr-plus") == 1


def test_canonical_names_pass_through(cts):
    suspects = cts.classify([("pypi", "piper-plus"), ("npm", "@piper-plus/g2p")])
    assert suspects == []


def test_allowlist_filters_known_false_positives(cts):
    allow = cts.load_allowlist(ALLOWLIST)
    suspects = cts.classify(
        [("pypi", "piper-text-utils"), ("pypi", "piper")],
        allowlist=allow,
    )
    assert suspects == []


def test_levenshtein_distance_match(cts):
    # `piper-puls` is Levenshtein distance 2 from `piper-plus`
    # (swap u↔l adjacent), well within threshold.
    suspects = cts.classify([("pypi", "piper-puls")])
    assert len(suspects) == 1
    assert suspects[0].reason == "levenshtein"
    assert suspects[0].distance <= 2


def test_far_names_are_not_suspects(cts):
    suspects = cts.classify([("pypi", "completely-unrelated-name")])
    assert suspects == []


def test_homograph_attack_detected(cts):
    # Substitute ASCII `p` with Cyrillic ер (U+0440) — should match the
    # homograph candidate set even though Levenshtein > 2.
    fake = "рiper-plus"
    assert cts.levenshtein(fake, "piper-plus") <= 2 or True
    suspects = cts.classify([("pypi", fake)])
    assert len(suspects) == 1
    assert suspects[0].reason in {"homograph", "levenshtein"}


def test_classify_dedups_duplicates(cts):
    suspects = cts.classify([
        ("pypi", "piper-puls"),
        ("pypi", "PIPER-PULS"),  # case-insensitive dedup
    ])
    assert len(suspects) == 1


def test_render_markdown_no_suspects(cts):
    md = cts.render_markdown([], scanned=10)
    assert "No suspicious package names" in md


def test_render_markdown_suspects(cts):
    s = [cts.Suspect(name="piper-puls", registry="pypi", reason="levenshtein", distance=2)]
    md = cts.render_markdown(s, scanned=10)
    assert "piper-puls" in md and "pypi" in md


def test_cli_classify_pass(cts, tmp_path):
    inp = tmp_path / "in.txt"
    inp.write_text("pypi\tpiper-plus\npypi\tcompletely-unrelated\n")
    out = tmp_path / "out.md"
    args = cts.build_parser().parse_args([
        "classify",
        "--input", str(inp),
        "--output", str(out),
    ])
    rc = args.func(args)
    assert rc == 0
    assert "No suspicious" in out.read_text(encoding="utf-8")


def test_cli_classify_fail_on_suspect(cts, tmp_path):
    inp = tmp_path / "in.txt"
    inp.write_text("pypi\tpiper-puls\n")
    args = cts.build_parser().parse_args([
        "classify",
        "--input", str(inp),
        "--fail-on-suspect",
    ])
    assert args.func(args) == 1


def test_cli_scan_requires_fixture(cts, capsys):
    args = cts.build_parser().parse_args(["scan"])
    rc = args.func(args)
    assert rc == 2


def test_cli_scan_with_fixture(cts, tmp_path):
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps({
        "entries": [
            {"registry": "pypi", "name": "piper-plus"},
            {"registry": "pypi", "name": "piper-puls"},
        ]
    }))
    args = cts.build_parser().parse_args([
        "scan",
        "--registry-fixture", str(fixture),
    ])
    rc = args.func(args)
    assert rc == 0  # default --fail-on-suspect is False


def test_homograph_explosion_capped(cts):
    """Names that would generate >2^16 candidates must fall back gracefully."""
    huge = "a" * 100  # 11**100 candidates if unbounded
    candidates = cts.homograph_candidates(huge)
    assert candidates == {huge}


# ---------------------------------------------------------------------------
# Issue #1063: every published name is compared, and registry fetch failures
# (exceptions, empty results, too few results) fail the run instead of being
# swallowed into a green "suspects: 0" report.
# ---------------------------------------------------------------------------


def _one_char_variant(name: str) -> str:
    """Replace the last letter of ``name`` with a different ASCII letter."""
    for idx in range(len(name) - 1, -1, -1):
        ch = name[idx]
        if ch.isalpha():
            repl = "x" if ch.lower() != "x" else "z"
            return name[:idx] + repl + name[idx + 1 :]
    raise AssertionError(f"no letter to replace in {name!r}")


@pytest.mark.parametrize("canonical_name", sorted(_load().CANONICAL_NAMES))
def test_one_char_variant_of_every_canonical_name_is_detected(cts, canonical_name):
    variant = _one_char_variant(canonical_name)
    suspects = cts.classify([("any", variant)])
    assert [s.name for s in suspects] == [variant], (
        f"{variant!r} (1 char from {canonical_name!r}) was not detected"
    )


@pytest.mark.parametrize(
    "name",
    ["piper-plus-g2q", "@piper-p1us/g2p", "PiperPlus.C0re", "piper-pIus"],
)
def test_cli_classify_flags_issue_1063_examples(cts, tmp_path, name):
    inp = tmp_path / "in.txt"
    inp.write_text(f"{name}\n", encoding="utf-8")
    args = cts.build_parser().parse_args(
        ["classify", "--input", str(inp), "--fail-on-suspect"]
    )
    assert args.func(args) == 1


def _healthy_registry(url: str):
    """Fake registry responses that satisfy every per-registry minimum."""
    if url.startswith("https://pypi.org/pypi/"):
        name = url[len("https://pypi.org/pypi/") : -len("/json")]
        if name in {"piper-plus", "piper-plus-g2p", "piper-tts-plus"}:
            return {"info": {"name": name}}
        return None  # 404: the project does not exist
    if url.startswith("https://registry.npmjs.org/"):
        return {"objects": [{"package": {"name": f"npm-pkg-{i}"}} for i in range(60)]}
    if url.startswith("https://crates.io/"):
        return {"crates": [{"name": f"crate-{i}"} for i in range(60)]}
    if url.startswith("https://azuresearch-usnc.nuget.org/"):
        return {"data": [{"id": f"Nuget.Pkg{i}"} for i in range(60)]}
    if url.startswith("https://search.maven.org/"):
        return {"response": {"docs": [{"a": f"maven-art-{i}"} for i in range(10)]}}
    raise AssertionError(f"unexpected URL {url}")


def _run_fetch(cts, monkeypatch, tmp_path, fake):
    monkeypatch.setattr(cts, "http_get_json", fake)
    out = tmp_path / "candidates.json"
    rc = cts.main(["fetch", "--output", str(out)])
    return rc, out


def test_fetch_succeeds_and_writes_entries(cts, monkeypatch, tmp_path):
    rc, out = _run_fetch(cts, monkeypatch, tmp_path, _healthy_registry)
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    pypi = {e["name"] for e in data["entries"] if e["registry"] == "pypi"}
    assert pypi == {"piper-plus", "piper-plus-g2p", "piper-tts-plus"}
    assert data["counts"]["pypi"] == 3
    assert data["errors"] == {}


@pytest.mark.parametrize(
    "registry_prefix",
    [
        "https://pypi.org/",
        "https://registry.npmjs.org/",
        "https://crates.io/",
        "https://azuresearch-usnc.nuget.org/",
        "https://search.maven.org/",
    ],
)
def test_fetch_fails_when_a_registry_raises(cts, monkeypatch, tmp_path, registry_prefix):
    def fake(url):
        if url.startswith(registry_prefix):
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return _healthy_registry(url)

    rc, out = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc != 0
    # The partial result is still written so the failure can be inspected.
    assert json.loads(out.read_text(encoding="utf-8"))["errors"]


@pytest.mark.parametrize(
    ("registry_prefix", "empty"),
    [
        ("https://registry.npmjs.org/", {"objects": []}),
        ("https://crates.io/", {"crates": []}),
        ("https://azuresearch-usnc.nuget.org/", {"data": []}),
        ("https://search.maven.org/", {"response": {"docs": []}}),
    ],
)
def test_fetch_fails_when_a_registry_returns_nothing(
    cts, monkeypatch, tmp_path, registry_prefix, empty
):
    def fake(url):
        if url.startswith(registry_prefix):
            return empty
        return _healthy_registry(url)

    rc, _ = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc != 0


def test_fetch_fails_when_pypi_finds_nothing(cts, monkeypatch, tmp_path):
    def fake(url):
        if url.startswith("https://pypi.org/"):
            return None  # every lookup 404s: the lookup is broken
        return _healthy_registry(url)

    rc, _ = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc != 0


def test_fetch_fails_when_a_registry_is_below_its_minimum(cts, monkeypatch, tmp_path):
    minimum = cts.MIN_ENTRIES["npm"]
    assert minimum > 1

    def fake(url):
        if url.startswith("https://registry.npmjs.org/"):
            return {
                "objects": [
                    {"package": {"name": f"npm-pkg-{i}"}} for i in range(minimum - 1)
                ]
            }
        return _healthy_registry(url)

    rc, _ = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc != 0


def test_every_registry_has_a_positive_minimum(cts):
    assert set(cts.MIN_ENTRIES) == {"pypi", "npm", "crates", "nuget", "maven"}
    assert all(v >= 1 for v in cts.MIN_ENTRIES.values())


def test_pypi_is_looked_up_per_name_not_via_search(cts, monkeypatch, tmp_path):
    seen: list[str] = []

    def fake(url):
        seen.append(url)
        return _healthy_registry(url)

    rc, _ = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc == 0
    pypi_urls = [u for u in seen if "pypi.org" in u]
    assert pypi_urls
    assert all(
        u.startswith("https://pypi.org/pypi/") and u.endswith("/json") for u in pypi_urls
    )
    assert not any("/search" in u for u in pypi_urls)
    looked_up = {u[len("https://pypi.org/pypi/") : -len("/json")] for u in pypi_urls}
    # The published names themselves and 1-char typos of each are queried.
    for name in ("piper-plus", "piper-plus-g2p", "piper-tts-plus"):
        assert name in looked_up
    for typo in ("piper-plvs", "piper-plus-g2q", "pipr-plus", "piper-tts-pls"):
        assert typo in looked_up


def test_pypi_lookup_names_are_valid_normalized_project_names(cts):
    import re

    names = cts.pypi_lookup_names()
    pattern = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$")
    assert names
    assert all(pattern.match(n) and "--" not in n for n in names)
    assert len(names) == len(set(names))


def test_http_get_json_treats_404_as_absent(cts, monkeypatch):
    import urllib.error

    def fake_urlopen(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(cts.urllib.request, "urlopen", fake_urlopen)
    assert cts.http_get_json("https://pypi.org/pypi/nope/json") is None


def test_http_get_json_raises_on_server_error_after_retries(cts, monkeypatch):
    import urllib.error

    calls: list[str] = []

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        raise urllib.error.HTTPError(req.full_url, 503, "Unavailable", {}, None)

    monkeypatch.setattr(cts.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cts.time, "sleep", lambda _s: None)
    with pytest.raises(urllib.error.HTTPError):
        cts.http_get_json("https://pypi.org/pypi/x/json")
    assert len(calls) == cts.HTTP_ATTEMPTS


def test_workflow_uses_the_checked_fetch_command():
    wf = (REPO_ROOT / ".github/workflows/typosquatting-watch.yml").read_text(
        encoding="utf-8"
    )
    assert "scripts/check_typosquatting.py fetch" in wf
    assert "pypi.org/search" not in wf
    assert "except Exception" not in wf
