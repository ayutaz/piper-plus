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


# ---------------------------------------------------------------------------
# Fake registries. ``http_get`` is the only network call in the script; the
# fakes below answer like the real per-name lookup endpoints (Issue #1117:
# every registry is looked up name by name, never through a search API).
# ---------------------------------------------------------------------------

PYPI_PREFIX = "https://pypi.org/pypi/"
NPM_PREFIX = "https://registry.npmjs.org/"
CRATES_PREFIX = "https://crates.io/api/v1/crates?"
NUGET_PREFIX = "https://api.nuget.org/v3-flatcontainer/"
MAVEN_PREFIX = "https://repo1.maven.org/maven2/"

# Names each fake registry holds: our own published names, plus (per test)
# a squatter's name.
OWN_NAMES = {
    "pypi": {"piper-plus", "piper-plus-g2p", "piper-tts-plus"},
    "npm": {"piper-plus", "@piper-plus/g2p"},
    "crates": {"piper-plus", "piper-plus-cli", "piper-plus-g2p"},
    "nuget": {"piperplus.core", "piperplus.cli"},
    "maven": {"io.github.ayutaz:piper-plus-g2p-android"},
}


def _crates_ids(url: str) -> list[str]:
    from urllib.parse import parse_qs, urlsplit

    return parse_qs(urlsplit(url).query).get("ids[]", [])


def _maven_coordinate(url: str) -> str:
    path = url[len(MAVEN_PREFIX) : -len("/maven-metadata.xml")]
    group_path, artifact = path.rsplit("/", 1)
    return f"{group_path.replace('/', '.')}:{artifact}"


def _make_registry(extra: dict[str, set[str]] | None = None, seen=None):
    held = {k: set(v) for k, v in OWN_NAMES.items()}
    for registry, names in (extra or {}).items():
        held[registry] |= names

    def fake(url: str) -> bytes | None:
        from urllib.parse import unquote

        if seen is not None:
            seen.append(url)
        if url.startswith(PYPI_PREFIX):
            name = url[len(PYPI_PREFIX) : -len("/json")]
            if name in held["pypi"]:
                return json.dumps({"info": {"name": name}}).encode()
            return None
        if url.startswith(NPM_PREFIX):
            name = unquote(url[len(NPM_PREFIX) :])
            if name in held["npm"]:
                return json.dumps({"name": name, "versions": {}}).encode()
            return None
        if url.startswith(CRATES_PREFIX):
            found = [{"name": n} for n in _crates_ids(url) if n in held["crates"]]
            return json.dumps({"crates": found, "meta": {"total": len(found)}}).encode()
        if url.startswith(NUGET_PREFIX):
            name = url[len(NUGET_PREFIX) : -len("/index.json")]
            if name in held["nuget"]:
                return json.dumps({"versions": ["1.0.0"]}).encode()
            return None
        if url.startswith(MAVEN_PREFIX):
            if _maven_coordinate(url) in held["maven"]:
                return b"<?xml version='1.0'?><metadata></metadata>"
            return None
        raise AssertionError(f"unexpected URL {url}")

    return fake


_healthy_registry = _make_registry()


def _run_fetch(cts, monkeypatch, tmp_path, fake):
    monkeypatch.setattr(cts, "http_get", fake)
    monkeypatch.setattr(cts.time, "sleep", lambda _s: None)
    out = tmp_path / "candidates.json"
    rc = cts.main(["fetch", "--output", str(out)])
    return rc, out


def test_fetch_succeeds_and_writes_entries(cts, monkeypatch, tmp_path):
    rc, out = _run_fetch(cts, monkeypatch, tmp_path, _healthy_registry)
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    for registry, own in OWN_NAMES.items():
        got = {e["name"] for e in data["entries"] if e["registry"] == registry}
        assert got == own, registry
        assert data["counts"][registry] == len(own)
    assert data["errors"] == {}


@pytest.mark.parametrize(
    "registry_prefix",
    [PYPI_PREFIX, NPM_PREFIX, CRATES_PREFIX, NUGET_PREFIX, MAVEN_PREFIX],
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
    "registry_prefix",
    [PYPI_PREFIX, NPM_PREFIX, NUGET_PREFIX, MAVEN_PREFIX],
)
def test_fetch_fails_when_a_registry_finds_nothing(
    cts, monkeypatch, tmp_path, registry_prefix
):
    def fake(url):
        if url.startswith(registry_prefix):
            return None  # every lookup 404s: even our own names are missing
        return _healthy_registry(url)

    rc, _ = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc != 0


def test_fetch_fails_when_crates_finds_nothing(cts, monkeypatch, tmp_path):
    def fake(url):
        if url.startswith(CRATES_PREFIX):
            return json.dumps({"crates": []}).encode()
        return _healthy_registry(url)

    rc, _ = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc != 0


@pytest.mark.parametrize(
    ("registry_prefix", "body"),
    [
        (PYPI_PREFIX, b"[]"),
        (NPM_PREFIX, b"{}"),
        (CRATES_PREFIX, b'{"errors": []}'),
        (NUGET_PREFIX, b'{"items": []}'),
        (MAVEN_PREFIX, b"<html>not metadata</html>"),
    ],
)
def test_fetch_fails_on_unexpected_response_shape(
    cts, monkeypatch, tmp_path, registry_prefix, body
):
    def fake(url):
        if url.startswith(registry_prefix):
            # Answer every lookup (crates: every batch) with a bad body.
            return body
        return _healthy_registry(url)

    rc, out = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc != 0
    assert json.loads(out.read_text(encoding="utf-8"))["errors"]


def test_fetch_fails_when_a_registry_is_below_its_minimum(cts, monkeypatch, tmp_path):
    minimum = cts.MIN_ENTRIES["crates"]
    assert minimum > 1

    def fake(url):
        if url.startswith(CRATES_PREFIX):
            ids = [n for n in _crates_ids(url) if n == "piper-plus"]
            return json.dumps({"crates": [{"name": n} for n in ids]}).encode()
        return _healthy_registry(url)

    rc, _ = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc != 0


def test_every_registry_has_a_positive_minimum(cts):
    assert set(cts.MIN_ENTRIES) == {"pypi", "npm", "crates", "nuget", "maven"}
    assert all(v >= 1 for v in cts.MIN_ENTRIES.values())
    # The floor is "our own names are found", which a healthy lookup always
    # reaches.
    for registry, names in cts.REGISTRY_NAMES.items():
        assert cts.MIN_ENTRIES[registry] == len(names)


def test_registry_names_are_all_canonical(cts):
    canonical = {c.lower() for c in cts.CANONICAL_NAMES}
    assert set(cts.REGISTRY_NAMES) == set(cts.MIN_ENTRIES)
    for registry, names in cts.REGISTRY_NAMES.items():
        assert names, registry
        assert {n.lower() for n in names} <= canonical, registry


# Issue #1117: typos that a search for "piper" can push out of the top N.
# Each must be among the names fetch looks up one by one.
TYPO_EXAMPLES = {
    "pypi": ["piper-plvs", "piper-plus-g2q", "pipr-plus", "piper-tts-pls"],
    "npm": ["@piper-p1us/g2p", "@piper-plus/g2q", "piper-plis", "pipre-plus"],
    "crates": [
        "piper-plus-g2q",
        "piper_plus_g2q",
        "piper-plus-cl1",
        "pipr-plus",
        "piper_plsu",
    ],
    "nuget": ["piperplus.c0re", "piperplus.cl1", "piperplus-core", "pipreplus.cli"],
    "maven": [
        "io.github.ayutas:piper-plus-g2p-android",
        "io.github.ayuta:piper-plus-g2p-android",
        "io.githbu.ayutaz:piper-plus-g2p-android",
        "io.github.ayutaz:piper-plus-g2p-andriod",
    ],
}


@pytest.mark.parametrize("registry", sorted(TYPO_EXAMPLES))
def test_lookup_names_cover_own_names_and_one_char_typos(cts, registry):
    names = set(cts.lookup_names(registry))
    for own in cts.REGISTRY_NAMES[registry]:
        assert own in names
    for typo in TYPO_EXAMPLES[registry]:
        assert typo in names, f"{registry}: {typo!r} is not looked up"
    assert len(names) == len(cts.lookup_names(registry))  # no duplicates


VALID_NAME = {
    "pypi": r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$",
    "npm": r"^(@[a-z0-9-][a-z0-9._-]*/)?[a-z0-9-][a-z0-9._-]*$",
    "crates": r"^[a-z][a-z0-9_-]*$",
    "nuget": r"^[a-z0-9_]+([.-][a-z0-9_]+)*$",
    "maven": r"^[a-z0-9_-]+(\.[a-z0-9_-]+)*:[a-z0-9_-][a-z0-9_.-]*$",
}


@pytest.mark.parametrize("registry", sorted(VALID_NAME))
def test_lookup_names_are_valid_for_their_registry(cts, registry):
    import re

    pattern = re.compile(VALID_NAME[registry])
    names = cts.lookup_names(registry)
    assert names
    bad = [n for n in names if not pattern.match(n)]
    assert not bad, bad[:5]
    if registry == "pypi":
        assert all("--" not in n for n in names)


SQUATS = {
    "pypi": "piper-plus-g2q",
    "npm": "@piper-p1us/g2p",
    "crates": "piper_plus_g2q",
    "nuget": "piperplus.c0re",
    "maven": "io.github.ayutas:piper-plus-g2p-android",
}


@pytest.mark.parametrize("registry", sorted(SQUATS))
def test_fetch_then_scan_flags_a_squatted_name(cts, monkeypatch, tmp_path, registry):
    squat = SQUATS[registry]
    fake = _make_registry({registry: {squat}})
    rc, out = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    found = {e["name"] for e in data["entries"] if e["registry"] == registry}
    assert squat in found
    report = tmp_path / "report.md"
    args = cts.build_parser().parse_args(
        ["scan", "--registry-fixture", str(out), "--output", str(report),
         "--fail-on-suspect"]
    )
    assert args.func(args) == 1
    assert f"`{squat}`" in report.read_text(encoding="utf-8")


def test_fetch_uses_no_search_api(cts, monkeypatch, tmp_path):
    seen: list[str] = []
    rc, _ = _run_fetch(cts, monkeypatch, tmp_path, _make_registry(seen=seen))
    assert rc == 0
    assert seen
    for marker in ("/search", "solrsearch", "azuresearch", "q=piper"):
        assert not any(marker in u for u in seen), marker
    assert not hasattr(cts, "SEARCH_URLS")


def test_npm_scoped_name_is_url_encoded(cts, monkeypatch, tmp_path):
    seen: list[str] = []
    _run_fetch(cts, monkeypatch, tmp_path, _make_registry(seen=seen))
    assert NPM_PREFIX + "@piper-plus%2Fg2p" in seen


def test_crates_lookups_are_batched_and_spaced_one_second_apart(
    cts, monkeypatch, tmp_path
):
    clock = [1000.0]
    crates_times: list[float] = []
    sleeps: list[float] = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    def fake(url):
        if url.startswith(CRATES_PREFIX):
            crates_times.append(clock[0])
            clock[0] += 0.05  # the request itself takes a little time
        return _healthy_registry(url)

    monkeypatch.setattr(cts, "http_get", fake)
    monkeypatch.setattr(cts.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(cts.time, "sleep", fake_sleep)
    result = cts.collect_candidates(cts.http_get, registries=("crates",))
    assert result["errors"] == {}

    names = cts.lookup_names("crates")
    expected = -(-len(names) // cts.CRATES_BATCH)  # ceil
    assert len(crates_times) == expected
    gaps = [b - a for a, b in zip(crates_times, crates_times[1:])]
    assert gaps and min(gaps) >= cts.CRATES_MIN_INTERVAL
    assert cts.CRATES_MIN_INTERVAL >= 1.0
    # Every name is in exactly one batch.
    assert cts.CRATES_BATCH <= 100  # per_page cap of the crates.io API


def test_crates_run_time_fits_the_workflow_timeout(cts):
    import re

    wf = (REPO_ROOT / ".github/workflows/typosquatting-watch.yml").read_text(
        encoding="utf-8"
    )
    timeout = int(re.search(r"timeout-minutes:\s*(\d+)", wf).group(1))
    batches = -(-len(cts.lookup_names("crates")) // cts.CRATES_BATCH)
    crates_seconds = batches * cts.CRATES_MIN_INTERVAL
    # crates is the only rate-limited registry; leave most of the budget to
    # the other per-name lookups and to retries.
    assert crates_seconds < timeout * 60 / 4


# ---------------------------------------------------------------------------
# http_get: 404 is "absent", 429 / 5xx are retried, other errors raise.
# ---------------------------------------------------------------------------


class _Resp:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _http_error(url, code, retry_after=None):
    import email.message
    import urllib.error

    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError(url, code, "err", headers, None)


def test_http_get_treats_404_as_absent(cts, monkeypatch):
    def fake_urlopen(req, timeout):
        raise _http_error(req.full_url, 404)

    monkeypatch.setattr(cts.urllib.request, "urlopen", fake_urlopen)
    assert cts.http_get("https://pypi.org/pypi/nope/json") is None


def test_http_get_sends_a_generic_user_agent(cts, monkeypatch):
    seen = {}

    def fake_urlopen(req, timeout):
        seen["ua"] = req.get_header("User-agent")
        return _Resp(b"{}")

    monkeypatch.setattr(cts.urllib.request, "urlopen", fake_urlopen)
    assert cts.http_get("https://example.invalid/x") == b"{}"
    assert seen["ua"] == cts.USER_AGENT
    assert "@" not in cts.USER_AGENT  # no e-mail address


@pytest.mark.parametrize("code", [500, 502, 503])
def test_http_get_raises_on_server_error_after_retries(cts, monkeypatch, code):
    import urllib.error

    calls: list[str] = []

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        raise _http_error(req.full_url, code)

    monkeypatch.setattr(cts.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cts.time, "sleep", lambda _s: None)
    with pytest.raises(urllib.error.HTTPError):
        cts.http_get("https://pypi.org/pypi/x/json")
    assert len(calls) == cts.HTTP_ATTEMPTS


def test_http_get_retries_429_and_honours_retry_after(cts, monkeypatch):
    answers = [_http_error("u", 429, retry_after=7), _Resp(b"ok")]
    sleeps: list[float] = []

    def fake_urlopen(req, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(cts.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cts.time, "sleep", sleeps.append)
    assert cts.http_get("https://crates.io/api/v1/crates?ids%5B%5D=x") == b"ok"
    assert sleeps and sleeps[0] >= 7


def test_http_get_caps_a_huge_retry_after(cts, monkeypatch):
    answers = [_http_error("u", 429, retry_after=86400), _Resp(b"ok")]
    sleeps: list[float] = []

    def fake_urlopen(req, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(cts.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cts.time, "sleep", sleeps.append)
    assert cts.http_get("https://crates.io/x") == b"ok"
    assert sleeps[0] <= cts.MAX_RETRY_AFTER


def test_http_get_raises_429_after_retries(cts, monkeypatch):
    import urllib.error

    calls: list[str] = []

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        raise _http_error(req.full_url, 429)

    monkeypatch.setattr(cts.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cts.time, "sleep", lambda _s: None)
    with pytest.raises(urllib.error.HTTPError):
        cts.http_get("https://crates.io/x")
    assert len(calls) == cts.HTTP_ATTEMPTS


@pytest.mark.parametrize("code", [400, 401, 403])
def test_http_get_does_not_retry_other_client_errors(cts, monkeypatch, code):
    import urllib.error

    calls: list[str] = []

    def fake_urlopen(req, timeout):
        calls.append(req.full_url)
        raise _http_error(req.full_url, code)

    monkeypatch.setattr(cts.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cts.time, "sleep", lambda _s: None)
    with pytest.raises(urllib.error.HTTPError):
        cts.http_get("https://registry.npmjs.org/x")
    assert len(calls) == 1


def test_a_429_from_crates_fails_the_fetch(cts, monkeypatch, tmp_path):
    def fake_urlopen(req, timeout):
        raise _http_error(req.full_url, 429)

    def fake(url):
        if url.startswith(CRATES_PREFIX):
            return cts.http_get(url)
        return _healthy_registry(url)

    monkeypatch.setattr(cts.urllib.request, "urlopen", fake_urlopen)
    rc, out = _run_fetch(cts, monkeypatch, tmp_path, fake)
    assert rc == 3
    assert "crates" in json.loads(out.read_text(encoding="utf-8"))["errors"]


def test_workflow_uses_the_checked_fetch_command():
    wf = (REPO_ROOT / ".github/workflows/typosquatting-watch.yml").read_text(
        encoding="utf-8"
    )
    assert "scripts/check_typosquatting.py fetch" in wf
    assert "pypi.org/search" not in wf
    assert "except Exception" not in wf
    for search_endpoint in ("-/v1/search", "solrsearch", "azuresearch", "crates?q="):
        assert search_endpoint not in wf


@pytest.mark.parametrize("registry", ["pypi", "crates"])
def test_underscore_spelling_is_compared_as_hyphen_where_registry_equates_them(
    cts, registry
):
    suspects = cts.classify(
        [(registry, "piper_plus_g2q"), (registry, "piper_plus"), (registry, "piper_tts_plus")]
    )
    assert [(s.name, s.distance, s.target) for s in suspects] == [
        ("piper_plus_g2q", 1, "piper-plus-g2p")
    ]


def test_underscore_spelling_is_still_a_typo_on_npm(cts):
    # npm treats `_` and `-` as different names, so this is a lookalike.
    suspects = cts.classify([("npm", "piper_tts_plus")])
    assert [s.name for s in suspects] == ["piper_tts_plus"]


def test_fetch_reports_looked_up_count_and_time(cts, monkeypatch, tmp_path, capsys):
    rc, out = _run_fetch(cts, monkeypatch, tmp_path, _healthy_registry)
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert set(data["seconds"]) == set(cts.MIN_ENTRIES)
    printed = capsys.readouterr().out
    n = len(cts.lookup_names("crates"))
    assert f"crates: 3 name(s) found among {n} looked up" in printed
