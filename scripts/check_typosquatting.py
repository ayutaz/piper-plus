#!/usr/bin/env python3
"""Typosquatting watch — 5-registry Levenshtein + homograph scan (M3.3).

PyPI / npm / crates.io / NuGet / Maven Central を週次 polling し、
``CANONICAL_NAMES`` (本リポジトリの全公開名) の類似名 package が publish
された場合に GitHub Issue を auto-create する supply-chain 監視 CLI。

判定の階層:

1. **canonical exact match** — canonical package そのもの (`piper-plus`,
   `@piper-plus/g2p` 等) は除外。
2. **allowlist** — `tests/fixtures/typosquatting-allowlist.json` に列挙された
   既知 false positive (`piper`, `piperjs` 等) も除外。
3. **Levenshtein distance ≤ max_distance** — ``CANONICAL_NAMES`` のどれか
   と 1〜2 文字違いなら suspicious と見なす。 default は 2。
4. **homograph attack** — `o↔0`, `l↔I`, ASCII↔Cyrillic 等を組合せで生成し、
   一致するものを別途検出。 距離計算より早く落とせる場合に短絡。

サブコマンド:

* ``fetch``    — registry の API を呼び、 候補名を JSON に書き出す。
                  取得が例外になった registry、 取得件数が ``MIN_ENTRIES``
                  未満の registry が 1 つでもあれば exit 3 (Issue #1063:
                  以前は workflow 内で失敗を握りつぶし、 PyPI を 1 件も
                  見ないまま success になっていた)。 PyPI には search API が
                  無いため、 公開名とその 1 文字違いを
                  ``https://pypi.org/pypi/<name>/json`` で 1 件ずつ引く。
* ``scan``     — ``fetch`` が書いた JSON (``--registry-fixture``) を読み、
                  classify する。
* ``classify`` — 候補 package 名 list (改行区切り) を読み、 typosquat か否か
                  だけを判定する純粋ロジック (test 容易性)。

stdlib only。 network を叩くのは ``fetch`` だけで、 HTTP は
``http_get_json`` 1 箇所に集約している (unit テストはここを差し替える)。
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ALLOWLIST = REPO_ROOT / "tests/fixtures/typosquatting-allowlist.json"

# Package names we are responsible for (across the 5 registries).
# Suspects are compared against every one of these (Issue #1063: the check
# used to compare against `piper-plus` only).
CANONICAL_NAMES = frozenset(
    {
        "piper-plus",
        "piper_plus",
        "piper-tts-plus",  # PyPI rename stub (src/python_stub)
        "@piper-plus/g2p",
        "piper-plus-cli",
        "piper-plus-g2p",
        "piper-plus-g2p-android",
        "piperplus.core",
        "piperplus.cli",
        "io.github.ayutaz:piper-plus-g2p-android",
    }
)

# Names published on PyPI. PyPI has no search API, so `fetch` looks up these
# names and every 1-character variant of them one by one.
PYPI_CANONICAL_NAMES = ("piper-plus", "piper-plus-g2p", "piper-tts-plus")

# Fewest candidate names each registry must yield. Fewer means the lookup is
# broken (endpoint moved, response shape changed, rate limited ...), and the
# run fails instead of reporting "suspects: 0". PyPI's floor is the number of
# our own published names, which every healthy lookup finds.
MIN_ENTRIES = {
    "pypi": len(PYPI_CANONICAL_NAMES),
    "npm": 20,
    "crates": 20,
    "nuget": 10,
    "maven": 1,
}

# Search queries for the registries that do have a search API.
SEARCH_QUERY = "piper"
SEARCH_URLS = {
    "npm": "https://registry.npmjs.org/-/v1/search?text={q}&size=250",
    "crates": "https://crates.io/api/v1/crates?q={q}&per_page=100",
    "nuget": "https://azuresearch-usnc.nuget.org/query?q={q}&take=100",
    "maven": "https://search.maven.org/solrsearch/select?q={q}&rows=100&wt=json",
}
PYPI_JSON_URL = "https://pypi.org/pypi/{name}/json"

HTTP_TIMEOUT = 20
HTTP_ATTEMPTS = 3
PYPI_WORKERS = 8
USER_AGENT = "piper-plus-typosquatting-watch/2.0"

# ASCII / leet / Cyrillic homograph pairs.
HOMOGRAPH_PAIRS = (
    ("l", "1"),
    ("l", "i"),
    ("i", "l"),
    ("o", "0"),
    ("e", "3"),
    ("i", "1"),
    ("p", "р"),  # ASCII p ↔ Cyrillic ер (U+0440)
    ("e", "е"),  # ASCII e ↔ Cyrillic ie (U+0435)
    ("a", "а"),  # ASCII a ↔ Cyrillic a (U+0430)
    ("s", "ѕ"),  # ASCII s ↔ Cyrillic dze (U+0455)
    ("c", "с"),  # ASCII c ↔ Cyrillic es (U+0441)
)


@dataclass(frozen=True)
class Suspect:
    name: str
    registry: str
    reason: str
    distance: int
    target: str = ""  # the canonical name the suspect resembles


def levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein(s2, s1)
    if not s2:
        return len(s1)
    previous = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current = [i + 1]
        for j, c2 in enumerate(s2):
            current.append(
                min(
                    previous[j + 1] + 1,
                    current[j] + 1,
                    previous[j] + (c1 != c2),
                )
            )
        previous = current
    return previous[-1]


def homograph_candidates(canonical: str) -> set[str]:
    """Generate every name that arises by applying one or more
    `HOMOGRAPH_PAIRS` substitutions to `canonical`.

    The function caps the combinatorial explosion at 2^16 candidates which
    is plenty for any name we publish (longest is 14 chars).
    """
    options: list[set[str]] = []
    for ch in canonical:
        opts = {ch}
        for a, b in HOMOGRAPH_PAIRS:
            if ch == a:
                opts.add(b)
            elif ch == b:
                opts.add(a)
        options.append(opts)
    total = 1
    for o in options:
        total *= len(o)
        if total > 65536:
            # Fall back to a no-substitution result so we never run away.
            return {canonical}
    result: set[str] = set()
    for combo in itertools.product(*options):
        result.add("".join(combo))
    result.discard(canonical)
    return result


def load_allowlist(path: Path = DEFAULT_ALLOWLIST) -> set[str]:
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    return {s.lower() for s in data.get("allowed", [])}


def is_canonical(name: str) -> bool:
    return name.lower() in {c.lower() for c in CANONICAL_NAMES}


def classify(
    candidates: list[tuple[str, str]],
    *,
    canonical: str | Iterable[str] | None = None,
    max_distance: int = 2,
    allowlist: set[str] | None = None,
) -> list[Suspect]:
    """candidates is a list of (registry, package_name) pairs.

    ``canonical`` defaults to every name in ``CANONICAL_NAMES``; a suspect is
    reported against the closest one. Returns the suspects in order,
    deduplicated by (registry, name).
    """
    allowlist = allowlist or set()
    if canonical is None:
        targets = sorted(c.lower() for c in CANONICAL_NAMES)
    elif isinstance(canonical, str):
        targets = [canonical.lower()]
    else:
        targets = sorted({c.lower() for c in canonical})
    homographs = {
        variant: target
        for target in targets
        for variant in homograph_candidates(target)
    }
    seen: set[tuple[str, str]] = set()
    out: list[Suspect] = []
    for registry, name in candidates:
        key = (registry, name.lower())
        if key in seen:
            continue
        seen.add(key)
        lower = name.lower()
        if is_canonical(name):
            continue
        if lower in allowlist:
            continue
        if lower in homographs:
            out.append(
                Suspect(
                    name=name,
                    registry=registry,
                    reason="homograph",
                    distance=0,
                    target=homographs[lower],
                )
            )
            continue
        dist, target = min((levenshtein(lower, t), t) for t in targets)
        if 0 < dist <= max_distance:
            out.append(
                Suspect(
                    name=name,
                    registry=registry,
                    reason="levenshtein",
                    distance=dist,
                    target=target,
                )
            )
    return out


# ---------------------------------------------------------------------------
# Registry polling (`fetch`)
# ---------------------------------------------------------------------------

_PYPI_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789-"
_PYPI_NAME_RE = re.compile(r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$")


def normalize_pypi_name(name: str) -> str:
    """PEP 503 normalisation: lower-case, runs of ``-_.`` become ``-``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _one_edit_variants(name: str) -> set[str]:
    out: set[str] = set()
    for i in range(len(name)):
        out.add(name[:i] + name[i + 1 :])  # deletion
        for ch in _PYPI_ALPHABET:
            out.add(name[:i] + ch + name[i + 1 :])  # substitution
    for i in range(len(name) - 1):
        out.add(name[:i] + name[i + 1] + name[i] + name[i + 2 :])  # transposition
    for i in range(len(name) + 1):
        for ch in _PYPI_ALPHABET:
            out.add(name[:i] + ch + name[i:])  # insertion
    return out


def pypi_lookup_names(canonicals: Iterable[str] = PYPI_CANONICAL_NAMES) -> list[str]:
    """Our PyPI names plus every valid 1-edit variant, PEP 503 normalised."""
    names: set[str] = set()
    for canonical in canonicals:
        base = normalize_pypi_name(canonical)
        names.add(base)
        for variant in _one_edit_variants(base):
            if "--" in variant or not _PYPI_NAME_RE.match(variant):
                continue
            names.add(variant)
    return sorted(names)


def http_get_json(url: str) -> object | None:
    """GET ``url`` and decode JSON. Returns ``None`` on HTTP 404.

    Any other failure (HTTP error, timeout, non-JSON body) is retried
    ``HTTP_ATTEMPTS`` times and then raised; callers must not swallow it.
    """
    req = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": USER_AGENT}
    )
    for attempt in range(1, HTTP_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if attempt == HTTP_ATTEMPTS:
                raise
        except (urllib.error.URLError, TimeoutError, ValueError):
            if attempt == HTTP_ATTEMPTS:
                raise
        time.sleep(2 ** (attempt - 1))
    raise AssertionError("unreachable")  # pragma: no cover


def _fetch_pypi(get: Callable[[str], object | None]) -> list[str]:
    def lookup(name: str) -> str | None:
        data = get(PYPI_JSON_URL.format(name=urllib.parse.quote(name)))
        if data is None:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("info"), dict):
            raise ValueError(f"unexpected PyPI response shape for {name!r}")
        return data["info"].get("name") or name

    with ThreadPoolExecutor(max_workers=PYPI_WORKERS) as pool:
        results = list(pool.map(lookup, pypi_lookup_names()))
    return [n for n in results if n]


def _fetch_search(registry: str, get: Callable[[str], object | None]) -> list[str]:
    url = SEARCH_URLS[registry].format(q=urllib.parse.quote(SEARCH_QUERY))
    data = get(url)
    if not isinstance(data, dict):
        raise ValueError(f"{registry} search returned no JSON object ({url})")
    if registry == "npm":
        items = [o.get("package", {}).get("name", "") for o in data["objects"]]
    elif registry == "crates":
        items = [c.get("name", "") for c in data["crates"]]
    elif registry == "nuget":
        items = [d.get("id", "") for d in data["data"]]
    elif registry == "maven":
        items = [d.get("a", "") for d in data["response"]["docs"]]
    else:  # pragma: no cover
        raise KeyError(registry)
    return [n for n in items if n]


def collect_candidates(
    get: Callable[[str], object | None] | None = None,
) -> dict[str, object]:
    """Poll every registry. Never raises for a registry failure; failures are
    recorded under ``errors`` and every registry's count under ``counts``."""
    get = get or http_get_json
    entries: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    errors: dict[str, str] = {}
    for registry in MIN_ENTRIES:
        try:
            if registry == "pypi":
                names = _fetch_pypi(get)
            else:
                names = _fetch_search(registry, get)
        except Exception as exc:  # recorded and turned into exit 3 below
            errors[registry] = f"{type(exc).__name__}: {exc}"
            names = []
        counts[registry] = len(names)
        if registry not in errors and len(names) < MIN_ENTRIES[registry]:
            errors[registry] = (
                f"only {len(names)} candidate(s); expected at least "
                f"{MIN_ENTRIES[registry]}"
            )
        entries.extend({"registry": registry, "name": n} for n in names)
    return {"entries": entries, "counts": counts, "errors": errors}


def render_markdown(suspects: list[Suspect], scanned: int) -> str:
    lines = [
        "## Typosquatting watch",
        "",
        f"Packages scanned: **{scanned}**, suspects: **{len(suspects)}**.",
        "",
        "Compared against: "
        + ", ".join(f"`{c}`" for c in sorted(CANONICAL_NAMES))
        + ".",
        "",
    ]
    if not suspects:
        lines.append("No suspicious package names this cycle.")
        return "\n".join(lines).rstrip() + "\n"
    lines.append("| Registry | Package | Resembles | Reason | Distance |")
    lines.append("|----------|---------|-----------|--------|----------|")
    for s in suspects:
        lines.append(
            f"| `{s.registry}` | `{s.name}` | `{s.target}` | {s.reason} | {s.distance} |"
        )
    return "\n".join(lines).rstrip() + "\n"


def cmd_classify(args: argparse.Namespace) -> int:
    text = (
        args.input.read_text(encoding="utf-8")
        if args.input
        else sys.stdin.read()
    )
    candidates: list[tuple[str, str]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" in line:
            registry, name = line.split("\t", 1)
        else:
            registry, name = "stdin", line
        candidates.append((registry.strip(), name.strip()))
    allowlist = load_allowlist(args.allowlist)
    suspects = classify(
        candidates,
        canonical=args.canonical,
        max_distance=args.max_distance,
        allowlist=allowlist,
    )
    md = render_markdown(suspects, scanned=len(candidates))
    print(md)
    if args.output:
        args.output.write_text(md, encoding="utf-8")
    if args.fail_on_suspect and suspects:
        return 1
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    """registry を polling して候補名 JSON を書く。 取得失敗・件数不足は exit 3。"""
    result = collect_candidates(http_get_json)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for registry, count in result["counts"].items():
        print(f"{registry}: {count} candidate name(s)")
    errors = result["errors"]
    if errors:
        for registry, message in errors.items():
            print(f"::error::{registry} lookup failed: {message}", file=sys.stderr)
        return 3
    print(f"collected {len(result['entries'])} candidate names")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    """``fetch`` が書いた JSON (``--registry-fixture``) の候補を classify する。"""
    if not args.registry_fixture:
        print(
            "scan requires --registry-fixture; run `fetch --output <file>` "
            "first to poll the registries.",
            file=sys.stderr,
        )
        return 2
    raw = json.loads(args.registry_fixture.read_text(encoding="utf-8"))
    candidates = [(entry["registry"], entry["name"]) for entry in raw.get("entries", [])]
    allowlist = load_allowlist(args.allowlist)
    suspects = classify(
        candidates,
        canonical=args.canonical,
        max_distance=args.max_distance,
        allowlist=allowlist,
    )
    md = render_markdown(suspects, scanned=len(candidates))
    print(md)
    if args.output:
        args.output.write_text(md, encoding="utf-8")
    return 1 if (suspects and args.fail_on_suspect) else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="Poll the registries and write candidates.")
    f.add_argument("--output", type=Path, required=True)
    f.set_defaults(func=cmd_fetch)
    for name, func in (("classify", cmd_classify), ("scan", cmd_scan)):
        s = sub.add_parser(name)
        s.add_argument(
            "--canonical",
            action="append",
            default=None,
            help="Compare against this name only (repeatable). "
            "Default: every name in CANONICAL_NAMES.",
        )
        s.add_argument("--max-distance", type=int, default=2)
        s.add_argument("--allowlist", type=Path, default=DEFAULT_ALLOWLIST)
        s.add_argument("--output", type=Path, default=None)
        s.add_argument("--fail-on-suspect", action="store_true")
        if name == "classify":
            s.add_argument(
                "--input",
                type=Path,
                default=None,
                help="One package per line; optional 'registry\\tname'.",
            )
        else:
            s.add_argument("--registry-fixture", type=Path, default=None)
        s.set_defaults(func=func)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
