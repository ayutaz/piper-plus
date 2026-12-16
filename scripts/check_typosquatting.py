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

* ``fetch``    — registry ごとに、 自分たちの公開名 (``REGISTRY_NAMES``) と
                  その 1 文字違い (削除・置換・挿入・隣接入れ替え) を、
                  「その名前の package があるか」の API で 1 件ずつ引き、
                  存在した名前を JSON に書き出す (Issue #1117: 以前の npm /
                  crates / NuGet / Maven は ``piper`` の search 上位 N 件しか
                  見ておらず、 上位に出ない類似名を見落とし得た)。 crates.io
                  だけは ``ids[]`` で最大 ``CRATES_BATCH`` 件ずつまとめて引き、
                  1 秒 1 回の制限 (crawler policy) を守って待つ。 取得が例外に
                  なった registry、 見つかった件数が ``MIN_ENTRIES`` (= 自分の
                  公開名の数) 未満の registry が 1 つでもあれば exit 3
                  (Issue #1063: 以前は workflow 内で失敗を握りつぶし、 何も
                  見ないまま success になっていた)。
* ``scan``     — ``fetch`` が書いた JSON (``--registry-fixture``) を読み、
                  classify する。
* ``classify`` — 候補 package 名 list (改行区切り) を読み、 typosquat か否か
                  だけを判定する純粋ロジック (test 容易性)。

stdlib only。 network を叩くのは ``fetch`` だけで、 HTTP は ``http_get``
1 箇所に集約している (unit テストはここを差し替える)。 404 は「無い」、
429 と 5xx は待って再試行、 それ以外の失敗は例外にする。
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

# Names we publish on each registry. `fetch` looks up these names and every
# 1-character variant of them, one name at a time (Issue #1117). Every entry
# must also be in CANONICAL_NAMES (tested).
REGISTRY_NAMES: dict[str, tuple[str, ...]] = {
    "pypi": ("piper-plus", "piper-plus-g2p", "piper-tts-plus"),
    "npm": ("piper-plus", "@piper-plus/g2p"),
    "crates": ("piper-plus", "piper-plus-cli", "piper-plus-g2p"),
    "nuget": ("piperplus.core", "piperplus.cli"),
    "maven": ("io.github.ayutaz:piper-plus-g2p-android",),
}
PYPI_CANONICAL_NAMES = REGISTRY_NAMES["pypi"]

# Fewest names each registry must yield: our own published names, which
# every healthy lookup finds. Fewer means the lookup is broken (endpoint
# moved, response shape changed, rate limited ...), and the run fails
# instead of reporting "suspects: 0".
MIN_ENTRIES = {registry: len(names) for registry, names in REGISTRY_NAMES.items()}

# Per-name lookup endpoints. Each answers 404 when the name does not exist.
PYPI_JSON_URL = "https://pypi.org/pypi/{name}/json"
NPM_URL = "https://registry.npmjs.org/{name}"
NUGET_URL = "https://api.nuget.org/v3-flatcontainer/{name}/index.json"
MAVEN_URL = "https://repo1.maven.org/maven2/{group_path}/{artifact}/maven-metadata.xml"
# crates.io: `ids[]` is an exact (case- and `-`/`_`-sensitive) match on the
# crate name; one request answers up to CRATES_BATCH names.
CRATES_URL = "https://crates.io/api/v1/crates?per_page=100&{ids}"
CRATES_BATCH = 50
CRATES_MIN_INTERVAL = 1.0  # crates.io crawler policy: at most 1 request/s

HTTP_TIMEOUT = 20
HTTP_ATTEMPTS = 3
MAX_RETRY_AFTER = 60
LOOKUP_WORKERS = 8
USER_AGENT = "piper-plus-typosquatting-watch/3.0"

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


# Registries where `-` and `_` spell the same name (PEP 503 for PyPI; crates.io
# refuses a crate whose name differs from an existing one only there). On
# these, `piper_plus_g2q` is compared as `piper-plus-g2q` (1 edit from
# `piper-plus-g2p`), not as 3 edits.
SEPARATOR_INSENSITIVE = frozenset({"pypi", "crates"})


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
        if registry in SEPARATOR_INSENSITIVE:
            lower = lower.replace("_", "-")
            if is_canonical(lower) or lower in allowlist:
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
# npm, NuGet and Maven names may also hold `.` and `_`.
_DOTTED_ALPHABET = _PYPI_ALPHABET + "._"
_NPM_PART_RE = re.compile(r"^[a-z0-9-][a-z0-9._-]*$")
_CRATE_RE = re.compile(r"^[a-z][a-z0-9-]*$")
_NUGET_RE = re.compile(r"^[a-z0-9_]+([.-][a-z0-9_]+)*$")
_MAVEN_GROUP_RE = re.compile(r"^[a-z0-9_-]+(\.[a-z0-9_-]+)*$")
_MAVEN_ARTIFACT_RE = re.compile(r"^[a-z0-9_-][a-z0-9_.-]*$")


def normalize_pypi_name(name: str) -> str:
    """PEP 503 normalisation: lower-case, runs of ``-_.`` become ``-``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _one_edit_variants(name: str, alphabet: str = _PYPI_ALPHABET) -> set[str]:
    out: set[str] = set()
    for i in range(len(name)):
        out.add(name[:i] + name[i + 1 :])  # deletion
        for ch in alphabet:
            out.add(name[:i] + ch + name[i + 1 :])  # substitution
    for i in range(len(name) - 1):
        out.add(name[:i] + name[i + 1] + name[i] + name[i + 2 :])  # transposition
    for i in range(len(name) + 1):
        for ch in alphabet:
            out.add(name[:i] + ch + name[i:])  # insertion
    return out


def _split_variants(name: str, sep: str, alphabet: str) -> set[str]:
    """1-edit variants of ``name`` that keep ``sep`` (npm scope `/`, Maven
    `:`) fixed and edit one side of it."""
    head, tail = name.split(sep, 1)
    return {f"{h}{sep}{tail}" for h in _one_edit_variants(head, alphabet)} | {
        f"{head}{sep}{t}" for t in _one_edit_variants(tail, alphabet)
    }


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


def _npm_valid(name: str) -> bool:
    if len(name) > 214:
        return False
    if name.startswith("@"):
        scope, sep, pkg = name[1:].partition("/")
        return bool(sep) and all(_NPM_PART_RE.match(p) for p in (scope, pkg))
    return bool(_NPM_PART_RE.match(name))


def _npm_lookup_names(canonicals: Iterable[str]) -> set[str]:
    names: set[str] = set()
    for canonical in canonicals:
        names.add(canonical)
        if canonical.startswith("@"):
            variants = {
                "@" + v for v in _split_variants(canonical[1:], "/", _DOTTED_ALPHABET)
            }
        else:
            variants = _one_edit_variants(canonical, _DOTTED_ALPHABET)
        names.update(v for v in variants if _npm_valid(v))
    return names


def _crates_lookup_names(canonicals: Iterable[str]) -> set[str]:
    """`ids[]` matches exactly, so each variant is asked for both with `-`
    and with `_` (crates.io treats them as the same name when publishing)."""
    names: set[str] = set()
    for canonical in canonicals:
        for variant in {canonical} | _one_edit_variants(canonical):
            if len(variant) <= 64 and _CRATE_RE.match(variant):
                names.add(variant)
                names.add(variant.replace("-", "_"))
    return names


def _nuget_lookup_names(canonicals: Iterable[str]) -> set[str]:
    names: set[str] = set()
    for canonical in canonicals:
        for variant in {canonical} | _one_edit_variants(canonical, _DOTTED_ALPHABET):
            if len(variant) <= 100 and _NUGET_RE.match(variant):
                names.add(variant)
    return names


def _maven_valid(coordinate: str) -> bool:
    group, _, artifact = coordinate.partition(":")
    return bool(_MAVEN_GROUP_RE.match(group) and _MAVEN_ARTIFACT_RE.match(artifact))


def _maven_lookup_names(canonicals: Iterable[str]) -> set[str]:
    names: set[str] = set()
    for canonical in canonicals:
        variants = {canonical} | _split_variants(canonical, ":", _DOTTED_ALPHABET)
        names.update(v for v in variants if _maven_valid(v))
    return names


def lookup_names(registry: str) -> list[str]:
    """Our names on ``registry`` plus every valid 1-character variant."""
    canonicals = REGISTRY_NAMES[registry]
    if registry == "pypi":
        return pypi_lookup_names(canonicals)
    builders = {
        "npm": _npm_lookup_names,
        "crates": _crates_lookup_names,
        "nuget": _nuget_lookup_names,
        "maven": _maven_lookup_names,
    }
    return sorted(builders[registry](canonicals))


def _retry_delay(exc: urllib.error.HTTPError | None, attempt: int) -> float:
    delay = float(2 ** (attempt - 1))
    header = exc.headers.get("Retry-After") if exc is not None and exc.headers else None
    if header and header.strip().isdigit():
        delay = max(delay, min(float(header.strip()), MAX_RETRY_AFTER))
    return delay


def http_get(url: str) -> bytes | None:
    """GET ``url`` and return the body. Returns ``None`` on HTTP 404.

    429 and 5xx (honouring ``Retry-After`` up to ``MAX_RETRY_AFTER`` s),
    timeouts and connection errors are retried ``HTTP_ATTEMPTS`` times and
    then raised; any other HTTP error is raised at once. Callers must not
    swallow the exception.
    """
    req = urllib.request.Request(
        url, headers={"Accept": "application/json", "User-Agent": USER_AGENT}
    )
    for attempt in range(1, HTTP_ATTEMPTS + 1):
        error: urllib.error.HTTPError | None = None
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code != 429 and exc.code < 500:
                raise
            if attempt == HTTP_ATTEMPTS:
                raise
            error = exc
        except (urllib.error.URLError, TimeoutError):
            if attempt == HTTP_ATTEMPTS:
                raise
        time.sleep(_retry_delay(error, attempt))
    raise AssertionError("unreachable")  # pragma: no cover


Getter = Callable[[str], "bytes | None"]


def _json_object(body: bytes, what: str) -> dict:
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError(f"unexpected {what} response: not a JSON object")
    return data


def _lookup_each(names: list[str], lookup: Callable[[str], str | None]) -> list[str]:
    with ThreadPoolExecutor(max_workers=LOOKUP_WORKERS) as pool:
        results = list(pool.map(lookup, names))
    return [n for n in results if n]


def _fetch_pypi(get: Getter) -> list[str]:
    def lookup(name: str) -> str | None:
        body = get(PYPI_JSON_URL.format(name=urllib.parse.quote(name)))
        if body is None:
            return None
        info = _json_object(body, f"PyPI {name!r}").get("info")
        if not isinstance(info, dict):
            raise ValueError(f"unexpected PyPI response shape for {name!r}")
        return info.get("name") or name

    return _lookup_each(lookup_names("pypi"), lookup)


def _fetch_npm(get: Getter) -> list[str]:
    def lookup(name: str) -> str | None:
        body = get(NPM_URL.format(name=urllib.parse.quote(name, safe="@")))
        if body is None:
            return None
        found = _json_object(body, f"npm {name!r}").get("name")
        if not isinstance(found, str) or not found:
            raise ValueError(f"unexpected npm response shape for {name!r}")
        return found

    return _lookup_each(lookup_names("npm"), lookup)


def _fetch_nuget(get: Getter) -> list[str]:
    def lookup(name: str) -> str | None:
        body = get(NUGET_URL.format(name=urllib.parse.quote(name)))
        if body is None:
            return None
        if not isinstance(_json_object(body, f"NuGet {name!r}").get("versions"), list):
            raise ValueError(f"unexpected NuGet response shape for {name!r}")
        return name

    return _lookup_each(lookup_names("nuget"), lookup)


def _fetch_maven(get: Getter) -> list[str]:
    def lookup(coordinate: str) -> str | None:
        group, _, artifact = coordinate.partition(":")
        url = MAVEN_URL.format(
            group_path=group.replace(".", "/"), artifact=urllib.parse.quote(artifact)
        )
        body = get(url)
        if body is None:
            return None
        if b"<metadata" not in body:
            raise ValueError(f"unexpected Maven metadata for {coordinate!r}")
        return coordinate

    return _lookup_each(lookup_names("maven"), lookup)


class _MinInterval:
    """Space successive calls at least ``seconds`` apart."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self._last: float | None = None

    def wait(self) -> None:
        now = time.monotonic()
        if self._last is not None:
            delay = self._last + self.seconds - now
            if delay > 0:
                time.sleep(delay)
                now = time.monotonic()
        self._last = now


def _fetch_crates(get: Getter) -> list[str]:
    names = lookup_names("crates")
    pace = _MinInterval(CRATES_MIN_INTERVAL)
    found: list[str] = []
    for start in range(0, len(names), CRATES_BATCH):
        batch = names[start : start + CRATES_BATCH]
        ids = "&".join("ids%5B%5D=" + urllib.parse.quote(n) for n in batch)
        pace.wait()
        body = get(CRATES_URL.format(ids=ids))
        if body is None:
            raise ValueError("crates.io returned 404 for the crate list endpoint")
        crates = _json_object(body, "crates.io").get("crates")
        if not isinstance(crates, list):
            raise ValueError("unexpected crates.io response shape: no 'crates' list")
        found.extend(c["name"] for c in crates if isinstance(c, dict) and c.get("name"))
    return found


_FETCHERS: dict[str, Callable[[Getter], list[str]]] = {
    "pypi": _fetch_pypi,
    "npm": _fetch_npm,
    "crates": _fetch_crates,
    "nuget": _fetch_nuget,
    "maven": _fetch_maven,
}


def collect_candidates(
    get: Getter | None = None,
    *,
    registries: Iterable[str] = tuple(MIN_ENTRIES),
) -> dict[str, object]:
    """Look up every registry. Never raises for a registry failure; failures
    are recorded under ``errors``, every registry's count under ``counts`` and
    its wall time under ``seconds``."""
    get = get or http_get
    entries: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    seconds: dict[str, float] = {}
    errors: dict[str, str] = {}
    for registry in registries:
        started = time.monotonic()
        try:
            names = _FETCHERS[registry](get)
        except Exception as exc:  # recorded and turned into exit 3 below
            errors[registry] = f"{type(exc).__name__}: {exc}"
            names = []
        seconds[registry] = round(time.monotonic() - started, 1)
        counts[registry] = len(names)
        if registry not in errors and len(names) < MIN_ENTRIES[registry]:
            errors[registry] = (
                f"only {len(names)} name(s) found; expected at least "
                f"{MIN_ENTRIES[registry]} (our own published names)"
            )
        entries.extend({"registry": registry, "name": n} for n in names)
    return {"entries": entries, "counts": counts, "seconds": seconds, "errors": errors}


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
    """registry を 1 件ずつ引いて候補名 JSON を書く。 取得失敗・件数不足は exit 3。"""
    result = collect_candidates(http_get)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for registry, count in result["counts"].items():
        print(
            f"{registry}: {count} name(s) found among "
            f"{len(lookup_names(registry))} looked up "
            f"({result['seconds'][registry]} s)"
        )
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
    f = sub.add_parser("fetch", help="Look up our names and their 1-char variants on every registry.")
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
