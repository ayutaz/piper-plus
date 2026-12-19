#!/usr/bin/env python3
# editorconfig-checker-disable-file (docstring uses 2-space indented lists)
"""Voice catalog parity checker across the runtime catalog mirrors.

`test/model_resolution_vectors.json` の `voice_catalog` を canonical source
として、各ランタイム (Python / C++ / Rust / C# / Go / WASM) の voice catalog
mirror の `repo_id` / `onnx_file` / `config_file` / `revision`、モデル名
(`key` と `aliases` のすべて)、利用案内 (`notice` / `notice_files`) を確認する。

Why: voice catalog は各ランタイムで「JSON ファイル」または「ハードコード」
の形で分散しており、Python と C++ は JSON、Rust/C#/Go はソース内ハード
コード。drift すると `--model tsukuyomi` がランタイムによって違う ONNX を
引いたり、alias 解決に失敗したり、利用案内の文面がランタイムごとに
食い違ったりする。

検証粒度: 各 catalog entry について以下を assert
  - full mirror (catalog を持つランタイム):
      - canonical の `repo_id` / `onnx_file` / `config_file` と任意の `revision` が出現
      - canonical の `key` と `aliases` の**すべて**が文字列リテラル
        (`"name"` か `'name'`) として出現。部分一致は数えない
        (`"ja-tsukuyomi"` は `tsukuyomi` の代わりにならない)
      - canonical の `notice` の各行と `notice_files` の各要素が出現
  - optional alias mirror (名前 → repo の対応だけを持つもの):
      - `repo_id`、`key` と `aliases` のすべて (文字列リテラル)、
        `notice` を持つ entry では `notice` の各行と `notice_files`
  - notice mirror (学習側 Python の旧カタログ。全モデルは持たない):
      - `notice` を持つ entry についてだけ、`repo_id`、`notice` の各行、
        `notice_files` の各要素が出現

エントリごとの値 (Issue #1083 項目 6):
  - `description`: 正本の各 entry が持ち、説明文を持つ写し
    (`DESCRIPTION_MIRRORS`) の同じ entry の説明文が完全一致する。
    持たない写しは `DESCRIPTION_EXEMPT` に理由を書く
  - size: 正本は `docs/spec/model-sha256-manifest.toml` の published entry の
    `bytes` (カタログには持たせない)。size を持つ写し (`SIZE_MIRRORS`) の
    カタログのファイルの size が manifest の `bytes` と一致する。
    持たない写しは `SIZE_EXEMPT` に理由を書く

これは完全な byte-for-byte 比較ではなく、「**同じモデルを指し、同じ
案内を持っている**」を保証する subset 比較。フィールド名や hard-code 表現は
言語固有でよい。mirror 側の `\\uXXXX` エスケープは照合前に文字へ戻す。
案内文の行には `"` と `\\` を入れない規則なので、各言語の文字列リテラル
にそのまま書ける (docs/reference/model-resolution.md §9)。

Source of truth: test/model_resolution_vectors.json (voice_catalog section)
and docs/spec/model-sha256-manifest.toml (published `bytes`, for sizes)

Usage:
    python scripts/check_voice_catalog_parity.py

Exit codes:
    0 -- all runtime mirrors carry the canonical names / files / notices
    1 -- drift detected
"""

from __future__ import annotations

import ast
import json
import posixpath
import re
import sys
import tomllib
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent

CANONICAL = REPO_ROOT / "test/model_resolution_vectors.json"
# Canonical file sizes: the published entries' `bytes` (PR #1307 decision).
MANIFEST = REPO_ROOT / "docs/spec/model-sha256-manifest.toml"

# Runtime mirrors that hold a full catalog. Each maps a label to the source
# file we will text-search. Python and C++ are JSON; Rust/C#/Go are source
# code. The check is identical (substring presence) for all of them.
MIRRORS: dict[str, Path] = {
    # NOTE: `src/python_run/piper_plus/voices.json` contains the 97-language
    # rhasspy upstream catalog only; piper-plus-specific models live in
    # `download.py`'s `PIPER_PLUS_VOICES` registry instead.
    "Python download.py": REPO_ROOT / "src/python_run/piper_plus/download.py",
    "C++ piper_plus_voices.json": REPO_ROOT / "src/cpp/piper_plus_voices.json",
    "C++ embedded catalog": REPO_ROOT / "src/cpp/model_manager.cpp",
    "Rust model_download.rs": REPO_ROOT / "src/rust/piper-core/src/model_download.rs",
    "C# VoiceCatalog.cs": REPO_ROOT
    / "src/csharp/PiperPlus.Core/Config/VoiceCatalog.cs",
    "Go voice_catalog.go": REPO_ROOT / "src/go/piperplus/voice_catalog.go",
    "WASM model-manager.js": REPO_ROOT
    / "src/wasm/openjtalk-web/src/model-manager.js",
}

# Kept as an extension point for callers that supply an alias-only mirror.
# The in-tree WASM catalog is a full model mirror and is checked above.
ALIAS_MIRRORS: dict[str, Path] = {}

# Mirrors that only carry the usage notice for the entries that have one.
# The training-side Python catalog is a separate legacy registry without the
# public base, so only the repo and the notice are compared.
NOTICE_MIRRORS: dict[str, Path] = {
    "Python piper_train model_manager.py": REPO_ROOT
    / "src/python/piper_train/model_manager.py",
}

# Mirrors whose entries carry a description; it must equal the canonical one.
DESCRIPTION_MIRRORS = frozenset(
    {
        "Python download.py",
        "Python piper_train model_manager.py",
        "C++ piper_plus_voices.json",
        "C++ embedded catalog",
        "Rust model_download.rs",
        "C# VoiceCatalog.cs",
    }
)
DESCRIPTION_EXEMPT: dict[str, str] = {
    "Go voice_catalog.go": (
        "VoiceCatalogEntry has no description field, and the Go --list-models "
        "lists the downloaded cache, not the catalog"
    ),
    "WASM model-manager.js": (
        "VOICE_CATALOG holds only the fields name resolution needs; the "
        "browser package has no --list-models"
    ),
}

# Mirrors whose entries carry file sizes; each must equal the manifest bytes.
SIZE_MIRRORS = frozenset(
    {
        "Python download.py",
        "Python piper_train model_manager.py",
        "C++ piper_plus_voices.json",
        "C++ embedded catalog",
        "Rust model_download.rs",
        "C# VoiceCatalog.cs",
        "Go voice_catalog.go",
    }
)
SIZE_EXEMPT: dict[str, str] = {
    "WASM model-manager.js": (
        "VOICE_CATALOG has no size field; the browser download does not "
        "compare sizes"
    ),
}
# Rust's ModelInfo carries one `size_bytes`, for the ONNX file only.
ONNX_SIZE_ONLY_MIRRORS = frozenset({"Rust model_download.rs"})

_UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")


def normalize_mirror_text(text: str) -> str:
    """Turn `\\uXXXX` escapes into characters so escaped mirrors still match."""
    return _UNICODE_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text)


def load_canonical(path: Path = CANONICAL) -> dict[str, dict]:
    """Return canonical `voice_catalog` section keyed by catalog key."""
    if not path.exists():
        print(f"ERROR: canonical missing: {path}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(path.read_text(encoding="utf-8"))
    catalog = data.get("voice_catalog", {})
    if not catalog:
        print(
            f"ERROR: canonical {path} has empty voice_catalog section",
            file=sys.stderr,
        )
        sys.exit(1)
    # Filter out keys starting with underscore (e.g. `_comment`).
    return {k: v for k, v in catalog.items() if not k.startswith("_")}


def validate_canonical_notice(entry_key: str, entry: dict) -> list[str]:
    """Notice lines must be literal-safe in every runtime's source."""
    failures: list[str] = []
    for line in entry.get("notice", []):
        if not line.strip():
            failures.append(f"  [canonical] {entry_key}: notice has an empty line")
        if '"' in line or "\\" in line:
            failures.append(
                f"  [canonical] {entry_key}: notice line must not contain '\"' or "
                f"'\\\\': {line!r}"
            )
    if entry.get("notice") and not entry.get("notice_files"):
        failures.append(f"  [canonical] {entry_key}: notice without notice_files")
    return failures


def validate_canonical_description(entry_key: str, entry: dict) -> list[str]:
    """Every entry needs one description that is literal-safe in every runtime."""
    description = entry.get("description")
    if not isinstance(description, str) or not description.strip():
        return [f"  [canonical] {entry_key}: description is missing or empty"]
    if '"' in description or "\\" in description:
        return [
            f"  [canonical] {entry_key}: description must not contain '\"' or "
            f"'\\\\': {description!r}"
        ]
    return []


def _notice_failures(
    entry_key: str, entry: dict, mirror_label: str, text: str
) -> list[str]:
    failures: list[str] = []
    for line in entry.get("notice", []):
        if line not in text:
            failures.append(
                f"  [{mirror_label}] {entry_key}: notice line not found: {line!r}"
            )
    for file_name in entry.get("notice_files", []):
        if file_name not in text:
            failures.append(
                f"  [{mirror_label}] {entry_key}: notice_files entry '{file_name}' "
                "not found"
            )
    return failures


def _has_literal(text: str, value: str) -> bool:
    """Whether `value` appears as a whole string literal (either quote style)."""
    return f'"{value}"' in text or f"'{value}'" in text


def _name_failures(
    entry_key: str, entry: dict, mirror_label: str, text: str
) -> list[str]:
    names = [entry.get("key", entry_key), *entry.get("aliases", [])]
    return [
        f"  [{mirror_label}] {entry_key}: name '{name}' not found as a string literal"
        for name in names
        if not _has_literal(text, name)
    ]


STRUCTURED_MIRRORS = {
    "C++ piper_plus_voices.json",
    "C++ embedded catalog",
    "Python download.py",
    "Rust model_download.rs",
    "C# VoiceCatalog.cs",
    "Go voice_catalog.go",
    "WASM model-manager.js",
}


def _source_blocks(text: str, marker: str) -> list[str]:
    """Split a source catalog into top-level blocks beginning at ``marker``."""
    starts = [match.start() for match in re.finditer(rf"(?m)^\s*{marker}", text)]
    return [
        text[start : starts[index + 1] if index + 1 < len(starts) else len(text)]
        for index, start in enumerate(starts)
    ]


def _identity_metadata_failures(
    entry_key: str,
    entry: dict,
    mirror_label: str,
    mirror_entry: dict,
    *,
    files: dict | list[str] | None,
    compare_name: bool = True,
) -> list[str]:
    """Compare fields that identify one catalog entry, not file-wide presence."""
    failures: list[str] = []
    expected_key = entry.get("key", entry_key)
    if mirror_entry.get("key") != expected_key:
        failures.append(f"  [{mirror_label}] {entry_key}: key is not identity-aligned")
    if compare_name and mirror_entry.get("name") != entry.get("name"):
        failures.append(f"  [{mirror_label}] {entry_key}: name is not identity-aligned")
    if mirror_entry.get("repo_id") != entry.get("repo_id"):
        failures.append(f"  [{mirror_label}] {entry_key}: repo_id is not identity-aligned")
    if "revision" in entry and mirror_entry.get("revision") != entry["revision"]:
        failures.append(
            f"  [{mirror_label}] {entry_key}: revision is not identity-aligned"
        )
    if set(mirror_entry.get("aliases", [])) != set(entry.get("aliases", [])):
        failures.append(f"  [{mirror_label}] {entry_key}: aliases are not identity-aligned")

    if isinstance(files, dict):
        file_names = set(files)
    elif isinstance(files, list):
        file_names = set(files)
    else:
        file_names = set()
    expected_files = {entry.get("onnx_file"), entry.get("config_file")} - {None}
    if not expected_files.issubset(file_names):
        failures.append(f"  [{mirror_label}] {entry_key}: files are not identity-aligned")
    return failures


def _json_catalog_from_text(text: str, marker: str | None = None) -> dict | None:
    """Load a JSON object from a standalone file or a C++ raw string."""
    payload = text
    if marker is not None:
        match = re.search(
            rf"{re.escape(marker)}\s*=\s*R\"JSON\(\s*(.*?)\s*\)JSON\"",
            text,
            re.DOTALL,
        )
        if not match:
            return None
        payload = match.group(1)
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _python_voice_catalog(text: str, name: str = "PIPER_PLUS_VOICES") -> dict | None:
    """Read a literal catalog assignment (``name``) without executing code."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    for node in tree.body:
        value = None
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            value = node.value
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            value = node.value
            targets = [node.target]
        if value is None or not any(
            isinstance(target, ast.Name) and target.id == name
            for target in targets
        ):
            continue
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _go_voice_catalog(text: str) -> dict[str, dict] | None:
    """Parse the bounded embeddedCatalog initializer used by the Go runtime."""
    start = text.find("var embeddedCatalog = []VoiceCatalogEntry{")
    end = text.find("\n}\n\n// FindVoice", start)
    if start < 0 or end < 0:
        return None
    body = text[start:end]
    entries: dict[str, dict] = {}
    block_re = re.compile(r"(?ms)^\t\{\n(?P<body>.*?)^\t\},$")
    for match in block_re.finditer(body):
        block = match.group("body")
        key_match = re.search(r'(?m)^\s*Key:\s*"([^"]+)"', block)
        if not key_match:
            continue
        aliases_match = re.search(
            r"(?ms)^\s*Aliases:\s*\[\]string\{(?P<aliases>.*?)\}", block
        )
        entries[key_match.group(1)] = {
            "key": key_match.group(1),
            "name": _quoted_field(block, "Name"),
            "repo_id": _quoted_field(block, "RepoID"),
            "revision": _quoted_field(block, "Revision"),
            "aliases": (
                re.findall(r'"([^"]+)"', aliases_match.group("aliases"))
                if aliases_match
                else []
            ),
            "files": re.findall(r'RelativePath:\s*"([^"]+)"', block),
            "sizes": {
                path: int(size.replace("_", ""))
                for path, size in re.findall(
                    r'RelativePath:\s*"([^"]+)",\s*SizeBytes:\s*([0-9_]+)', block
                )
            },
        }
    return entries


def _wasm_voice_catalog(text: str) -> dict[str, dict] | None:
    """Parse the bounded literal VOICE_CATALOG block without executing JS."""
    start = text.find("const VOICE_CATALOG = Object.freeze([")
    end = text.find("\n]);", start)
    if start < 0 or end < 0:
        return None
    body = text[start:end]
    entries: dict[str, dict] = {}
    block_re = re.compile(r"Object\.freeze\(\{(?P<body>.*?)\}\),", re.DOTALL)
    field_re = {
        field: re.compile(rf"\b{field}:\s*\"([^\"]*)\"")
        for field in ("key", "repoId", "onnxFile", "configFile", "revision")
    }
    aliases_re = re.compile(
        r"\baliases:\s*Object\.freeze\(\[(?P<aliases>.*?)\]\)", re.DOTALL
    )
    for match in block_re.finditer(body):
        block = match.group("body")
        key_match = field_re["key"].search(block)
        if not key_match:
            continue
        aliases_match = aliases_re.search(block)
        files: list[str] = []
        for field in ("onnxFile", "configFile"):
            field_match = field_re[field].search(block)
            if field_match:
                files.append(field_match.group(1))
        entries[key_match.group(1)] = {
            "key": key_match.group(1),
            "repo_id": (
                field_re["repoId"].search(block).group(1)
                if field_re["repoId"].search(block)
                else None
            ),
            "revision": (
                field_re["revision"].search(block).group(1)
                if field_re["revision"].search(block)
                else None
            ),
            "aliases": (
                re.findall(r'"([^\"]+)"', aliases_match.group("aliases"))
                if aliases_match
                else []
            ),
            "files": files,
        }
    return entries


def _quoted_field(block: str, field: str) -> str | None:
    match = re.search(rf"\b{re.escape(field)}:\s*\"([^\"]*)\"", block)
    return match.group(1) if match else None


def _rust_registry_blocks(text: str, repo: str) -> list[str]:
    """``ModelInfo`` blocks of the Rust built-in registry that name ``repo``.

    Rust's legacy registry uses a runtime-specific model name, so its repo
    URL is the stable identity key for the structured checks.
    """
    production = text.split("\n#[cfg(test)]", 1)[0]
    registry_start = production.find("pub fn builtin_registry()")
    registry_end = production.find("/// Catalog keys", registry_start)
    if registry_start >= 0 and registry_end > registry_start:
        production = production[registry_start:registry_end]
    return [
        block for block in _source_blocks(production, r"ModelInfo\s*\{") if repo in block
    ]


def _json_like_record(mirror_entry: object) -> dict | str:
    """Description and sizes of a JSON / Python-literal catalog entry."""
    if not isinstance(mirror_entry, dict):
        return "identity key is missing"
    files = mirror_entry.get("files")
    sizes: dict[str, object] = {}
    if isinstance(files, dict):
        for path, info in files.items():
            if isinstance(info, dict) and "size_bytes" in info:
                sizes[path] = info["size_bytes"]
    return {"description": mirror_entry.get("description"), "sizes": sizes}


def mirror_record(
    entry_key: str, entry: dict, mirror_label: str, text: str
) -> dict | str | None:
    """Return ``{"description", "sizes"}`` of one entry in one mirror.

    A string is a failure reason. ``None`` means the mirror does not carry
    this entry at all, which only the training-side registry may do (it has
    no zero-shot base); the identity checks cover the other mirrors.
    """
    if mirror_label in {"C++ piper_plus_voices.json", "C++ embedded catalog"}:
        catalog = _json_catalog_from_text(
            text,
            "PIPER_PLUS_CATALOG_JSON" if mirror_label == "C++ embedded catalog" else None,
        )
        if catalog is None:
            return "invalid catalog JSON"
        return _json_like_record(catalog.get(entry_key))

    if mirror_label in {"Python download.py", "Python piper_train model_manager.py"}:
        name = (
            "PIPER_PLUS_VOICES"
            if mirror_label == "Python download.py"
            else "_BUILTIN_CATALOG"
        )
        catalog = _python_voice_catalog(text, name)
        if catalog is None:
            return f"{name} is not a literal catalog"
        if mirror_label != "Python download.py" and entry_key not in catalog:
            return None
        return _json_like_record(catalog.get(entry_key))

    if mirror_label == "Go voice_catalog.go":
        catalog = _go_voice_catalog(text)
        if catalog is None:
            return "embeddedCatalog is not parseable"
        if entry_key not in catalog:
            return "identity key is missing"
        return {"description": None, "sizes": catalog[entry_key]["sizes"]}

    if mirror_label == "C# VoiceCatalog.cs":
        blocks = [
            block
            for block in _source_blocks(text, r"new VoiceInfo\(")
            if f'Key: "{entry_key}"' in block
        ]
        if len(blocks) != 1:
            return f"expected one identity block, found {len(blocks)}"
        block = blocks[0]
        description = re.search(r'\bDescription:\s*"([^"]*)"', block)
        return {
            "description": description.group(1) if description else None,
            "sizes": {
                path: int(size)
                for path, size in re.findall(
                    r'VoiceFileInfo\(\s*"([^"]+)",\s*([0-9]+)', block
                )
            },
        }

    if mirror_label == "Rust model_download.rs":
        blocks = _rust_registry_blocks(text, entry.get("repo_id", ""))
        if len(blocks) != 1:
            return f"expected one identity block, found {len(blocks)}"
        block = blocks[0]
        description = re.search(r'\bdescription:\s*"([^"]*)"', block)
        size = re.search(r"\bsize_bytes:\s*Some\(\s*([0-9_]+)\s*\)", block)
        return {
            "description": description.group(1) if description else None,
            "sizes": (
                {entry["onnx_file"]: int(size.group(1).replace("_", ""))}
                if size
                else {}
            ),
        }

    return f"no description / size reader for mirror {mirror_label!r}"


def check_description(
    entry_key: str, entry: dict, mirror_label: str, mirror_path: Path
) -> list[str]:
    """The mirror's description must equal the canonical one exactly."""
    if not mirror_path.exists():
        return [f"  MISSING {mirror_label}: {mirror_path}"]
    text = normalize_mirror_text(mirror_path.read_text(encoding="utf-8"))
    record = mirror_record(entry_key, entry, mirror_label, text)
    if record is None:
        return []
    if isinstance(record, str):
        return [f"  [{mirror_label}] {entry_key}: {record}"]
    expected = entry.get("description")
    if record["description"] != expected:
        return [
            f"  [{mirror_label}] {entry_key}: description {record['description']!r} "
            f"differs from canonical {expected!r}"
        ]
    return []


def _artifact_paths(model: dict) -> dict[str, object]:
    """Repo path -> bytes of a manifest entry's artifacts.

    Same path rule as check_model_sha256_manifest.artifact_paths: a bare
    filename sits next to the `hf_mirror_url` file (zs-v1 lists `base.onnx`
    under `releases/zs-v1/`); a filename with a `/` is the full repo path.
    """
    base_dir = ""
    url, repo, revision = (
        model.get("hf_mirror_url"),
        model.get("hf_mirror_repo"),
        model.get("hf_revision"),
    )
    if all(isinstance(value, str) for value in (url, repo, revision)):
        prefix = f"https://huggingface.co/{repo}/resolve/{revision}/"
        if url.startswith(prefix):
            base_dir = posixpath.dirname(url[len(prefix) :])
    paths: dict[str, object] = {}
    for artifact in model.get("artifacts", []):
        filename = artifact.get("filename")
        if not isinstance(filename, str):
            continue
        path = filename if "/" in filename or not base_dir else f"{base_dir}/{filename}"
        paths[path] = artifact.get("bytes")
    return paths


def load_manifest(path: Path = MANIFEST) -> dict | None:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        print(f"ERROR: failed to read manifest {path}: {exc}", file=sys.stderr)
        return None


def expected_sizes(
    entry_key: str, entry: dict, manifest: dict
) -> tuple[dict[str, int], list[str]]:
    """Canonical size of each catalog file: the published manifest `bytes`."""
    repo = entry.get("repo_id")
    revision = entry.get("revision")
    candidates = [
        model
        for model in manifest.get("models", [])
        if model.get("publish_status") == "published"
        and model.get("hf_mirror_repo") == repo
        and (revision is None or model.get("hf_revision") == revision)
    ]
    sizes: dict[str, int] = {}
    failures: list[str] = []
    for path in (entry.get("onnx_file"), entry.get("config_file")):
        values = {
            artifacts[path]
            for artifacts in map(_artifact_paths, candidates)
            if path in artifacts
        }
        if len(values) != 1 or not all(
            type(value) is int and value > 0 for value in values
        ):
            failures.append(
                f"  [manifest] {entry_key}: {repo}/{path} needs exactly one positive "
                f"published `bytes` (found {sorted(map(repr, values))})"
            )
            continue
        sizes[path] = values.pop()
    return sizes, failures


def check_sizes(
    entry_key: str,
    entry: dict,
    sizes: dict[str, int],
    mirror_label: str,
    mirror_path: Path,
) -> list[str]:
    """Every catalog file size the mirror carries must equal the manifest bytes."""
    if not mirror_path.exists():
        return [f"  MISSING {mirror_label}: {mirror_path}"]
    text = normalize_mirror_text(mirror_path.read_text(encoding="utf-8"))
    record = mirror_record(entry_key, entry, mirror_label, text)
    if record is None:
        return []
    if isinstance(record, str):
        return [f"  [{mirror_label}] {entry_key}: {record}"]
    wanted = (
        [entry["onnx_file"]]
        if mirror_label in ONNX_SIZE_ONLY_MIRRORS
        else [entry["onnx_file"], entry["config_file"]]
    )
    failures: list[str] = []
    for path in wanted:
        if path not in sizes:
            continue  # already reported against the manifest
        actual = record["sizes"].get(path)
        if actual != sizes[path]:
            failures.append(
                f"  [{mirror_label}] {entry_key}: size of {path} is {actual!r}, "
                f"manifest bytes is {sizes[path]}"
            )
    return failures


def _structured_identity_failures(
    entry_key: str, entry: dict, mirror_label: str, text: str
) -> list[str]:
    """Check identity-keyed metadata for mirrors with structured entries."""
    repo = entry.get("repo_id")
    onnx = entry.get("onnx_file")
    config = entry.get("config_file")
    if not all(isinstance(value, str) and value for value in (repo, onnx, config)):
        return [f"  [{mirror_label}] {entry_key}: canonical identity is incomplete"]

    if mirror_label in {"C++ piper_plus_voices.json", "C++ embedded catalog"}:
        catalog = _json_catalog_from_text(
            text,
            "PIPER_PLUS_CATALOG_JSON" if mirror_label == "C++ embedded catalog" else None,
        )
        if catalog is None:
            return [f"  [{mirror_label}] {entry_key}: invalid catalog JSON"]
        mirror_entry = catalog.get(entry_key)
        if not isinstance(mirror_entry, dict):
            return [f"  [{mirror_label}] {entry_key}: identity key is missing"]
        normalized = {
            "key": mirror_entry.get("key"),
            "name": mirror_entry.get("name"),
            "repo_id": mirror_entry.get("repo"),
            "revision": mirror_entry.get("revision"),
            "aliases": mirror_entry.get("aliases", []),
        }
        return _identity_metadata_failures(
            entry_key,
            entry,
            mirror_label,
            normalized,
            files=mirror_entry.get("files"),
        )

    if mirror_label == "Python download.py":
        catalog = _python_voice_catalog(text)
        if catalog is None:
            return [f"  [{mirror_label}] {entry_key}: PIPER_PLUS_VOICES is not a literal catalog"]
        mirror_entry = catalog.get(entry_key)
        if not isinstance(mirror_entry, dict):
            return [f"  [{mirror_label}] {entry_key}: identity key is missing"]
        normalized = {
            "key": mirror_entry.get("key"),
            "name": mirror_entry.get("name"),
            "repo_id": mirror_entry.get("repo"),
            "revision": mirror_entry.get("revision"),
            "aliases": mirror_entry.get("aliases", []),
        }
        return _identity_metadata_failures(
            entry_key,
            entry,
            mirror_label,
            normalized,
            files=mirror_entry.get("files"),
        )

    if mirror_label == "Go voice_catalog.go":
        catalog = _go_voice_catalog(text)
        if catalog is None:
            return [f"  [{mirror_label}] {entry_key}: embeddedCatalog is not parseable"]
        mirror_entry = catalog.get(entry_key)
        if mirror_entry is None:
            return [f"  [{mirror_label}] {entry_key}: identity key is missing"]
        return _identity_metadata_failures(
            entry_key,
            entry,
            mirror_label,
            mirror_entry,
            files=mirror_entry.get("files"),
        )

    if mirror_label == "WASM model-manager.js":
        catalog = _wasm_voice_catalog(text)
        if catalog is None:
            return [f"  [{mirror_label}] {entry_key}: VOICE_CATALOG is not parseable"]
        mirror_entry = catalog.get(entry_key)
        if mirror_entry is None:
            return [f"  [{mirror_label}] {entry_key}: identity key is missing"]
        return _identity_metadata_failures(
            entry_key,
            entry,
            mirror_label,
            mirror_entry,
            files=mirror_entry.get("files"),
            compare_name=False,
        )

    if mirror_label == "C# VoiceCatalog.cs":
        blocks = [
            block
            for block in _source_blocks(text, r"new VoiceInfo\(")
            if f'Key: "{entry_key}"' in block
        ]
        if len(blocks) != 1:
            return [
                f"  [{mirror_label}] {entry_key}: expected one identity block, found {len(blocks)}"
            ]
        block = blocks[0]
        if (
            f'RepoId: "{repo}"' not in block
            or f'VoiceFileInfo("{onnx}"' not in block
            or f'VoiceFileInfo("{config}"' not in block
        ):
            return [f"  [{mirror_label}] {entry_key}: file metadata is not identity-aligned"]
        return []

    blocks = _rust_registry_blocks(text, repo)
    if len(blocks) != 1:
        return [
            f"  [{mirror_label}] {entry_key}: expected one identity block, found {len(blocks)}"
        ]
    block = blocks[0]
    if onnx not in block or config not in block:
        return [f"  [{mirror_label}] {entry_key}: file metadata is not identity-aligned"]
    return []


def check_entry(
    entry_key: str, entry: dict, mirror_label: str, mirror_path: Path
) -> list[str]:
    """Return a list of failure messages for this (entry, full mirror) pair."""
    if not mirror_path.exists():
        return [f"  MISSING {mirror_label}: {mirror_path}"]

    text = normalize_mirror_text(mirror_path.read_text(encoding="utf-8"))
    failures: list[str] = []

    repo = entry.get("repo_id")
    if repo and repo not in text:
        failures.append(f"  [{mirror_label}] {entry_key}: repo_id '{repo}' not found")

    onnx = entry.get("onnx_file")
    if onnx and onnx not in text:
        failures.append(f"  [{mirror_label}] {entry_key}: onnx_file '{onnx}' not found")

    for field in ("config_file", "revision"):
        value = entry.get(field)
        if value and value not in text:
            failures.append(
                f"  [{mirror_label}] {entry_key}: {field} '{value}' not found"
            )

    if mirror_label in STRUCTURED_MIRRORS:
        failures.extend(_structured_identity_failures(entry_key, entry, mirror_label, text))

    # Every name must resolve in every runtime, so every name must be listed.
    failures.extend(_name_failures(entry_key, entry, mirror_label, text))
    failures.extend(_notice_failures(entry_key, entry, mirror_label, text))
    return failures


def check_alias_entry(
    entry_key: str, entry: dict, mirror_label: str, mirror_path: Path
) -> list[str]:
    """Return failures for an alias mirror (names, repo and notice)."""
    if not mirror_path.exists():
        return [f"  MISSING {mirror_label}: {mirror_path}"]

    text = normalize_mirror_text(mirror_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    repo = entry.get("repo_id")
    if repo and repo not in text:
        failures.append(f"  [{mirror_label}] {entry_key}: repo_id '{repo}' not found")
    failures.extend(_name_failures(entry_key, entry, mirror_label, text))
    failures.extend(_notice_failures(entry_key, entry, mirror_label, text))
    return failures


def check_notice_entry(
    entry_key: str, entry: dict, mirror_label: str, mirror_path: Path
) -> list[str]:
    """Return failures for a notice-only mirror (entries with a notice only)."""
    if not entry.get("notice"):
        return []
    if not mirror_path.exists():
        return [f"  MISSING {mirror_label}: {mirror_path}"]

    text = normalize_mirror_text(mirror_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    repo = entry.get("repo_id")
    if repo and repo not in text:
        failures.append(f"  [{mirror_label}] {entry_key}: repo_id '{repo}' not found")
    failures.extend(_notice_failures(entry_key, entry, mirror_label, text))
    return failures


def main(
    argv: list[str] | None = None,
    *,
    canonical_path: Path = CANONICAL,
    mirrors: dict[str, Path] | None = None,
    alias_mirrors: dict[str, Path] | None = None,
    notice_mirrors: dict[str, Path] | None = None,
    manifest_path: Path = MANIFEST,
) -> int:
    mirrors = MIRRORS if mirrors is None else mirrors
    alias_mirrors = ALIAS_MIRRORS if alias_mirrors is None else alias_mirrors
    notice_mirrors = NOTICE_MIRRORS if notice_mirrors is None else notice_mirrors
    canonical = load_canonical(canonical_path)
    print(f"Canonical: {canonical_path}")
    print(f"  {len(canonical)} catalog entries: {', '.join(canonical.keys())}")
    print()

    all_failures: list[str] = []
    manifest = load_manifest(manifest_path)
    if manifest is None:
        all_failures.append(f"  [manifest] cannot read {manifest_path}")
        manifest = {}

    # Every catalog mirror either has its description / sizes compared or
    # carries a written reason for not holding them.
    value_mirrors = {**mirrors, **notice_mirrors}
    for label in value_mirrors:
        for kind, checked, exempt in (
            ("description", DESCRIPTION_MIRRORS, DESCRIPTION_EXEMPT),
            ("size", SIZE_MIRRORS, SIZE_EXEMPT),
        ):
            if label not in checked and label not in exempt:
                all_failures.append(
                    f"  [{label}] no {kind} rule: add it to the {kind} mirrors "
                    "or write the reason in the exemption table"
                )
    for f in all_failures:
        print(f, file=sys.stderr)

    for entry_key, entry in canonical.items():
        print(f"== {entry_key} ==")
        canonical_failures = validate_canonical_notice(entry_key, entry)
        canonical_failures += validate_canonical_description(entry_key, entry)
        sizes, size_failures = expected_sizes(entry_key, entry, manifest)
        canonical_failures += size_failures
        all_failures.extend(canonical_failures)
        for f in canonical_failures:
            print(f, file=sys.stderr)

        checks = [(label, path, check_entry) for label, path in mirrors.items()]
        checks += [
            (label, path, check_alias_entry) for label, path in alias_mirrors.items()
        ]
        checks += [
            (label, path, check_notice_entry) for label, path in notice_mirrors.items()
        ]
        for mirror_label, mirror_path, check in checks:
            if check is check_notice_entry and not entry.get("notice"):
                continue
            entry_failures = check(entry_key, entry, mirror_label, mirror_path)
            if entry_failures:
                all_failures.extend(entry_failures)
                for f in entry_failures:
                    print(f, file=sys.stderr)
            else:
                print(f"  OK   {mirror_label}")
        for mirror_label, mirror_path in value_mirrors.items():
            value_failures: list[str] = []
            if mirror_label in DESCRIPTION_MIRRORS:
                value_failures += check_description(
                    entry_key, entry, mirror_label, mirror_path
                )
            if mirror_label in SIZE_MIRRORS:
                value_failures += check_sizes(
                    entry_key, entry, sizes, mirror_label, mirror_path
                )
            all_failures.extend(value_failures)
            for f in value_failures:
                print(f, file=sys.stderr)
        print()

    if all_failures:
        print(
            f"\n{len(all_failures)} drift(s) detected. "
            f"Reconcile mirrors against {canonical_path}.",
            file=sys.stderr,
        )
        return 1

    print(
        f"OK all {len(canonical)} canonical entries present in all "
        f"{len(mirrors)} runtime mirrors, {len(alias_mirrors)} alias mirror(s) "
        f"and {len(notice_mirrors)} notice mirror(s); descriptions match and "
        f"sizes match {manifest_path.name}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
