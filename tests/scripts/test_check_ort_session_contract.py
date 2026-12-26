"""Tests for scripts/check_ort_session_contract.py (Issues #1055, #1081).

The gate must look at code, not prose: an env var named only in a docstring or
a log message, or a constant written only in a docstring, must not satisfy it.
Each mutation below is applied to a copy of ``ort_utils.py`` and must fail.

Issue #1081: ``[implementation_status]`` of the toml says which runtime
implements which item, and the gate compares it with each runtime's code in
both directions. The table that was in the toml before #1081 is kept below as
``DEV_TABLE_ROWS`` and must be rejected with the errors it really had.
"""

from __future__ import annotations

import copy
import re
import sys
import tomllib
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import check_ort_session_contract as gate  # noqa: E402


ORT_UTILS_REL = Path("src/python/piper_train/ort_utils.py")
CONTRACT_REL = Path("docs/spec/ort-session-contract.toml")


def _contract() -> dict:
    return tomllib.loads((REPO_ROOT / CONTRACT_REL).read_text(encoding="utf-8"))


def _runtime_files() -> list[Path]:
    rows = _contract()["implementation_status"]
    return sorted(
        {
            Path(f)
            for row in rows.values()
            if isinstance(row, dict)
            for f in row["files"]
        }
    )


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    ort_utils: str | None = None,
    *,
    overrides: dict[Path, str] | None = None,
    contract: str | None = None,
) -> int:
    """Run the gate against a copy of the tree.

    ``ort_utils`` replaces ort_utils.py, ``overrides`` replaces other runtime
    files and ``contract`` replaces the toml.
    """
    files = {
        rel: (REPO_ROOT / rel).read_text(encoding="utf-8") for rel in _runtime_files()
    }
    files[ORT_UTILS_REL] = ort_utils if ort_utils is not None else _source()
    files.update(overrides or {})
    files[CONTRACT_REL] = (
        contract
        if contract is not None
        else (REPO_ROOT / CONTRACT_REL).read_text(encoding="utf-8")
    )
    for rel, text in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text, encoding="utf-8")
    monkeypatch.setattr(gate, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(gate, "ORT_UTILS_PATH", tmp_path / ORT_UTILS_REL)
    monkeypatch.setattr(gate, "CONTRACT_PATH", tmp_path / CONTRACT_REL)
    monkeypatch.setattr(sys, "argv", ["check_ort_session_contract.py"])
    return gate.main()


def _source() -> str:
    return (REPO_ROOT / ORT_UTILS_REL).read_text(encoding="utf-8")


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, (
        f"fixture drifted: {old!r} occurs {text.count(old)} times"
    )
    return text.replace(old, new)


def test_repository_passes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert _run(monkeypatch, tmp_path, _source()) == 0


def test_disable_warmup_read_replaced_by_if_false_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The Issue #1055 reproduction: the docstring still says
    # ``PIPER_PLUS_DISABLE_WARMUP=1``, but nothing reads the variable.
    src = _replace_once(
        _source(),
        'if os.environ.get("PIPER_PLUS_DISABLE_WARMUP", "").lower() in ("1", "true", "yes"):',
        "if False:",
    )
    assert _run(monkeypatch, tmp_path, src) == 1


def test_disable_cache_read_under_another_name_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The log message still names PIPER_PLUS_DISABLE_CACHE.
    src = _replace_once(
        _source(),
        'os.environ.get("PIPER_PLUS_DISABLE_CACHE", "")',
        'os.environ.get("PIPER_PLUS_NO_CACHE", "")',
    )
    assert _run(monkeypatch, tmp_path, src) == 1


def test_intra_threads_named_only_in_comment_and_log_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _replace_once(
        _source(),
        'env_threads = os.environ.get("PIPER_PLUS_INTRA_THREADS")',
        "env_threads = None",
    )
    assert _run(monkeypatch, tmp_path, src) == 1


def test_dynamic_block_base_only_in_comment_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _replace_once(
        _source(),
        'opts.add_session_config_entry("session.dynamic_block_base", "4")',
        '# opts.add_session_config_entry("session.dynamic_block_base", "4")',
    )
    assert _run(monkeypatch, tmp_path, src) == 1


def test_dynamic_block_base_value_must_be_the_config_argument(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # "4" elsewhere in the file must not stand in for the config value.
    src = _replace_once(
        _source(),
        'opts.add_session_config_entry("session.dynamic_block_base", "4")',
        'opts.add_session_config_entry("session.dynamic_block_base", "8")\n'
        '    _unused = "4"',
    )
    assert _run(monkeypatch, tmp_path, src) == 1


def test_constant_only_in_docstring_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _replace_once(
        _source(), "\nMAX_INTRA_THREADS = 4\n", "\nMAX_INTRA_THREADS_RENAMED = 4\n"
    )
    src = src.replace('"""', '"""\nMAX_INTRA_THREADS = 4\n', 1)
    assert _run(monkeypatch, tmp_path, src) == 1


@pytest.mark.parametrize(
    "call",
    [
        'os.environ.get("PIPER_PLUS_DISABLE_WARMUP", "")',
        'os.getenv("PIPER_PLUS_DISABLE_WARMUP", "")',
        'os.environ.get(\n        "PIPER_PLUS_DISABLE_WARMUP", ""\n    )',
        'environ["PIPER_PLUS_DISABLE_WARMUP"]',
    ],
)
def test_env_read_call_shapes_are_accepted(call: str) -> None:
    code = f"def f():\n    if {call}.lower():\n        return\n"
    assert gate.reads_env_var(code, "PIPER_PLUS_DISABLE_WARMUP")


@pytest.mark.parametrize(
    "code",
    [
        '"""Set ``PIPER_PLUS_DISABLE_WARMUP=1`` to skip."""\n',
        '# os.environ.get("PIPER_PLUS_DISABLE_WARMUP")\n',
        'log.info("disabled via PIPER_PLUS_DISABLE_WARMUP")\n',
        'os.environ.get("PIPER_PLUS_DISABLE_WARMUP_X")\n',
    ],
)
def test_prose_is_not_an_env_read(code: str) -> None:
    assert not gate.reads_env_var(code, "PIPER_PLUS_DISABLE_WARMUP")


# ---------------------------------------------------------------------------
# [implementation_status] (Issue #1081)
# ---------------------------------------------------------------------------


def _status_errors(contract: dict) -> list[str]:
    return gate.check_implementation_status(contract, REPO_ROOT)


def _errors_with(**rows: dict) -> list[str]:
    """Errors for the repository contract with some rows changed."""
    contract = copy.deepcopy(_contract())
    for runtime, changes in rows.items():
        contract["implementation_status"][runtime].update(changes)
    return _status_errors(contract)


def test_repository_status_matches_code() -> None:
    assert _status_errors(_contract()) == []


def test_every_runtime_has_a_row_with_every_item() -> None:
    rows = _contract()["implementation_status"]
    assert set(gate.REQUIRED_RUNTIMES) <= set(rows)
    for runtime in gate.REQUIRED_RUNTIMES:
        assert set(gate.STATUS_ITEMS) <= set(rows[runtime]), runtime


# The comment table that was [env_vars.implementation_status] on dev before
# #1081, in the new schema. Its columns were Rust, C#, C++ and Python; it had
# no Go or WASM column, no reasons, and the header said every implementation
# writes the cache. Python is the runtime package (its CLI has --no-warmup).
_DEV_ITEMS_YES = dict.fromkeys(
    (
        "intra_threads",
        "inter_op_threads",
        "graph_optimization_level",
        "execution_mode",
        "dynamic_block_base",
        "warmup",
        "cache",
    ),
    "yes",
)
DEV_TABLE_ROWS = {
    "rust": {
        **_DEV_ITEMS_YES,
        "env_disable_warmup": "no",
        "env_disable_cache": "no",
        "env_intra_threads": "no",
        "cli_no_warmup": "yes",
        "cli_intra_threads": "no",
    },
    "csharp": {
        **_DEV_ITEMS_YES,
        "env_disable_warmup": "no",
        "env_disable_cache": "no",
        "env_intra_threads": "no",
        "cli_no_warmup": "yes",
        "cli_intra_threads": "no",
    },
    "cpp": {
        **_DEV_ITEMS_YES,
        "env_disable_warmup": "yes",
        "env_disable_cache": "no",
        "env_intra_threads": "no",
        "cli_no_warmup": "yes",
        "cli_intra_threads": "yes",
    },
    "python_runtime": {
        **_DEV_ITEMS_YES,
        "env_disable_warmup": "yes",
        "env_disable_cache": "yes",
        "env_intra_threads": "yes",
        "cli_no_warmup": "yes",
        "cli_intra_threads": "no",
    },
}


def test_dev_table_is_rejected_with_its_real_errors() -> None:
    """RED of #1081: the pre-#1081 table, checked against today's code.

    The code-side errors depend on the runtimes: when one of them gains an
    item listed here (a C++ cache, a C++ thread flag, Rust setting ALL
    explicitly, C# dropping an env var), update the expected list.
    """
    contract = copy.deepcopy(_contract())
    current = contract["implementation_status"]
    rows: dict = {}
    for runtime, statuses in DEV_TABLE_ROWS.items():
        reasons = {k: "dev table: -" for k, v in statuses.items() if v != "yes"}
        rows[runtime] = {
            "files": current[runtime]["files"],
            **statuses,
            "reasons": reasons,
        }
    contract["implementation_status"] = rows
    contract["cache"]["exceptions"] = {"go": "deferred"}

    errors = [e.strip() for e in _status_errors(contract)]
    assert errors == [
        "implementation_status.python_train: no row for this runtime",
        "implementation_status.python_api: no row for this runtime",
        "implementation_status.go: no row for this runtime",
        "implementation_status.wasm: no row for this runtime",
        "implementation_status.npm_cli: no row for this runtime",
        'implementation_status.rust.graph_optimization_level: toml says "yes" but rust\'s code does not implement it',
        "implementation_status.csharp.env_disable_warmup: toml says 'no' but csharp's code implements it; mark it \"yes\"",
        "implementation_status.csharp.env_disable_cache: toml says 'no' but csharp's code implements it; mark it \"yes\"",
        "implementation_status.csharp.env_intra_threads: toml says 'no' but csharp's code implements it; mark it \"yes\"",
        'implementation_status.cpp.cache: toml says "yes" but cpp\'s code does not implement it',
        'implementation_status.cpp.cli_intra_threads: toml says "yes" but cpp\'s code does not implement it',
        'cache.exceptions.go: listed, but implementation_status.go.cache is not "no"',
    ]


def test_missing_status_table_fails() -> None:
    contract = copy.deepcopy(_contract())
    del contract["implementation_status"]
    assert _status_errors(contract)


@pytest.mark.parametrize(
    ("runtime", "item", "status", "expected"),
    [
        ("go", "warmup", "no", "code implements it"),
        ("csharp", "env_disable_cache", "no", "code implements it"),
        ("cpp", "env_intra_threads", "yes", "does not implement it"),
        ("wasm", "warmup", "no", "code implements it"),
        ("wasm", "env_disable_warmup", "no", "code implements it"),
        ("wasm", "graph_optimization_level", "yes", "does not implement it"),
        ("rust", "env_disable_warmup", "yes", "does not implement it"),
        ("npm_cli", "intra_threads", "yes", "does not implement it"),
    ],
)
def test_status_that_disagrees_with_code_fails(
    runtime: str, item: str, status: str, expected: str
) -> None:
    changes = {item: status}
    reasons = dict(_contract()["implementation_status"][runtime].get("reasons", {}))
    if status == "yes":
        reasons.pop(item, None)
    else:
        reasons[item] = "test"
    changes["reasons"] = reasons
    errors = _errors_with(**{runtime: changes})
    assert any(f"{runtime}.{item}" in e and expected in e for e in errors), errors


def test_non_yes_status_needs_a_reason() -> None:
    reasons = dict(_contract()["implementation_status"]["wasm"]["reasons"])
    del reasons["graph_optimization_level"]
    errors = _errors_with(wasm={"reasons": reasons})
    assert any(
        "wasm.graph_optimization_level" in e and "needs a reason" in e for e in errors
    ), errors


def test_yes_status_with_a_reason_fails() -> None:
    reasons = {
        **_contract()["implementation_status"]["go"]["reasons"],
        "warmup": "stale",
    }
    errors = _errors_with(go={"reasons": reasons})
    assert any("go.warmup" in e and "stale reason" in e for e in errors), errors


def test_unknown_status_fails() -> None:
    errors = _errors_with(go={"warmup": "partial"})
    assert any("go.warmup" in e and "unknown status" in e for e in errors), errors


def test_via_needs_the_target_to_implement_the_item() -> None:
    errors = _errors_with(python_api={"env_disable_cache": "via:rust"})
    assert any("python_api.env_disable_cache" in e and "rust" in e for e in errors), (
        errors
    )


def test_missing_item_fails() -> None:
    contract = copy.deepcopy(_contract())
    del contract["implementation_status"]["go"]["cli_no_warmup"]
    errors = _status_errors(contract)
    assert any("go.cli_no_warmup: missing" in e for e in errors), errors


def test_missing_file_fails() -> None:
    errors = _errors_with(go={"files": ["src/go/piperplus/no_such_file.go"]})
    assert any("no_such_file.go does not exist" in e for e in errors), errors


def test_cache_exceptions_must_match_rows() -> None:
    contract = copy.deepcopy(_contract())
    del contract["cache"]["exceptions"]["cpp"]
    errors = _status_errors(contract)
    assert any("cache.exceptions: cpp" in e for e in errors), errors

    contract = copy.deepcopy(_contract())
    contract["cache"]["exceptions"]["rust"] = "deferred"
    errors = _status_errors(contract)
    assert any("cache.exceptions.rust" in e for e in errors), errors


def test_cache_exceptions_reasons_key_is_not_a_runtime() -> None:
    """The reasons table the contract-consumers gate asks for is not a runtime."""
    contract = copy.deepcopy(_contract())
    contract["cache"]["exceptions"]["reasons"] = {"go": "not ported"}
    assert not any("cache.exceptions.reasons" in e for e in _status_errors(contract))


# Code mutations: the runtime's files change, the toml does not.

_WASM_INDEX = Path("src/wasm/openjtalk-web/src/index.js")
_CPP_MAIN = Path("src/cpp/main.cpp")
_CPP_CAPI = Path("src/cpp/piper_plus_c_api.cpp")
_RUST_ENGINE = Path("src/rust/piper-core/src/engine.rs")
_GO_ORT = Path("src/go/piperplus/ort_session.go")
_CS_FACTORY = Path("src/csharp/PiperPlus.Core/Inference/SessionFactory.cs")


def _text(rel: Path) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


_WASM_WARMUP_CALL = "this._warmupPromise = this._runWarmup();"


def test_wasm_warmup_call_removed_fails_while_toml_says_yes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # #301 removed this call from initialize() and the contract still said
    # the warmup ran; #1412 restored it.
    src = _replace_once(_text(_WASM_INDEX), _WASM_WARMUP_CALL, "void 0;")
    assert _run(monkeypatch, tmp_path, overrides={_WASM_INDEX: src}) == 1


def test_wasm_warmup_call_in_a_comment_is_not_a_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _replace_once(
        _text(_WASM_INDEX), _WASM_WARMUP_CALL, f"void 0; // {_WASM_WARMUP_CALL}"
    )
    assert _run(monkeypatch, tmp_path, overrides={_WASM_INDEX: src}) == 1


def test_wasm_env_read_removed_fails_while_toml_says_yes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _replace_once(
        _text(_WASM_INDEX), "env?.[DISABLE_WARMUP_ENV]", "env?.unrelated"
    )
    assert _run(monkeypatch, tmp_path, overrides={_WASM_INDEX: src}) == 1


def test_cpp_warmup_definition_without_a_call_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Issue #1073: warmupModel() stayed defined after its call was deleted.
    main = _replace_once(_text(_CPP_MAIN), "piper::warmupModel(voice.session);", ";")
    capi = _replace_once(
        _text(_CPP_CAPI), "piper::warmupModel(engine->voice.session);", ";"
    )
    assert (
        _run(monkeypatch, tmp_path, overrides={_CPP_MAIN: main, _CPP_CAPI: capi}) == 1
    )


def test_rust_setting_all_explicitly_fails_until_toml_says_yes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _text(_RUST_ENGINE) + (
        "\nfn _all(b: SessionBuilder) -> SessionBuilder {\n"
        "    b.with_optimization_level(GraphOptimizationLevel::All).unwrap()\n}\n"
    )
    assert _run(monkeypatch, tmp_path, overrides={_RUST_ENGINE: src}) == 1


def test_rust_test_module_does_not_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _text(_RUST_ENGINE)
    src = _replace_once(
        src,
        "#[cfg(test)]\nmod tests {\n",
        "#[cfg(test)]\nmod tests {\n"
        "    fn _all(b: SessionBuilder) -> SessionBuilder {\n"
        "        b.with_optimization_level(GraphOptimizationLevel::All).unwrap()\n    }\n",
    )
    assert _run(monkeypatch, tmp_path, overrides={_RUST_ENGINE: src}) == 0


def test_go_env_read_removed_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = _replace_once(
        _text(_GO_ORT),
        "os.LookupEnv(envIntraThreads)",
        'os.LookupEnv("PIPER_PLUS_OTHER")',
    )
    assert _run(monkeypatch, tmp_path, overrides={_GO_ORT: src}) == 1


def test_csharp_env_constant_without_a_read_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The constant stays; only the read goes.
    src = _replace_once(
        _text(_CS_FACTORY),
        "bool cacheDisabled = IsTruthyEnv(DisableCacheEnvVar);",
        "bool cacheDisabled = false;",
    )
    assert _run(monkeypatch, tmp_path, overrides={_CS_FACTORY: src}) == 1


def test_pre_commit_hook_runs_when_a_listed_file_changes() -> None:
    """The hook's ``files:`` must cover every file the gate reads."""
    config = yaml.safe_load(
        (REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    )
    hooks = [
        h
        for repo in config["repos"]
        for h in repo["hooks"]
        if h["id"] == "ort-session-contract"
    ]
    assert len(hooks) == 1
    pattern = hooks[0]["files"]
    listed = [*map(str, _runtime_files()), str(CONTRACT_REL), "scripts/gate_source.py"]
    missing = [p for p in listed if not re.search(pattern, Path(p).as_posix())]
    assert missing == [], f"add to the ort-session-contract hook's files: {missing}"


@pytest.mark.parametrize(
    "code",
    [
        'const X = "PIPER_PLUS_DISABLE_WARMUP";\nconst v = process.env[X];\n',
        'const X = "PIPER_PLUS_DISABLE_WARMUP";\n'
        "function f(env = globalThis.process?.env) { return env?.[X]; }\n",
        'function f(env) { return env["PIPER_PLUS_DISABLE_WARMUP"]; }\n',
    ],
)
def test_js_env_read_shapes_are_accepted(code: str) -> None:
    assert gate.reads_env_var_in("js", code, "PIPER_PLUS_DISABLE_WARMUP")


def test_js_env_name_without_a_read_is_not_an_env_read() -> None:
    code = 'const X = "PIPER_PLUS_DISABLE_WARMUP";\nconsole.log(X);\n'
    assert not gate.reads_env_var_in("js", code, "PIPER_PLUS_DISABLE_WARMUP")
