"""Tests for scripts/check_config_phoneme_keys.py and the PUA config jobs.

Two jobs in ``pua-consistency.yml`` (now steps of ``sync-gates.yml``) were
meant to catch configs the C++ reader cannot load, and neither did:

* ``config-key-validator`` looked for files named ``config.json`` under
  ``test/``, ``tests/`` or ``fixtures/``. The repository's configs are
  ``*.onnx.json``, so it validated nothing and printed "No test/fixture
  config.json files to validate." on every run.
* ``distributed-config-validator`` rejected every multi-codepoint key, so it
  failed on the public zs-v1 base (raw ``ɔɪ``/``œ̃``/``ɐ̃``, which the C++
  reader accepts), read ``resolve/main`` instead of the pinned revision, and
  turned a fetch failure into a skipped model.

The script now applies the C++ reader's rule: single codepoints and the
three raw aliases from the PUA contract pass, anything else fails.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.error
from pathlib import Path

import pytest
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "check_config_phoneme_keys.py"
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "sync-gates.yml"
PIPER_CPP = REPO_ROOT / "src" / "cpp" / "piper.cpp"


def _load_module():
    spec = importlib.util.spec_from_file_location("check_config_phoneme_keys", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_config_phoneme_keys"] = module
    spec.loader.exec_module(module)
    return module


ck = _load_module()
ALIASES = ck.load_raw_aliases()
OI, OE, AT = "ɔɪ", "œ̃", "ɐ̃"


def test_single_codepoint_keys_pass():
    assert ck.check_phoneme_id_map({"a": [1], "": [2], "^": [3]}, ALIASES) == []


def test_the_three_raw_aliases_pass():
    assert ck.check_phoneme_id_map({OI: [5], OE: [6], AT: [7], "a": [1]}, ALIASES) == []


@pytest.mark.parametrize("key", ["a:", "N_m", "ab", "ɔ̃"])
def test_an_unknown_multi_codepoint_key_fails(key):
    problems = ck.check_phoneme_id_map({key: [1]}, ALIASES)
    assert len(problems) == 1 and "U+" in problems[0]


def test_a_raw_alias_that_disagrees_with_its_pua_key_fails():
    assert ck.check_phoneme_id_map({OI: [5], "": [9]}, ALIASES)
    assert ck.check_phoneme_id_map({OI: [5], "": [5]}, ALIASES) == []


def test_aliases_are_the_ones_the_cpp_reader_accepts():
    assert ck.cpp_known_tokens(PIPER_CPP.read_text(encoding="utf-8")) == ALIASES
    assert ck.check_cpp_aliases(PIPER_CPP, ALIASES) == []
    assert ck.main(["--cpp-aliases"]) == 0


def _cpp_copy(tmp_path, old: str, new: str) -> Path:
    source = PIPER_CPP.read_text(encoding="utf-8")
    assert old in source
    copy = tmp_path / "piper.cpp"
    copy.write_text(source.replace(old, new, 1), encoding="utf-8")
    return copy


def test_a_cpp_alias_with_another_codepoint_fails(tmp_path):
    copy = _cpp_copy(
        tmp_path, '{"\\u0254\\u026A", 0xE062}', '{"\\u0254\\u026A", 0xE065}'
    )
    problems = ck.check_cpp_aliases(copy, ALIASES)
    assert len(problems) == 1 and "U+E065" in problems[0] and "U+E062" in problems[0]
    assert ck.main([f"--cpp-aliases={copy}"]) == 1
    # The hook runs it together with --repo; the configs passing must not hide it.
    assert ck.main(["--repo", f"--cpp-aliases={copy}"]) == 1


def test_a_cpp_alias_missing_from_the_contract_fails(tmp_path):
    copy = _cpp_copy(
        tmp_path,
        '{"\\u0250\\u0303", 0xE064},',
        '{"\\u0250\\u0303", 0xE064},\n      {"\\u0254\\u0303", 0xE065},',
    )
    problems = ck.check_cpp_aliases(copy, ALIASES)
    assert len(problems) == 1 and "U+0254+U+0303" in problems[0]
    assert ck.main([f"--cpp-aliases={copy}"]) == 1


def test_a_contract_alias_missing_from_cpp_fails(tmp_path):
    copy = _cpp_copy(
        tmp_path, '{"\\u0153\\u0303", 0xE063}, // French nasal vowel\n', ""
    )
    problems = ck.check_cpp_aliases(copy, ALIASES)
    assert len(problems) == 1 and "U+0153+U+0303" in problems[0]


def test_a_cpp_source_without_the_table_fails(tmp_path):
    copy = tmp_path / "piper.cpp"
    copy.write_text("int main() { return 0; }\n", encoding="utf-8")
    assert ck.check_cpp_aliases(copy, ALIASES)
    assert ck.main([f"--cpp-aliases={copy}"]) == 1


def test_alias_codepoints_come_from_pua_json():
    assert ALIASES == {OI: 0xE062, OE: 0xE063, AT: 0xE064}


def test_repo_mode_validates_the_shipped_configs():
    """The old job matched no file at all; the repo set must be non-empty and
    include the configs that ship next to models."""
    paths = {p.relative_to(REPO_ROOT).as_posix() for p in ck.repo_configs(REPO_ROOT)}
    assert "test/models/multilingual-test-medium.onnx.json" in paths
    assert "huggingface-space/zs-v1/base.onnx.json" in paths
    assert ck.main(["--repo"]) == 0


def test_a_bad_local_config_fails(tmp_path):
    cfg = tmp_path / "m.onnx.json"
    cfg.write_text('{"phoneme_id_map": {"a:": [1]}}', encoding="utf-8")
    assert ck.main([str(cfg)]) == 1


def test_distributed_urls_use_the_pinned_revision():
    urls = ck.distributed_urls()
    base = [u for u in urls if "piper-plus-base" in u]
    assert base == [
        "https://huggingface.co/ayousanz/piper-plus-base/resolve/"
        "3620ed788667cb76f08bd6cf2db8152c1f4c8bd1/releases/zs-v1/base.onnx.json"
    ]
    assert len(urls) == len(set(urls))


def test_distributed_urls_cover_every_catalog_model():
    catalog = json.loads(ck.CATALOG.read_text(encoding="utf-8"))["voice_catalog"]
    repos = {e["repo_id"] for k, e in catalog.items() if not k.startswith("_")}
    urls = ck.distributed_urls()
    assert {
        u.split("/resolve/")[0].removeprefix("https://huggingface.co/") for u in urls
    } == repos


def test_a_fetch_failure_fails_instead_of_skipping(monkeypatch):
    def boom(*_a, **_k):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(ck.urllib.request, "urlopen", boom)
    monkeypatch.setattr(ck.time, "sleep", lambda _s: None)
    assert ck.main(["--distributed"]) == 1


def test_an_empty_distributed_map_fails(monkeypatch):
    monkeypatch.setattr(ck, "_fetch", lambda _url: {"phoneme_id_map": {}})
    assert ck.main(["--distributed"]) == 1


def test_an_empty_catalog_fails(monkeypatch):
    """With no catalog model the job checked nothing and printed "All 0 OK" (#1060)."""
    monkeypatch.setattr(ck, "distributed_urls", lambda: [])
    assert ck.main(["--distributed"]) == 1


def _git_repo(root: Path, files: dict[str, str]) -> None:
    import subprocess

    subprocess.run(["git", "init", "-q", str(root)], check=True)
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)


GOOD = '{"phoneme_id_map": {"a": [1]}}'


def test_an_unreadable_tracked_json_fails_repo_mode(monkeypatch, tmp_path):
    """--repo used to skip a JSON it could not parse, so a broken config was
    never checked (#1060)."""
    _git_repo(
        tmp_path, {"m.onnx.json": GOOD, "broken.onnx.json": '{"phoneme_id_map": {'}
    )
    monkeypatch.setattr(ck, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(ck, "INTENTIONALLY_UNREADABLE", frozenset())
    assert ck.main(["--repo"]) == 1


def test_a_listed_malformed_fixture_passes_repo_mode(monkeypatch, tmp_path):
    _git_repo(tmp_path, {"m.onnx.json": GOOD, "testdata/invalid.json": "{bad"})
    monkeypatch.setattr(ck, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        ck, "INTENTIONALLY_UNREADABLE", frozenset({"testdata/invalid.json"})
    )
    assert ck.main(["--repo"]) == 0


def test_a_stale_malformed_fixture_entry_fails_repo_mode(monkeypatch, tmp_path):
    _git_repo(tmp_path, {"m.onnx.json": GOOD})
    monkeypatch.setattr(ck, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        ck, "INTENTIONALLY_UNREADABLE", frozenset({"testdata/invalid.json"})
    )
    assert ck.main(["--repo"]) == 1


def test_the_listed_malformed_fixtures_are_unreadable():
    _, unreadable = ck.scan_repo_json(REPO_ROOT)
    assert set(unreadable) == set(ck.INTENTIONALLY_UNREADABLE)


# ---------------------------------------------------------------------------
# Workflow contract
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def steps() -> list[dict]:
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))["jobs"]["gates"][
        "steps"
    ]


def _step(steps: list[dict], command: str) -> dict:
    matches = [s for s in steps if command in s.get("run", "")]
    assert len(matches) == 1, command
    return matches[0]


# On a pull request the step runs when a PUA path changed; on every other
# event (push, the weekly schedule, dispatch) it runs unconditionally.
PUA_CONDITION = (
    "${{ !cancelled() && runner.os == 'Linux' && (github.event_name != "
    "'pull_request' || steps.filter.outputs.pua == 'true') }}"
)


def test_in_repo_job_runs_the_script_over_the_repo(steps):
    step = _step(steps, "scripts/check_config_phoneme_keys.py --repo")
    assert step["if"] == PUA_CONDITION


def test_in_repo_job_also_checks_the_cpp_alias_table(steps):
    step = _step(steps, "scripts/check_config_phoneme_keys.py --repo")
    assert "--cpp-aliases" in step["run"].split()


def test_distributed_job_runs_the_script_on_every_event(steps):
    step = _step(steps, "scripts/check_config_phoneme_keys.py --distributed")
    assert step["if"] == PUA_CONDITION
