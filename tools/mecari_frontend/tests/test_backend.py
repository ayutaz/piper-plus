"""MecariWasmBackend: a persistent Node process running the Mecari WASM build."""

import shutil
import time

import pytest

from mecari_frontend.backend import (
    MecariWasmBackend,
    default_models_dir,
    default_wasm_dir,
)


pytestmark = pytest.mark.integration


def _require_runtime():
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    wasm = default_wasm_dir()
    models = default_models_dir()
    if not (wasm / "mecari_wasm_wrapper.js").exists():
        pytest.skip(f"Mecari WASM assets not found in {wasm}")
    if not (models / "mecari_prons_pitch.bin.xz").exists():
        pytest.skip(f"Mecari model not found in {models}")


def _pron(record: dict) -> str:
    return "".join(
        part["pron"]
        for tok in record["tokens"]
        for part in tok["parts"]
        if not part["pron"].startswith("sil")
    )


def test_analyze_roundtrip():
    _require_runtime()
    with MecariWasmBackend() as backend:
        record = backend.analyze("水をマレーシアから買わなくてはならないのです。")
    assert record["ok"] is True
    assert _pron(record) == "みずおまれーしあからかわなくてわならないのです"
    part = record["tokens"][0]["parts"][0]
    assert set(part) == {"pron", "has_accent", "phrase_start", "accent_type"}


def test_two_calls_same_process():
    _require_runtime()
    with MecariWasmBackend() as backend:
        first = backend.analyze("今日は晴れです。")
        pid = backend.pid
        second = backend.analyze("明日は雨でしょう。")
        assert backend.pid == pid
    assert _pron(first) and _pron(second)


def test_close_terminates_process():
    _require_runtime()
    backend = MecariWasmBackend()
    backend.analyze("テスト")
    backend.close()
    assert backend.closed
    with pytest.raises(RuntimeError):
        backend.analyze("テスト")


def test_bad_wasm_dir_raises(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    start = time.monotonic()
    with pytest.raises(RuntimeError) as excinfo:
        MecariWasmBackend(wasm_dir=tmp_path / "missing", timeout_s=5.0)
    assert time.monotonic() - start < 5.0
    assert "mecari" in str(excinfo.value).lower()
