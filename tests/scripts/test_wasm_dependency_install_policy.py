"""Contract checks for the scoped npm retry/lock-cache policy."""

from pathlib import Path


WORKFLOW = Path(__file__).parents[2] / ".github" / "workflows" / "test-webassembly.yml"


def test_native_openjtalk_install_retries_and_fails_closed():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert 'npm install "@piper-plus/g2p@file:../g2p"' in text
    assert "for attempt in 1 2 3" in text
    assert "sleep 15" in text
    assert "npm install failed after 3 attempts" in text


def test_native_free_g2p_install_ignores_scripts_and_openjtalk_has_lock_cache():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "npm install --ignore-scripts" in text
    assert "cache: npm" in text
    assert "src/wasm/openjtalk-web/package-lock.json" in text
