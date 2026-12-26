"""tests/scripts reads YAML through libyaml (tests/scripts/conftest.py).

The pure-Python SafeLoader took about 0.4 s to read the workflows once, and
many tests read them per case: on CircleCI's 2 vCPU job the suite took about
18 minutes, most of it in YAML parsing. CSafeLoader keeps SafeLoader's
constructor and resolver and swaps only the parser.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]

needs_libyaml = pytest.mark.skipif(
    not hasattr(yaml, "CSafeLoader"), reason="PyYAML was built without libyaml"
)


def _tracked_yaml() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "*.yml", "*.yaml"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    return [ROOT / p for p in out.split("\0") if p and (ROOT / p).is_file()]


@needs_libyaml
def test_safe_load_uses_libyaml_in_these_tests():
    assert yaml.safe_load("a: [1, on, 2026-12-26]") == {
        "a": [1, True, yaml.safe_load("2026-12-26")]
    }
    assert yaml.safe_load.__name__ == "_safe_load"


@needs_libyaml
def test_libyaml_reads_every_tracked_yaml_file_as_safeloader_does():
    """Same documents on this repository's YAML, so a test reading through the
    fast loader sees what the scripts (pure-Python SafeLoader) see."""
    files = _tracked_yaml()
    assert files
    for path in files:
        text = path.read_text(encoding="utf-8")
        try:
            slow = list(yaml.load_all(text, Loader=yaml.SafeLoader))
        except yaml.YAMLError:
            with pytest.raises(yaml.YAMLError):
                list(yaml.load_all(text, Loader=yaml.CSafeLoader))
            continue
        assert list(yaml.load_all(text, Loader=yaml.CSafeLoader)) == slow, path
