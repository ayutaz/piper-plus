"""Focused tests for README code-example provenance handling."""

import importlib.util
import sys
from pathlib import Path


SCRIPT = Path(__file__).parents[2] / "scripts" / "check_readme_code_examples.py"


def _module():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("check_readme_code_examples", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_external_bundler_symbols_have_same_block_provenance():
    mod = _module()
    calls = mod.extract_calls(
        """```js
import { defineConfig } from "vite";
const CopyPlugin = require("copy-webpack-plugin");
export default defineConfig({ plugins: [new CopyPlugin()] });
```"""
    )
    assert "defineConfig" not in calls.get("js", set())
    assert "CopyPlugin" not in calls.get("js", set())


def test_repo_owned_api_typo_is_not_hidden_by_local_provenance():
    mod = _module()
    calls = mod.extract_calls(
        """```python
from piper_plus import PiperVoice
voice = PiperVoice.load("model.onnx")
voice.synthesiz_typo("hello")
```"""
    )
    assert "synthesiz_typo" in calls["python"]


def test_repo_owned_receiver_without_same_block_import_stays_visible():
    mod = _module()
    fence = chr(96) * 3
    calls = mod.extract_calls(
        f"{fence}python\n"
        'voice = PiperVoice.load("model.onnx")\n'
        'voice.synthesiz_typo("hello")\n'
        f"{fence}"
    )
    assert "synthesiz_typo" in calls["python"]
