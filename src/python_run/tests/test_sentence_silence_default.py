"""The Python sentence_silence default matches the cross-runtime contract.

Issue #1074: the Python CLI, HTTP server, InferenceConfig and PiperVoice
methods defaulted to 0.0 s while every other runtime and the CLI docs used
0.2 s, so multi-sentence Python output was 0.2 s shorter per sentence. The
value lives in docs/spec/cli-flag-contract.toml (``default`` on the
``sentence-silence`` flag); scripts/check_cli_flag_parity.py pins the other
runtimes' sources to it, and this file checks every Python site.
"""

from __future__ import annotations

import argparse
import inspect
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest

from piper_plus import PiperVoice
from piper_plus.inference_config import InferenceConfig


REPO_ROOT = Path(__file__).resolve().parents[3]
CONTRACT = REPO_ROOT / "docs" / "spec" / "cli-flag-contract.toml"


def _contract_default() -> float:
    with CONTRACT.open("rb") as f:
        data = tomllib.load(f)
    entry = next(flag for flag in data["flags"] if flag["flag"] == "sentence-silence")
    return float(entry["default"])


class _Parsed(Exception):
    def __init__(self, namespace: argparse.Namespace) -> None:
        super().__init__("parsed")
        self.namespace = namespace


def _parsed_args(
    monkeypatch: pytest.MonkeyPatch, main: Callable[[], None]
) -> argparse.Namespace:
    """Run ``main`` only up to argument parsing and return the namespace."""
    original = argparse.ArgumentParser.parse_args

    def capture(self, args=None, namespace=None):
        raise _Parsed(original(self, args, namespace))

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", capture)
    monkeypatch.setattr(sys, "argv", ["piper-plus", "--model", "voice.onnx"])
    with pytest.raises(_Parsed) as exc_info:
        main()
    return exc_info.value.namespace


def test_contract_declares_default():
    assert _contract_default() == pytest.approx(0.2)


def test_cli_default_matches_contract(monkeypatch):
    from piper_plus.__main__ import main

    args = _parsed_args(monkeypatch, main)
    assert args.sentence_silence == pytest.approx(_contract_default())


def test_http_server_default_matches_contract(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    from piper_plus.http_server import main

    args = _parsed_args(monkeypatch, main)
    assert args.sentence_silence == pytest.approx(_contract_default())


def test_inference_config_default_matches_contract():
    config = InferenceConfig(model_path="voice.onnx")
    assert config.sentence_silence == pytest.approx(_contract_default())


@pytest.mark.parametrize(
    "method", ["synthesize", "synthesize_stream_raw", "synthesize_with_timing"]
)
def test_voice_method_default_matches_contract(method):
    parameter = inspect.signature(getattr(PiperVoice, method)).parameters[
        "sentence_silence"
    ]
    assert parameter.default == pytest.approx(_contract_default())
