#!/usr/bin/env python3
"""The one list of runtimes that the contract gates iterate over.

Before this file, 13 gates each wrote their own list of runtimes
(``EXPECTED_PARITY_TEST_KEYS``, ``RUNTIME_PREFIXES``, ``RUNTIMES`` ...), and
a runtime missing from one of them was never checked by that gate. A gate now
takes its runtimes from here (``scripts/contract_consumers.py``), so a runtime
added here is checked by every contract that has ``[[consumers]]`` rows: the
contract fails until it has a row for it (``covered``, ``n/a`` with a reason,
or ``gap`` with a reason).

The list is literal ``("label", "path")`` pairs. Gates read them with
``ast`` (``contract_consumers.read_registry``), not by import, so they run on
a bare ``setup-python`` and the tests can point them at a temporary tree.

``RUNTIME_PATHS`` is the table /check-cross-runtime prints; it is the same
list as ``RUNTIME_PATHS`` in ``scripts/cross_runtime_check.py``
(``tests/scripts/test_contract_consumers.py`` keeps them equal until that
script does ``from runtime_registry import RUNTIME_PATHS``).
"""

from __future__ import annotations


# (label, path prefix) of every runtime target. The Python G2P package is a
# shipped runtime (PyPI ``piper-plus-g2p``), so it is a row too; the training
# package is not a runtime.
RUNTIME_PATHS: list[tuple[str, str]] = [
    ("Python G2P", "src/python/g2p/piper_plus_g2p/"),
    ("Python runtime", "src/python_run/piper_plus/"),
    ("C# Core", "src/csharp/PiperPlus.Core/"),
    ("C# CLI", "src/csharp/PiperPlus.Cli/"),
    ("Rust core", "src/rust/piper-core/"),
    ("Rust CLI", "src/rust/piper-cli/"),
    ("Rust G2P", "src/rust/piper-plus-g2p/"),
    ("Rust WASM", "src/rust/piper-wasm/"),
    ("Go runtime", "src/go/piperplus/"),
    ("Go CLI", "src/go/cmd/piper-plus/"),
    ("Go G2P", "src/go/phonemize/"),
    ("WASM npm (TTS)", "src/wasm/openjtalk-web/"),
    ("WASM npm (G2P)", "src/wasm/g2p/"),
    ("C API", "src/cpp/"),
    ("iOS SPM", "Sources/PiperPlus/"),
    ("Swift G2P", "Sources/PiperPlusG2P/"),
    ("Kotlin Android", "android/piper-plus-g2p/"),
    ("Docker python-inference", "docker/python-inference/"),
    ("Docker webui", "docker/webui/"),
]

# Every runtime a contract's [[consumers]] rows must account for.
CONTRACT_RUNTIMES: list[tuple[str, str]] = list(RUNTIME_PATHS)
