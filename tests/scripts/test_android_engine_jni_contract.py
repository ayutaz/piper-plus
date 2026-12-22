"""The Kotlin engine bridge, its JNI wrapper and the C API header agree.

A missing JNI export is an ``UnsatisfiedLinkError`` only at the first call
on a device. The module's own JVM test (``JniBindingContractTest``) runs in
the L1 job of kotlin-g2p-ci.yml, which runs only when ``android/`` or the C++
sources change; this copy runs on every PR, so a change elsewhere that drops
the declaration is caught too. It reads the sources:

- every ``external fun`` of ``PiperPlusNative`` has its
  ``Java_com_piperplus_PiperPlusNative_<name>`` export in
  ``piper_plus_jni.cpp``, and every export has its ``external fun``;
- ``PiperPlus.setLanguage`` reaches ``piper_plus_set_language``, declared in
  ``src/cpp/piper_plus.h`` (Issue #1399: pt-PT / pt-pt read European
  Portuguese in synthesis).
"""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "android" / "piper-plus" / "src" / "main"
BRIDGE = MODULE / "java" / "com" / "piperplus" / "PiperPlusNative.kt"
ENGINE = MODULE / "java" / "com" / "piperplus" / "PiperPlus.kt"
JNI = MODULE / "cpp" / "piper_plus_jni.cpp"
HEADER = ROOT / "src" / "cpp" / "piper_plus.h"


def _externals(text: str) -> set[str]:
    return set(re.findall(r"external\s+fun\s+(\w+)\s*\(", text))


def _exports(text: str) -> set[str]:
    return set(re.findall(r"Java_com_piperplus_PiperPlusNative_(\w+)\s*\(", text))


def test_every_external_fun_has_a_jni_export_and_back():
    externals = _externals(BRIDGE.read_text(encoding="utf-8"))
    exports = _exports(JNI.read_text(encoding="utf-8"))

    assert externals, "no external fun found"
    assert externals == exports


def test_a_missing_export_is_detected():
    externals = _externals("external fun nativeA(h: Long)\nexternal fun nativeB(h: Long)\n")
    exports = _exports("JNIEXPORT void JNICALL Java_com_piperplus_PiperPlusNative_nativeA(\n")

    assert externals - exports == {"nativeB"}


def test_set_language_reaches_the_c_api():
    bridge = BRIDGE.read_text(encoding="utf-8")
    engine = ENGINE.read_text(encoding="utf-8")
    jni = JNI.read_text(encoding="utf-8")
    header = HEADER.read_text(encoding="utf-8")

    assert re.search(
        r"external\s+fun\s+nativeSetLanguage\(\s*handle:\s*Long,\s*language:\s*String\?\s*\)",
        bridge,
    )
    body = jni.split("Java_com_piperplus_PiperPlusNative_nativeSetLanguage(", 1)[1]
    body = body.split("JNIEXPORT", 1)[0]
    assert "piper_plus_set_language(" in body
    assert re.search(r"PIPER_PLUS_API\s+PiperPlusStatus\s+piper_plus_set_language\(", header)
    # The public method takes a nullable String (null clears the language).
    assert re.search(r"fun\s+setLanguage\(\s*language:\s*String\?\s*\)", engine)
    assert "nativeSetLanguage(" in engine
