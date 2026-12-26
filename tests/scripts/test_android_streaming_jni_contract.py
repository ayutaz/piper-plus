"""The Kotlin streaming bridge, its JNI wrapper and the C API agree (Issue #1089).

``PiperPlus.synthesizeStream`` drives the C API iterator through
``PiperPlusNative.nativeSynthNext``. No CI job compiles the JNI C++ of
``android/piper-plus`` (CodeQL compiles only the Kotlin), and a mismatch
between the ``external fun`` and its ``Java_..._nativeSynthNext`` export is an
``UnsatisfiedLinkError`` only at the first call on a device. This test reads
the sources and pins:

- ``nativeSynthNext(handle: Long, isLast: BooleanArray): ShortArray`` on the
  Kotlin side, and the JNI export with ``jlong`` / ``jbooleanArray`` and a
  ``jshortArray`` return;
- the JNI export sets ``isLast`` from the chunk's ``is_last`` (or
  ``PIPER_PLUS_DONE``) and no longer ends the stream on an empty chunk: a
  sentence that phonemizes to nothing is a 0-sample chunk with ``is_last = 0``
  (``IteratorGoesOnPastAnEmptyMidSentence`` in
  ``src/cpp/tests/test_c_api_streaming_inference_count.cpp``);
- ``synthesizeStream`` stops on ``isLast`` and skips empty chunks;
- ``PiperPlusAudioChunk.is_last`` is still in ``src/cpp/piper_plus.h``;
- (issue #1416) ``nativeSynthCancel(handle: Long)`` and its JNI export, which
  calls ``piper_plus_synth_cancel``, and ``synthesizeStream`` calls it in a
  ``finally`` so a flow stopped before the last chunk frees the engine. The
  behaviour is tested on the JVM by
  ``android/piper-plus/src/test/java/com/piperplus/PiperPlusStreamCancelTest.kt``
  and in C++ by ``src/cpp/tests/test_c_api_synth_cancel.cpp``.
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
C_API_TEST = ROOT / "src" / "cpp" / "tests" / "test_c_api_streaming_inference_count.cpp"

EXPORT = "Java_com_piperplus_PiperPlusNative_nativeSynthNext"
CANCEL_EXPORT = "Java_com_piperplus_PiperPlusNative_nativeSynthCancel"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _jni_function(jni: str, export: str) -> tuple[str, str]:
    """The (return type + parameter list, body) of one JNI export."""
    match = re.search(
        rf"JNIEXPORT\s+(\w+)\s+JNICALL\s+{export}\s*\((.*?)\)\s*\{{",
        jni,
        re.S,
    )
    assert match, f"{export} is not exported in {JNI.relative_to(ROOT)}"
    body = jni[match.end() :].split("JNIEXPORT", 1)[0]
    return f"{match.group(1)}({' '.join(match.group(2).split())})", body


def _kotlin_function_body(text: str, name: str) -> str:
    start = re.search(rf"fun\s+{name}\s*\(", text)
    assert start, f"fun {name} not found"
    return text[start.start() :].split("\n    fun ", 1)[0]


def _externals(text: str) -> set[str]:
    return set(re.findall(r"external\s+fun\s+(\w+)\s*\(", text))


def _exports(text: str) -> set[str]:
    return set(re.findall(r"Java_com_piperplus_PiperPlusNative_(\w+)\s*\(", text))


def test_every_external_fun_has_a_jni_export_and_back():
    assert _externals(_read(BRIDGE)) == _exports(_read(JNI))


def test_synth_next_signature_matches_on_both_sides():
    bridge = _read(BRIDGE)
    assert re.search(
        r"external\s+fun\s+nativeSynthNext\(\s*handle:\s*Long,\s*isLast:\s*BooleanArray\s*\)"
        r"\s*:\s*ShortArray\b(?!\?)",
        bridge,
    ), "nativeSynthNext must be (handle: Long, isLast: BooleanArray): ShortArray"

    signature, _body = _jni_function(_read(JNI), EXPORT)
    assert signature.startswith("jshortArray("), signature
    params = [p.strip() for p in signature[len("jshortArray(") : -1].split(",")]
    # JNIEnv *, jobject (this), then the Kotlin parameters in order.
    assert len(params) == 4, signature
    assert params[0].startswith("JNIEnv"), signature
    assert params[2].startswith("jlong"), signature
    assert params[3].startswith("jbooleanArray"), signature


def test_synth_next_reports_is_last_and_does_not_end_on_an_empty_chunk():
    _signature, body = _jni_function(_read(JNI), EXPORT)
    assert "piper_plus_synth_next(" in body
    assert "is_last" in body and "PIPER_PLUS_DONE" in body
    assert "SetBooleanArrayRegion" in body
    # Before #1089 an empty chunk returned null, which the flow read as the end.
    assert not re.search(r"num_samples\s*>\s*0\s*\)\s*\{\s*return", body), (
        "an empty chunk must not decide the end of the stream"
    )


def test_synthesize_stream_stops_on_is_last_and_skips_empty_chunks():
    body = _kotlin_function_body(_read(ENGINE), "synthesizeStream")
    assert re.search(r"nativeSynthNext\(\s*nativeHandle\s*,\s*isLast\s*\)", body)
    assert re.search(r"if\s*\(\s*isLast\[0\]\s*\)\s*\{?\s*break", body)
    assert "isNotEmpty()" in body
    assert "?: break" not in body, "a null / empty chunk must not end the flow"


def test_the_c_api_still_flags_the_last_chunk():
    header = _read(HEADER)
    assert re.search(r"typedef\s+struct[^}]*\bis_last\b[^}]*\}\s*PiperPlusAudioChunk", header, re.S)
    assert "IteratorGoesOnPastAnEmptyMidSentence" in _read(C_API_TEST)


def test_synth_cancel_signature_matches_on_both_sides():
    assert re.search(
        r"external\s+fun\s+nativeSynthCancel\(\s*handle:\s*Long\s*\)\s*(?:\n|$)",
        _read(BRIDGE),
    ), "nativeSynthCancel must be (handle: Long) with no return value"

    signature, body = _jni_function(_read(JNI), CANCEL_EXPORT)
    assert signature.startswith("void("), signature
    params = [p.strip() for p in signature[len("void(") : -1].split(",")]
    assert len(params) == 3, signature
    assert params[2].startswith("jlong"), signature
    assert "piper_plus_synth_cancel(" in body
    # It runs on the exit path of a flow that may already be failing.
    assert "throwPiperException" not in body


def test_synthesize_stream_cancels_in_finally_when_stopped_early():
    body = _kotlin_function_body(_read(ENGINE), "synthesizeStream")
    assert "finally" in body
    finally_block = body.rsplit("finally", 1)[1]
    assert re.search(r"nativeSynthCancel\(\s*nativeHandle\s*\)", finally_block), (
        "a flow stopped before the last chunk must free the engine (issue #1416)"
    )


def test_the_c_api_declares_synth_cancel_and_a_test_covers_it():
    assert re.search(
        r"PiperPlusStatus\s+piper_plus_synth_cancel\(\s*PiperPlusEngine\s*\*\s*engine\s*\)",
        _read(HEADER),
    )
    cancel_test = ROOT / "src" / "cpp" / "tests" / "test_c_api_synth_cancel.cpp"
    assert "CancelMidStreamFreesTheEngine" in _read(cancel_test)


def test_a_missing_export_is_detected():
    externals = _externals("external fun nativeA(h: Long)\nexternal fun nativeB(h: Long)\n")
    exports = _exports("JNIEXPORT void JNICALL Java_com_piperplus_PiperPlusNative_nativeA(\n")
    assert externals - exports == {"nativeB"}


def test_an_old_signature_is_detected():
    old = (
        "JNIEXPORT jshortArray JNICALL\n"
        f"{EXPORT}(\n        JNIEnv *env,\n        jobject /* thiz */,\n        jlong handle) {{\n}}\n"
    )
    signature, _body = _jni_function(old, EXPORT)
    params = signature[len("jshortArray(") : -1].split(",")
    assert len(params) == 3
