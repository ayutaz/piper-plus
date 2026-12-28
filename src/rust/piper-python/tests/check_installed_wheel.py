"""Exercise the installed Rust extension, not the canonical Python package.

The existing CLI fixture has constant audio output: this is an ABI, native
runtime, and array conversion smoke test, not a speech quality measurement.
"""

import importlib
import importlib.machinery
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import venv
import wave
from pathlib import Path


def smoke(model: Path, output: Path) -> None:
    import numpy as np
    import piper_plus

    # Maturin may expose the extension through a generated package __init__.
    native = piper_plus
    if not any(
        str(native.__file__).endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES
    ):
        native = importlib.import_module("piper_plus.piper_plus")
    module_path = str(native.__file__)
    assert any(
        module_path.endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES
    ), module_path
    assert Path(module_path).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert piper_plus.PiperVoice is native.PiperVoice

    voice = piper_plus.PiperVoice(str(model), device="cpu")
    result = voice.synthesize("a", language="es")
    assert isinstance(result, piper_plus.SynthesisResult)
    assert result.sample_rate == 16000
    assert result.audio_seconds > 0
    pcm = result.audio_int16()
    floats = result.audio_float32()
    assert pcm.dtype == np.int16 and pcm.ndim == 1 and pcm.size > 0
    assert floats.dtype == np.float32 and floats.shape == pcm.shape
    assert np.isfinite(floats).all() and np.any(pcm != 0)
    np.testing.assert_allclose(floats, pcm.astype(np.float32) / 32768)
    result.save_wav(str(output))
    with wave.open(str(output), "rb") as wav:
        assert wav.getframerate() == result.sample_rate
        assert wav.getnchannels() == 1 and wav.getsampwidth() == 2
        assert wav.getnframes() == pcm.size
        np.testing.assert_array_equal(
            np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2"), pcm
        )
    np.testing.assert_array_equal(result.take_audio_int16(), pcm)
    assert result.audio_int16().size == 0
    print("Native CPU fixture, NumPy arrays and WAV passed:", module_path)


def config_text_api_case(piper_plus, fixtures: Path, case: dict) -> None:
    """A B-7 ``api_cases`` entry (``config_text``,
    docs/spec/inference-input-contract.toml ``[config_file.wrong_dtype]``).

    ``config_text`` is written as it is (parsing and writing it again would
    turn ``2.0`` into ``2``). An error case raises ``ValueError`` when the
    voice is loaded, whose message is the case's ``line_prefix`` and then
    `` [<config path>]``; a success case loads and synthesizes with no
    speaker given (``call: {}``).
    """
    model = fixtures / f"{case['model']}.onnx"
    config_path = fixtures / f"b7-{case['id']}.json"
    config_path.write_text(case["config_text"], encoding="utf-8")
    prefix = case["expect"].get("line_prefix")
    try:
        voice = piper_plus.PiperVoice(str(model), str(config_path))
    except ValueError as e:
        want = f"{prefix} [{config_path}]"
        assert prefix is not None, f"{case['id']}: unexpected {e!r}"
        assert str(e) == want, f"{case['id']}: {e!r}, expected {want!r}"
        return
    assert prefix is None, f"{case['id']}: loaded, expected {prefix!r}"
    config = json.loads(case["config_text"])
    kwargs = {}
    if "en" in (config.get("language_id_map") or {}):
        kwargs["language"] = "en"
    result = voice.synthesize("a bad cab", **kwargs)
    assert result.audio_seconds > 0, case["id"]


def invalid_input_api_cases(fixtures: Path) -> None:
    """The ``api_cases`` of tests/fixtures/onnx_io_kinds/invalid_input_cases.json
    for ``piper_python`` (B-2): an error case raises ``ValueError`` whose
    message starts with the case's ``line_prefix``; a success case
    synthesizes. ``fixtures`` holds copies of the fixture models (the engine
    writes its optimized-model cache next to a model).
    """
    import piper_plus

    doc = json.loads(
        (fixtures / "invalid_input_cases.json").read_text(encoding="utf-8")
    )
    width = doc["embedding_files"]["width"]
    caller = [1.0 / math.sqrt(width)] * width
    ran = 0
    for case in doc["api_cases"]:
        if "piper_python" not in case.get(
            "applies_to", []
        ) or "piper_python" in case.get("not_applies", {}):
            continue
        model = fixtures / f"{case['model']}.onnx"
        if "config_text" in case:
            config_text_api_case(piper_plus, fixtures, case)
            ran += 1
            continue
        config = json.loads(model.with_suffix(".onnx.json").read_text(encoding="utf-8"))
        kwargs = {}
        if "speaker_id" in case["call"]:
            kwargs["speaker_id"] = case["call"]["speaker_id"]
        embedding = case["call"].get("speaker_embedding")
        if embedding == "caller":
            embedding = caller
        elif isinstance(embedding, dict):
            embedding = list(caller if embedding["fill"] == "caller" else [])
            embedding[0] = float(case["call"]["speaker_embedding"]["first"])
        if embedding is not None:
            kwargs["speaker_embedding"] = embedding
        if "en" in (config.get("language_id_map") or {}):
            kwargs["language"] = "en"
        voice = piper_plus.PiperVoice(str(model), str(model.with_suffix(".onnx.json")))
        prefix = case["expect"].get("line_prefix")
        try:
            result = voice.synthesize("a bad cab", **kwargs)
        except ValueError as e:
            assert prefix is not None, f"{case['id']}: unexpected {e!r}"
            assert str(e).startswith(prefix), (
                f"{case['id']}: {e!r}, expected {prefix!r}"
            )
        else:
            assert prefix is None, f"{case['id']}: synthesized, expected {prefix!r}"
            assert result.audio_seconds > 0, case["id"]
        ran += 1
    assert ran >= 16, f"expected the piper_python api_cases, ran {ran}"
    # The other shapes `[speaker_embedding.api]` refuses as wrong-dtype
    # before inference (B-2 D1): not a sequence, bool / None / nested
    # elements, a NaN.
    model = fixtures / "zero-shot-multilingual-prosody.onnx"
    voice = piper_plus.PiperVoice(str(model), str(model.with_suffix(".onnx.json")))
    for bad in (
        "abc",
        123,
        {"a": 1},
        [True] * width,
        [None] * width,
        [caller],
        [math.nan] * width,
    ):
        try:
            voice.synthesize("a bad cab", speaker_embedding=bad, language="en")
        except ValueError as e:
            assert str(e).startswith("piper-plus: speaker_embedding: wrong-dtype"), (
                bad,
                e,
            )
        else:
            raise AssertionError(f"{bad!r:.40}: synthesized, expected wrong-dtype")
    print("invalid_input_cases.json api_cases passed:", ran)


def main() -> None:
    if sys.argv[1] == "--installed":
        smoke(Path(sys.argv[2]), Path(sys.argv[3]))
        if len(sys.argv) > 4:
            invalid_input_api_cases(Path(sys.argv[4]))
        return

    wheels = list(Path(sys.argv[1]).resolve().glob("*.whl"))
    assert len(wheels) == 1, wheels
    model = Path(sys.argv[2]).resolve() / "model.onnx"
    assert model.is_file()
    with tempfile.TemporaryDirectory(prefix="piper-native-") as directory:
        root = Path(directory)
        # Copies of the onnx_io_kinds fixture (B-2 api_cases): the engine
        # writes its optimized-model cache next to the model.
        fixtures = root / "onnx_io_kinds"
        fixtures.mkdir()
        source = Path(__file__).resolve().parents[4] / "tests/fixtures/onnx_io_kinds"
        for item in source.iterdir():
            if item.suffix in (".onnx", ".json"):
                shutil.copy2(item, fixtures / item.name)
        env = root / "venv"
        venv.EnvBuilder(with_pip=True).create(env)
        python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        subprocess.run(
            [str(python), "-m", "pip", "install", str(wheels[0])],
            cwd=root,
            check=True,
        )
        subprocess.run([str(python), "-m", "pip", "check"], cwd=root, check=True)
        subprocess.run(
            [
                str(python),
                "-I",
                str(Path(__file__).resolve()),
                "--installed",
                str(model),
                str(root / "output.wav"),
                str(fixtures),
            ],
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    main()
