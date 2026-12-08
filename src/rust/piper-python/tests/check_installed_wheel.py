"""Exercise the installed Rust extension, not the canonical Python package.

The existing CLI fixture has constant audio output: this is an ABI, native
runtime, and array conversion smoke test, not a speech quality measurement.
"""

import importlib
import importlib.machinery
import os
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


def main() -> None:
    if sys.argv[1] == "--installed":
        smoke(Path(sys.argv[2]), Path(sys.argv[3]))
        return

    wheels = list(Path(sys.argv[1]).resolve().glob("*.whl"))
    assert len(wheels) == 1, wheels
    model = Path(sys.argv[2]).resolve() / "model.onnx"
    assert model.is_file()
    with tempfile.TemporaryDirectory(prefix="piper-native-") as directory:
        root = Path(directory)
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
            ],
            cwd=root,
            check=True,
        )


if __name__ == "__main__":
    main()
