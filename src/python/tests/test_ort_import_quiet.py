"""The CLIs do not pass on what ONNX Runtime logs while it is imported.

``import onnxruntime`` creates ONNX Runtime's environment at log level warning
and runs device discovery there. On a Linux host without a GPU, or a VM whose
PCI paths it cannot read, ONNX Runtime 1.22+ then writes lines such as
"[W:onnxruntime:Default, device_discovery.cc:95 GetPciBusId] Skipping
pci_bus_id ..." to file descriptor 2 (its C++ log sink), before any session
option applies (the python-tests run of test_infer_onnx_output_file on some
GitHub-hosted runners). docs/spec/output-file-contract.toml [ort_log].

macOS does not log those lines, so the child imports a stand-in onnxruntime
that writes such a line to fd 2 and then runs the real package.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TRAIN_ROOT = _REPO_ROOT / "src" / "python"
_G2P_ROOT = _TRAIN_ROOT / "g2p"
_WARNING = (
    "2026-12-27 10:41:31.853142438 [W:onnxruntime:Default, device_discovery.cc:95 "
    'GetPciBusId] Skipping pci_bus_id for PCI path at "/sys/devices/test"'
)


def _stand_in_onnxruntime(root: Path) -> Path:
    onnxruntime = pytest.importorskip("onnxruntime")
    real = Path(onnxruntime.__file__).resolve().parent
    package = root / "stand_in" / "onnxruntime"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        "import os as _os\n"
        f"_os.write(2, {(_WARNING + chr(10)).encode()!r})\n"
        f"__path__ = [{str(real)!r}]\n"
        f"__file__ = {str(real / '__init__.py')!r}\n"
        "with open(__file__, encoding='utf-8') as _f:\n"
        "    exec(compile(_f.read(), __file__, 'exec'))\n",
        encoding="utf-8",
    )
    return package.parent


def _splitter_dir(root: Path) -> Path:
    """The docker image's COPY of the runtime's text_splitter.py: the job that
    runs these tests does not install the piper_plus runtime."""
    splitter_dir = root / "splitter"
    splitter_dir.mkdir()
    shutil.copyfile(
        _REPO_ROOT / "src" / "python_run" / "piper_plus" / "text_splitter.py",
        splitter_dir / "piper_plus_text_splitter.py",
    )
    return splitter_dir


def _run(tmp_path: Path, *command: str) -> subprocess.CompletedProcess:
    stand_in = _stand_in_onnxruntime(tmp_path)
    paths = (stand_in, _TRAIN_ROOT, _G2P_ROOT, _splitter_dir(tmp_path))
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (*map(str, paths), env.get("PYTHONPATH", "")) if p
    )
    return subprocess.run(
        [sys.executable, *command],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
        check=False,
    )


@pytest.mark.parametrize(
    "command",
    [
        pytest.param(("-m", "piper_train.infer_onnx", "--help"), id="canonical"),
        pytest.param(
            ("-m", "piper_train.infer_onnx_streaming", "--help"), id="streaming"
        ),
        pytest.param(
            (
                str(_REPO_ROOT / "docker" / "python-inference" / "inference.py"),
                "--help",
            ),
            id="docker",
        ),
    ],
)
def test_import_time_ort_warning_does_not_reach_stderr(tmp_path, command):
    result = _run(tmp_path, *command)

    assert result.returncode == 0, result.stderr
    assert "onnxruntime:" not in result.stderr, result.stderr
    assert "usage:" in result.stdout


def test_stand_in_writes_the_warning_without_the_quiet_import(tmp_path):
    """The stand-in itself prints the line: the test above can fail."""
    result = _run(tmp_path, "-c", "import onnxruntime")

    assert result.returncode == 0, result.stderr
    assert _WARNING in result.stderr
