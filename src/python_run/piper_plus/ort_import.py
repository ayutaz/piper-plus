"""Import onnxruntime without the lines it logs while it starts.

``import onnxruntime`` creates ONNX Runtime's environment at log level warning
and runs device discovery there. On a Linux host without a GPU, or a VM whose
PCI paths it cannot read, ONNX Runtime 1.22+ then writes lines such as
"[W:onnxruntime:Default, device_discovery.cc ...]" to file descriptor 2 (its
C++ log sink, not ``sys.stderr``), before any session option applies, and no
API sets the level before the import. The first import therefore runs with
fd 2 pointed at ``os.devnull`` (docs/spec/output-file-contract.toml
[ort_log]). An error the import raises still reaches the caller as an
exception, after fd 2 is back.

The same function lives in ``piper_train.ort_import`` (src/python); this copy
is here because piper-plus does not depend on piper_train.
"""

from __future__ import annotations

import os
import sys
from types import ModuleType


def import_onnxruntime() -> ModuleType:
    """Return ``onnxruntime``, importing it with fd 2 silenced the first time."""
    module = sys.modules.get("onnxruntime")
    if module is not None:
        return module
    saved = _silence_fd2()
    try:
        import onnxruntime  # noqa: PLC0415
    finally:
        _restore_fd2(saved)
    return onnxruntime


def _silence_fd2() -> int | None:
    try:
        sys.stderr.flush()
    except (AttributeError, OSError, ValueError):
        pass  # No usable sys.stderr (closed or replaced): nothing buffered to flush.
    try:
        saved = os.dup(2)
    except OSError:
        return None
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull, 2)
        finally:
            os.close(devnull)
    except OSError:
        os.close(saved)
        return None
    return saved


def _restore_fd2(saved: int | None) -> None:
    if saved is None:
        return
    try:
        os.dup2(saved, 2)
    finally:
        os.close(saved)
