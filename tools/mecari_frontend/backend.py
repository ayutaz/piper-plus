"""Persistent Mecari analyzer: the public WASM build run by Node.

The model and the WASM files come from the sibling ``mecari-eval`` checkout
(``../mecari-eval/assets/{wasm,models}``) unless ``MECARI_WASM_DIR`` /
``MECARI_MODELS_DIR`` say otherwise. One Node process serves every request.
"""

from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import threading
from pathlib import Path
from types import TracebackType


__all__ = ["MecariWasmBackend", "default_models_dir", "default_wasm_dir"]

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
_SERVER_JS = _HERE / "mecari_server.js"
_STDERR_KEEP = 20


def default_wasm_dir() -> Path:
    env = os.environ.get("MECARI_WASM_DIR")
    return Path(env) if env else _REPO_ROOT.parent / "mecari-eval" / "assets" / "wasm"


def default_models_dir() -> Path:
    env = os.environ.get("MECARI_MODELS_DIR")
    return Path(env) if env else _REPO_ROOT.parent / "mecari-eval" / "assets" / "models"


class MecariWasmBackend:
    """Analyze text with Mecari; ``analyze(text)`` returns the record dict.

    The record has the shape written by ``mecari_server.js``:
    ``{"ok", "normalized_text", "tokens": [{"surface", "is_semiotic",
    "parts": [{"pron", "has_accent", "phrase_start", "accent_type"}]}]}``.
    """

    def __init__(
        self,
        wasm_dir: Path | None = None,
        models_dir: Path | None = None,
        model_id: str = "mecari_prons_pitch",
        node: str = "node",
        timeout_s: float = 30.0,
    ) -> None:
        self.wasm_dir = Path(wasm_dir) if wasm_dir else default_wasm_dir()
        self.models_dir = Path(models_dir) if models_dir else default_models_dir()
        self.model_id = model_id
        self.timeout_s = timeout_s
        self._stderr: collections.deque[str] = collections.deque(maxlen=_STDERR_KEEP)
        self._ready = threading.Event()
        self._responses: queue.Queue[str | None] = queue.Queue()
        self._lock = threading.Lock()
        self.closed = False
        try:
            self._proc = subprocess.Popen(
                [
                    node,
                    str(_SERVER_JS),
                    "--wasm",
                    str(self.wasm_dir),
                    "--models",
                    str(self.models_dir),
                    "--model",
                    model_id,
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                bufsize=1,
            )
        except OSError as e:
            self.closed = True
            raise RuntimeError(f"mecari: cannot start node ({node}): {e}") from e
        threading.Thread(target=self._read_stderr, daemon=True).start()
        threading.Thread(target=self._read_stdout, daemon=True).start()
        if not self._wait_ready():
            self.close()
            raise RuntimeError(self._failure("mecari: server did not become ready"))

    # -- public API ---------------------------------------------------------

    @property
    def pid(self) -> int:
        return self._proc.pid

    def analyze(self, text: str) -> dict:
        """Return the Mecari record for *text*; raise RuntimeError on failure."""
        with self._lock:
            if self.closed:
                raise RuntimeError("mecari: backend is closed")
            if self._proc.poll() is not None:
                raise RuntimeError(self._failure("mecari: server exited"))
            try:
                self._proc.stdin.write(json.dumps({"text": text}, ensure_ascii=False))
                self._proc.stdin.write("\n")
                self._proc.stdin.flush()
            except OSError as e:
                raise RuntimeError(self._failure(f"mecari: write failed: {e}")) from e
            try:
                line = self._responses.get(timeout=self.timeout_s)
            except queue.Empty:
                raise RuntimeError(
                    self._failure(f"mecari: no response within {self.timeout_s}s")
                ) from None
            if line is None:
                raise RuntimeError(self._failure("mecari: server exited"))
        record = json.loads(line)
        if not record.get("ok"):
            raise RuntimeError(f"mecari: {record.get('error', 'analysis failed')}")
        return record

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        proc = self._proc
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    def __enter__(self) -> MecariWasmBackend:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        if not getattr(self, "closed", True):
            self.close()

    # -- internals ----------------------------------------------------------

    def _wait_ready(self) -> bool:
        # Wake up early when the process dies instead of waiting the full timeout.
        step = 0.05
        waited = 0.0
        while waited < self.timeout_s:
            if self._ready.wait(step):
                return True
            if self._proc.poll() is not None:
                return self._ready.is_set()
            waited += step
        return False

    def _read_stderr(self) -> None:
        for line in self._proc.stderr:
            line = line.rstrip("\n")
            if line == "ready":
                self._ready.set()
            else:
                self._stderr.append(line)

    def _read_stdout(self) -> None:
        for line in self._proc.stdout:
            if line.strip():
                self._responses.put(line)
        self._responses.put(None)

    def _failure(self, message: str) -> str:
        tail = "\n".join(self._stderr)
        return f"{message}\n--- node stderr (last {_STDERR_KEEP} lines) ---\n{tail}"
