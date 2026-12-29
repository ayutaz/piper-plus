"""Thread counts inside the workers of the dataset preprocessing tools.

``python -m piper_train.preprocess`` starts ``--max-workers`` processes
(``os.cpu_count()`` by default). Each worker's numerical libraries (torch's
intra-op pool, the BLAS that numpy / scipy load, the onnxruntime session of
the Silero VAD) used to start one thread per core as well, so a 96-core
machine ran 96 x 96 threads: the load average reached 3,200 and preprocess
advanced 12 utterances a second. The other tools that start worker processes
(``cache_audio``, ``add_prosody_features``, ``audit_dataset``,
``prepare_bilingual_dataset``, ``prepare_multilingual_dataset``) had the same
shape.

With two or more workers each worker now uses one thread per library, unless
the user set the library's environment variable (``OMP_NUM_THREADS`` and so on),
whose value is kept. With one worker nothing changes.

Every test runs the tool's ``main`` (the CLI entry) in a subprocess with the
process start method the platform uses by default. The subprocess is a small
probe script that wraps a function the workers call and records, from inside
the worker, ``torch.get_num_threads()``, the thread environment variables, the
thread pools ``threadpoolctl`` sees and the onnxruntime session's
``intra_op_num_threads``. The wrapping is done at the top of the probe script,
so it is in place in ``spawn`` / ``forkserver`` workers (which import the main
script again) as well as in ``fork`` workers.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path

import pytest


pytest.importorskip("torch")
pytest.importorskip("soundfile")

pytestmark = [pytest.mark.unit, pytest.mark.training]

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)

# Which environment variable a threadpoolctl ``internal_api`` follows.
_POOL_ENV = {
    "openmp": "OMP_NUM_THREADS",
    "openblas": "OPENBLAS_NUM_THREADS",
    "mkl": "MKL_NUM_THREADS",
}

RUN_TIMEOUT_SECONDS = int(os.environ.get("PREPROCESS_TEST_TIMEOUT", "300"))

_SRC_PYTHON = Path(__file__).resolve().parents[1]

PROBE_SCRIPT = r"""
import functools
import importlib
import json
import os
import sys
import uuid

SPEC = json.loads(os.environ["THREAD_PROBE_SPEC"])
VARS = SPEC["vars"]
_seen = set()


def _record(tag, session=None):
    key = (os.getpid(), tag)
    if key in _seen:
        return
    _seen.add(key)
    import torch

    try:
        import threadpoolctl

        pools = [
            [i["internal_api"], i["num_threads"]]
            for i in threadpoolctl.threadpool_info()
        ]
    except ImportError:
        pools = None
    ort_intra = None
    if session is not None:
        ort_intra = session.get_session_options().intra_op_num_threads
    rec = {
        "tag": tag,
        "pid": os.getpid(),
        "worker": os.getpid() != int(os.environ["THREAD_PROBE_MAIN_PID"]),
        "torch": torch.get_num_threads(),
        "env": {k: os.environ.get(k) for k in VARS},
        "pools": pools,
        "ort_intra": ort_intra,
    }
    path = os.path.join(SPEC["out"], f"{os.getpid()}-{uuid.uuid4().hex}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f)


def _wrap(target):
    module_name, attr = target.split(":")
    module = importlib.import_module(module_name)
    owner = module
    parts = attr.split(".")
    for part in parts[:-1]:
        owner = getattr(owner, part)
    name = parts[-1]
    original = getattr(owner, name)
    if name == "__init__":

        @functools.wraps(original)
        def init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            _record(target, session=self.session)

        setattr(owner, name, init)
        return

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        _record(target)
        return original(*args, **kwargs)

    setattr(owner, name, wrapper)


for _target in SPEC["wrap"]:
    _wrap(_target)


if __name__ == "__main__":
    os.environ["THREAD_PROBE_MAIN_PID"] = str(os.getpid())
    module = importlib.import_module(SPEC["module"])
    sys.argv = [SPEC["module"], *SPEC["argv"]]
    code = module.main()
    sys.exit(code if isinstance(code, int) else 0)
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_sine_wav(path: Path, seconds: float = 0.8, rate: int = 22050) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 220 * n / rate)))
        for n in range(int(seconds * rate))
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(frames)


def _base_env(user_env: dict[str, str] | None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in THREAD_ENV_VARS}
    env.pop("PIPER_PLUS_INTRA_THREADS", None)
    paths = [str(_SRC_PYTHON), str(_SRC_PYTHON / "g2p")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.update(user_env or {})
    return env


def _run_probe(
    tmp_path: Path,
    module: str,
    argv: list[str],
    wrap: list[str],
    *,
    user_env: dict[str, str] | None = None,
    start_method: str | None = None,
) -> list[dict]:
    out = tmp_path / "probe_out"
    out.mkdir()
    script = tmp_path / "thread_probe.py"
    source = PROBE_SCRIPT
    if start_method is not None:
        source = source.replace(
            'if __name__ == "__main__":\n',
            'if __name__ == "__main__":\n'
            f"    import multiprocessing; multiprocessing.set_start_method({start_method!r})\n",
            1,
        )
    script.write_text(source, encoding="utf-8")
    env = _base_env(user_env)
    env["THREAD_PROBE_SPEC"] = json.dumps(
        {
            "module": module,
            "argv": argv,
            "wrap": wrap,
            "out": str(out),
            "vars": list(THREAD_ENV_VARS),
        }
    )
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=RUN_TIMEOUT_SECONDS,
        check=False,
    )
    assert proc.returncode == 0, (proc.stdout[-3000:], proc.stderr[-6000:])
    records = [json.loads(p.read_text("utf-8")) for p in sorted(out.glob("*.json"))]
    assert records, ("the probe recorded nothing", proc.stderr[-4000:])
    return records


_FRESH_TORCH_THREADS: int | None = None


def _fresh_torch_threads() -> int:
    """``torch.get_num_threads()`` of a new process with no thread variables."""
    global _FRESH_TORCH_THREADS  # noqa: PLW0603
    if _FRESH_TORCH_THREADS is None:
        out = subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.get_num_threads())"],
            env=_base_env(None),
            capture_output=True,
            text=True,
            check=True,
            timeout=RUN_TIMEOUT_SECONDS,
        ).stdout
        _FRESH_TORCH_THREADS = int(out.strip())
    return _FRESH_TORCH_THREADS


def _worker_records(records: list[dict], tag: str | None = None) -> list[dict]:
    found = [r for r in records if r["worker"] and (tag is None or r["tag"] == tag)]
    assert found, ("no record from a worker process", tag, records)
    return found


def _assert_limited(records: list[dict], user_env: dict[str, str]) -> None:
    """Each worker uses one thread per library, or the value the user set."""
    expected_env = {k: user_env.get(k, "1") for k in THREAD_ENV_VARS}
    for rec in records:
        assert rec["env"] == expected_env, rec
        assert rec["torch"] == int(expected_env["OMP_NUM_THREADS"]), rec
        for api, num_threads in rec["pools"] or []:
            var = _POOL_ENV.get(api)
            if var is not None:
                assert num_threads == int(expected_env[var]), (api, rec)
        if rec["ort_intra"] is not None:
            expected_ort = int(user_env.get("PIPER_PLUS_INTRA_THREADS", "1"))
            assert rec["ort_intra"] == expected_ort, rec


def _assert_unchanged(records: list[dict]) -> None:
    """With one worker the worker keeps the libraries' own defaults."""
    for rec in records:
        assert rec["env"] == dict.fromkeys(THREAD_ENV_VARS), rec
        assert rec["torch"] == _fresh_torch_threads(), rec
        if rec["ort_intra"] is not None:
            assert rec["ort_intra"] == 0, rec  # onnxruntime's default


USER_ENV = {
    "OMP_NUM_THREADS": "3",
    "OPENBLAS_NUM_THREADS": "2",
    # onnxruntime's threads (the Silero VAD session of preprocess).
    "PIPER_PLUS_INTRA_THREADS": "2",
}


# ---------------------------------------------------------------------------
# python -m piper_train.preprocess
# ---------------------------------------------------------------------------

PREPROCESS_TEXTS = [
    "Hello world, this is a test.",
    "Where are you going?",
    "The quick brown fox.",
    "It is a sunny day.",
]

PREPROCESS_WRAP = [
    "piper_train.preprocess:_cache_audio",
    "piper_train.norm_audio.vad:SileroVoiceActivityDetector.__init__",
]


def _preprocess_argv(tmp_path: Path, workers: int) -> list[str]:
    in_dir = tmp_path / "in"
    in_dir.mkdir()
    (in_dir / "metadata.csv").write_text(
        "".join(f"utt{i:02d}|{t}\n" for i, t in enumerate(PREPROCESS_TEXTS)),
        encoding="utf-8",
    )
    for i in range(len(PREPROCESS_TEXTS)):
        _write_sine_wav(in_dir / "wavs" / f"utt{i:02d}.wav")
    return [
        "--input-dir",
        str(in_dir),
        "--output-dir",
        str(tmp_path / "out"),
        "--language",
        "en",
        "--sample-rate",
        "22050",
        "--dataset-format",
        "ljspeech",
        "--single-speaker",
        # The Silero VAD runs an onnxruntime session in each worker.
        "--no-energy-vad",
        "--max-workers",
        str(workers),
    ]


def _check_preprocess_output(tmp_path: Path) -> None:
    rows = (tmp_path / "out" / "dataset.jsonl").read_text("utf-8").splitlines()
    assert len(rows) == len(PREPROCESS_TEXTS)


def _other_start_method() -> str | None:
    """A start method other than the default one, to cover fork and spawn."""
    default = multiprocessing.get_start_method()
    available = multiprocessing.get_all_start_methods()
    for method in ("fork", "spawn"):
        if method != default and method in available:
            return method
    return None


class TestPreprocess:
    def test_two_workers_use_one_thread_each(self, tmp_path: Path) -> None:
        argv = _preprocess_argv(tmp_path, workers=2)
        records = _run_probe(tmp_path, "piper_train.preprocess", argv, PREPROCESS_WRAP)
        _check_preprocess_output(tmp_path)
        _assert_limited(_worker_records(records), {})
        vad = _worker_records(records, PREPROCESS_WRAP[1])
        assert all(r["ort_intra"] == 1 for r in vad), vad

    def test_other_start_method(self, tmp_path: Path) -> None:
        method = _other_start_method()
        if method is None:
            pytest.skip("only one process start method is available")
        argv = _preprocess_argv(tmp_path, workers=2)
        records = _run_probe(
            tmp_path,
            "piper_train.preprocess",
            argv,
            PREPROCESS_WRAP,
            start_method=method,
        )
        _check_preprocess_output(tmp_path)
        _assert_limited(_worker_records(records), {})

    def test_user_values_are_kept(self, tmp_path: Path) -> None:
        argv = _preprocess_argv(tmp_path, workers=2)
        records = _run_probe(
            tmp_path,
            "piper_train.preprocess",
            argv,
            PREPROCESS_WRAP,
            user_env=USER_ENV,
        )
        _assert_limited(_worker_records(records), USER_ENV)
        vad = _worker_records(records, PREPROCESS_WRAP[1])
        assert all(r["ort_intra"] == 2 for r in vad), vad

    def test_one_worker_is_unchanged(self, tmp_path: Path) -> None:
        argv = _preprocess_argv(tmp_path, workers=1)
        records = _run_probe(tmp_path, "piper_train.preprocess", argv, PREPROCESS_WRAP)
        _check_preprocess_output(tmp_path)
        _assert_unchanged(_worker_records(records))


# ---------------------------------------------------------------------------
# python -m piper_train.tools.cache_audio
# ---------------------------------------------------------------------------

CACHE_AUDIO_WRAP = ["piper_train.tools.cache_audio:_process_one"]


def _cache_audio_argv(tmp_path: Path, workers: int) -> list[str]:
    data = tmp_path / "data"
    with _open_new(data / "dataset.jsonl") as f:
        for i in range(4):
            wav = data / "wavs" / f"u{i}.wav"
            _write_sine_wav(wav)
            f.write(
                json.dumps(
                    {
                        "audio_path": str(wav),
                        "phoneme_ids": [1, 2, 3, 2],
                        "speaker_id": 0,
                        "text": f"utterance {i}",
                    }
                )
                + "\n"
            )
    return [
        "--dataset",
        str(data / "dataset.jsonl"),
        "--cache-dir",
        str(tmp_path / "cache"),
        "--sample-rate",
        "22050",
        "--workers",
        str(workers),
    ]


def _open_new(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return open(path, "w", encoding="utf-8")


class TestCacheAudio:
    @pytest.fixture(autouse=True)
    def _needs_soxr(self) -> None:
        pytest.importorskip("soxr")

    def test_two_workers_use_one_thread_each(self, tmp_path: Path) -> None:
        argv = _cache_audio_argv(tmp_path, workers=2)
        records = _run_probe(
            tmp_path, "piper_train.tools.cache_audio", argv, CACHE_AUDIO_WRAP
        )
        _assert_limited(_worker_records(records), {})

    def test_user_values_are_kept(self, tmp_path: Path) -> None:
        argv = _cache_audio_argv(tmp_path, workers=2)
        records = _run_probe(
            tmp_path,
            "piper_train.tools.cache_audio",
            argv,
            CACHE_AUDIO_WRAP,
            user_env=USER_ENV,
        )
        _assert_limited(_worker_records(records), USER_ENV)

    def test_one_worker_is_unchanged(self, tmp_path: Path) -> None:
        argv = _cache_audio_argv(tmp_path, workers=1)
        records = _run_probe(
            tmp_path, "piper_train.tools.cache_audio", argv, CACHE_AUDIO_WRAP
        )
        _assert_unchanged(_worker_records(records))


# ---------------------------------------------------------------------------
# python -m piper_train.tools.add_prosody_features
# ---------------------------------------------------------------------------

PROSODY_WRAP = ["piper_train.tools.add_prosody_features:process_utterance"]


def _prosody_argv(tmp_path: Path, workers: int) -> list[str]:
    with _open_new(tmp_path / "src" / "dataset.jsonl") as f:
        for text in ["こんにちは", "ありがとう", "さようなら"]:
            f.write(json.dumps({"text": text, "phoneme_ids": [1]}) + "\n")
    return [
        "--input-dataset",
        str(tmp_path / "src" / "dataset.jsonl"),
        "--output-dir",
        str(tmp_path / "out"),
        "--workers",
        str(workers),
    ]


class TestAddProsodyFeatures:
    @pytest.fixture(autouse=True)
    def _needs_openjtalk(self) -> None:
        pytest.importorskip("pyopenjtalk")

    def test_two_workers_use_one_thread_each(self, tmp_path: Path) -> None:
        argv = _prosody_argv(tmp_path, workers=2)
        records = _run_probe(
            tmp_path, "piper_train.tools.add_prosody_features", argv, PROSODY_WRAP
        )
        _assert_limited(_worker_records(records), {})

    def test_one_worker_is_unchanged(self, tmp_path: Path) -> None:
        argv = _prosody_argv(tmp_path, workers=1)
        records = _run_probe(
            tmp_path, "piper_train.tools.add_prosody_features", argv, PROSODY_WRAP
        )
        _assert_unchanged(_worker_records(records))


# ---------------------------------------------------------------------------
# python -m piper_train.tools.audit_dataset
# ---------------------------------------------------------------------------

AUDIT_WRAP = ["piper_train.tools.audit_dataset:_measure_job"]


def _audit_argv(tmp_path: Path, jobs: int) -> list[str]:
    data = tmp_path / "data"
    with _open_new(data / "train.jsonl") as f:
        for i in range(4):
            _write_sine_wav(data / "wav" / f"u{i}.wav", seconds=1.2)
            f.write(
                json.dumps(
                    {
                        "id": f"u{i}",
                        "audio_path": f"wav/u{i}.wav",
                        "text": f"Sentence number {i}.",
                        "speaker": "spk_a",
                        "language": "en",
                        "corpus": "corpus_x",
                    }
                )
                + "\n"
            )
    return [
        "--manifest",
        f"train={data / 'train.jsonl'}",
        "--output",
        str(tmp_path / "out" / "audit.jsonl"),
        "--summary",
        str(tmp_path / "out" / "summary.json"),
        "--no-f0",
        "--jobs",
        str(jobs),
    ]


class TestAuditDataset:
    def test_two_jobs_use_one_thread_each(self, tmp_path: Path) -> None:
        argv = _audit_argv(tmp_path, jobs=2)
        records = _run_probe(
            tmp_path, "piper_train.tools.audit_dataset", argv, AUDIT_WRAP
        )
        _assert_limited(_worker_records(records), {})

    def test_one_job_is_unchanged(self, tmp_path: Path) -> None:
        # --jobs 1 measures in the main process; nothing is limited there.
        argv = _audit_argv(tmp_path, jobs=1)
        records = _run_probe(
            tmp_path, "piper_train.tools.audit_dataset", argv, AUDIT_WRAP
        )
        assert records and not any(r["worker"] for r in records)
        _assert_unchanged(records)


# ---------------------------------------------------------------------------
# python -m piper_train.tools.prepare_multilingual_dataset /
# python -m piper_train.tools.prepare_bilingual_dataset
# ---------------------------------------------------------------------------


def _write_ja_en_source(dataset_dir: Path) -> None:
    """A copied JA/EN dataset whose cache files exist (they are not re-read)."""
    lines = []
    for i in range(2):
        rel = {
            "audio_norm_path": f"cache/22050/u{i}.pt",
            "audio_spec_path": f"cache/22050/u{i}.spec.pt",
            "audio_path": f"wavs/u{i}.wav",
        }
        for value in rel.values():
            path = dataset_dir / value
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        lines.append(
            json.dumps(
                {
                    "text": f"t{i}",
                    "speaker": "spk_a",
                    "speaker_id": 0,
                    "language_id": 0,
                    "phoneme_ids": [1, 0, 8, 0, 2],
                    "prosody_features": [None] * 5,
                    **rel,
                }
            )
        )
    (dataset_dir / "dataset.jsonl").write_text("\n".join(lines) + "\n", "utf-8")


MULTILINGUAL_WRAP = [
    "piper_train.tools.prepare_multilingual_dataset:_phonemize_batch_worker",
    "piper_train.tools.prepare_multilingual_dataset:_resample_batch_worker_no_vad",
    "piper_train.tools.prepare_multilingual_dataset:_cache_audio_batch_worker_no_vad",
]


def _multilingual_argv(tmp_path: Path, workers: int) -> list[str]:
    _write_ja_en_source(tmp_path / "src")
    base = tmp_path / "es"
    rows = ["wav_filename|a|transcript|b|c|d|e|client_id"]
    for i, text in enumerate(["hola mundo", "buenos dias", "muchas gracias"]):
        _write_sine_wav(base / "wavs" / f"es{i}.wav")
        rows.append(f"wavs/es{i}.wav|0|{text}|x|0|1|2|spk{i}")
    (base / "train.csv").write_text("\n".join(rows) + "\n", "utf-8")
    return [
        "--ja-en-dataset",
        str(tmp_path / "src" / "dataset.jsonl"),
        "--es-cml-tts",
        str(base),
        "--output-dir",
        str(tmp_path / "out"),
        "--workers",
        str(workers),
    ]


class TestPrepareMultilingual:
    @pytest.fixture(autouse=True)
    def _needs_soxr(self) -> None:
        pytest.importorskip("soxr")

    def test_two_workers_use_one_thread_each(self, tmp_path: Path) -> None:
        argv = _multilingual_argv(tmp_path, workers=2)
        records = _run_probe(
            tmp_path,
            "piper_train.tools.prepare_multilingual_dataset",
            argv,
            MULTILINGUAL_WRAP,
        )
        workers = _worker_records(records)
        assert {r["tag"] for r in workers} >= {MULTILINGUAL_WRAP[0]}, workers
        _assert_limited(workers, {})

    def test_one_worker_is_unchanged(self, tmp_path: Path) -> None:
        argv = _multilingual_argv(tmp_path, workers=1)
        records = _run_probe(
            tmp_path,
            "piper_train.tools.prepare_multilingual_dataset",
            argv,
            MULTILINGUAL_WRAP,
        )
        _assert_unchanged(records)


BILINGUAL_WRAP = [
    "piper_train.tools.prepare_bilingual_dataset:_phonemize_en_worker",
    "piper_train.tools.prepare_bilingual_dataset:_cache_audio_batch_worker_fast",
    # With --workers 1 the audio is cached in the main process.
    "piper_train.tools.prepare_bilingual_dataset:cache_norm_audio",
]


def _bilingual_argv(tmp_path: Path, workers: int) -> list[str]:
    _write_ja_en_source(tmp_path / "src")
    en = tmp_path / "libritts"
    rows = []
    for i, text in enumerate(["Hi there.", "Good morning.", "See you."]):
        _write_sine_wav(en / "wavs" / f"100_{i}.wav")
        rows.append(f"100_{i}|{text}|{text}")
    (en / "metadata.csv").write_text("\n".join(rows) + "\n", "utf-8")
    return [
        "--ja-dataset",
        str(tmp_path / "src" / "dataset.jsonl"),
        "--ja-already-bilingual",
        "--en-libritts",
        str(en),
        "--output-dir",
        str(tmp_path / "out"),
        "--workers",
        str(workers),
    ]


class TestPrepareBilingual:
    @pytest.fixture(autouse=True)
    def _needs_g2p(self) -> None:
        pytest.importorskip("pyopenjtalk")

    def test_two_workers_use_one_thread_each(self, tmp_path: Path) -> None:
        argv = _bilingual_argv(tmp_path, workers=2)
        records = _run_probe(
            tmp_path,
            "piper_train.tools.prepare_bilingual_dataset",
            argv,
            BILINGUAL_WRAP,
        )
        workers = _worker_records(records)
        assert {r["tag"] for r in workers} == set(BILINGUAL_WRAP[:2]), workers
        _assert_limited(workers, {})

    def test_one_worker_is_unchanged(self, tmp_path: Path) -> None:
        argv = _bilingual_argv(tmp_path, workers=1)
        records = _run_probe(
            tmp_path,
            "piper_train.tools.prepare_bilingual_dataset",
            argv,
            BILINGUAL_WRAP,
        )
        _assert_unchanged(records)
