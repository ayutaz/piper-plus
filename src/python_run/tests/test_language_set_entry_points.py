"""The model's languages at every entry point of the Python runtime (B-3).

docs/spec/cli-flag-contract.toml ``[language_resolution]`` (language_set,
no_map_unknown_text_code, library_no_map_warning) and
``[language_resolution.http_language_id]``:

- the CLI (``python -m piper_plus``): without a ``language_id_map`` a text
  ``--language`` no G2P reads is one ``piper-plus: language_id:
  unknown-language-code`` line, exit 1, before inference; a numeric
  ``--language`` follows the JSONL rules (``[0, N)`` when ``num_languages``
  N > 1); a code the G2P reads warns once (one line, not the library's too);
- the HTTP server's ``?language_id=``: a negative id is 400 in every case;
  with a map an id outside its values is 400; without one N > 1 takes
  ``[0, N)`` (400 outside), N <= 1 logs one warning and feeds 0; a value that
  is not an integer is "not given";
- the library (``PiperVoice`` / ``PiperPlus``): a code for a model without a
  map warns once per voice; a negative ``language_id`` is ``piper-plus:
  language_id: out-of-range`` before anything runs, with a map or without;
- ``fill_declared_inputs`` feeds ``speaker_embedding_mask`` whenever the
  graph declares it, as ``piper_train.ort_utils`` does.

The models are the shared ``tests/fixtures/onnx_io_kinds`` graphs, copied to
a temporary directory with the config patched.
"""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest


pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "onnx_io_kinds"
NO_MAP = "lid-without-language-map"  # lid declared, no language_id_map
MAP = "multilingual-prosody"  # lid declared, map {ja: 0, en: 1}
NO_MAP_WARNING = "has no language_id_map"
UNKNOWN_CODE = "piper-plus: language_id: unknown-language-code"
OUT_OF_RANGE = "piper-plus: language_id: out-of-range"
# The fixture's phoneme_id_map holds ASCII symbols only.
PHONEMES = [["a", "b", "c", "d"]]


@pytest.fixture(autouse=True)
def _no_cache_no_warmup(monkeypatch):
    monkeypatch.setenv("PIPER_PLUS_DISABLE_CACHE", "1")
    monkeypatch.setenv("PIPER_PLUS_DISABLE_WARMUP", "1")


@pytest.fixture
def feed_spy(monkeypatch):
    """Every feed given to ``onnxruntime.InferenceSession.run`` (copied)."""
    import onnxruntime

    calls: list[dict[str, np.ndarray]] = []
    real_run = onnxruntime.InferenceSession.run

    def run(self, output_names, input_feed, run_options=None):
        calls.append({k: np.array(v, copy=True) for k, v in input_feed.items()})
        return real_run(self, output_names, input_feed, run_options)

    monkeypatch.setattr(onnxruntime.InferenceSession, "run", run)
    return calls


def _model(name: str, work: Path, **patch) -> tuple[Path, Path]:
    """The fixture model and its config (``patch`` applied, ``None`` removes
    the key), copied under *work*."""
    work.mkdir(parents=True, exist_ok=True)
    model = work / f"{name}.onnx"
    shutil.copyfile(FIXTURE_DIR / model.name, model)
    config = json.loads((FIXTURE_DIR / f"{name}.onnx.json").read_text("utf-8"))
    for key, value in patch.items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    config_path = work / f"{model.name}.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return model, config_path


def _lids(feeds: list[dict]) -> list[list[int]]:
    return [fed["lid"].tolist() for fed in feeds]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _run_main(monkeypatch, argv: list[str], stdin: str = "") -> int:
    """``python -m piper_plus`` in this process; returns the exit status."""
    from piper_plus.__main__ import main

    monkeypatch.setattr(sys, "argv", ["piper_plus", *argv])
    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    try:
        main()
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            return int(exc.code or 0)
        print(exc.code, file=sys.stderr)
        return 1
    return 0


def _err_lines(captured) -> list[str]:
    err = captured.err
    if isinstance(err, bytes):
        err = err.decode("utf-8", "replace")
    return [line for line in err.splitlines() if line.strip()]


ENTRIES = ["file", "streaming"]


def _text_argv(model: Path, config: Path, entry: str, out: Path) -> list[str]:
    argv = ["--model", str(model), "--config", str(config)]
    if entry == "streaming":
        return [*argv, "--streaming"]
    return [*argv, "--output_file", str(out)]


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("phoneme_type", ["multilingual", "openjtalk"])
@pytest.mark.parametrize("language", ["xx", "ja-xx", "pt-XX"])
def test_cli_text_language_no_g2p_reads_without_map_is_one_error_line(
    language, phoneme_type, entry, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    model, config = _model(NO_MAP, tmp_path / "m", phoneme_type=phoneme_type)
    out = tmp_path / "out.wav"
    status = _run_main(
        monkeypatch,
        [*_text_argv(model, config, entry, out), "--language", language, "abc def"],
    )
    captured = capsysbinary.readouterr()
    lines = _err_lines(captured)
    assert not any("Traceback" in line for line in lines), lines
    assert status == 1, lines
    assert len(lines) == 1, lines
    assert lines[0].startswith(UNKNOWN_CODE), lines
    assert lines[0].endswith("[--language]"), lines
    assert feed_spy == [], "the text was synthesized"
    assert not out.exists()
    assert captured.out == b""


@pytest.mark.parametrize("entry", ENTRIES)
def test_cli_text_language_no_g2p_reads_process(entry, tmp_path):
    """The process: exit 1 and exactly one line besides the INFO logging."""
    model, config = _model(NO_MAP, tmp_path / "m")
    out = tmp_path / "out.wav"
    env = {**os.environ, "PIPER_PLUS_DISABLE_CACHE": "1"}
    env["PIPER_PLUS_DISABLE_WARMUP"] = "1"
    proc = subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        [
            sys.executable,
            "-m",
            "piper_plus",
            *_text_argv(model, config, entry, out),
            "--language",
            "xx",
            "abc def",
        ],
        capture_output=True,
        timeout=180,
        check=False,
        env=env,
    )
    stderr = proc.stderr.decode("utf-8", "replace")
    lines = [
        x
        for x in stderr.splitlines()
        if x.strip()
        and not x.startswith(("INFO:", "DEBUG:"))
        and "onnxruntime" not in x
    ]
    assert "Traceback" not in stderr, stderr
    assert proc.returncode == 1, stderr
    assert len(lines) == 1 and lines[0].startswith(UNKNOWN_CODE), lines
    assert proc.stdout == b""
    assert not out.exists()


@pytest.mark.parametrize("entry", ENTRIES)
def test_cli_text_language_g2p_reads_without_map_warns_once(entry, tmp_path):
    """The control, as a process: one warning line (the CLI's; the library's
    no_map record is dropped), exit 0, audio."""
    model, config = _model(NO_MAP, tmp_path / "m")
    out = tmp_path / "out.wav"
    env = {**os.environ, "PIPER_PLUS_DISABLE_CACHE": "1"}
    env["PIPER_PLUS_DISABLE_WARMUP"] = "1"
    proc = subprocess.run(  # noqa: S603 — sys.executable / args are trusted
        [
            sys.executable,
            "-m",
            "piper_plus",
            *_text_argv(model, config, entry, out),
            "--language",
            "en",
            "abc def. ghi jkl.",
        ],
        capture_output=True,
        timeout=180,
        check=False,
        env=env,
    )
    stderr = proc.stderr.decode("utf-8", "replace")
    assert proc.returncode == 0, stderr
    warnings = [x for x in stderr.splitlines() if "language_id_map" in x]
    assert len(warnings) == 1, stderr
    if entry == "streaming":
        assert len(proc.stdout) > 0
    else:
        with wave.open(str(out), "rb") as wf:
            assert wf.getnframes() > 0


@pytest.mark.parametrize("entry", ENTRIES)
def test_cli_numeric_language_without_map_takes_num_languages_range(
    entry, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    """``--language 1`` on a map-less model with ``num_languages: 2``: lid 1,
    no warning (the JSONL rule, [language_resolution] language_set)."""
    model, config = _model(NO_MAP, tmp_path / "m", num_languages=2)
    out = tmp_path / "out.wav"
    monkeypatch.setattr(
        "piper_plus.voice.PiperVoice.phonemize",
        lambda self, text, language_id=None, **kw: PHONEMES,
    )
    status = _run_main(
        monkeypatch,
        [*_text_argv(model, config, entry, out), "--language", "1", "abc"],
    )
    lines = _err_lines(capsysbinary.readouterr())
    assert status == 0, lines
    assert not [x for x in lines if "language_id_map" in x], lines
    assert feed_spy and {tuple(x) for x in _lids(feed_spy)} == {(1,)}


@pytest.mark.parametrize("entry", ENTRIES)
def test_cli_numeric_language_without_map_outside_range_is_out_of_range(
    entry, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    model, config = _model(NO_MAP, tmp_path / "m", num_languages=2)
    out = tmp_path / "out.wav"
    status = _run_main(
        monkeypatch,
        [*_text_argv(model, config, entry, out), "--language", "5", "abc"],
    )
    lines = _err_lines(capsysbinary.readouterr())
    assert status == 1, lines
    assert len(lines) == 1 and lines[0].startswith(OUT_OF_RANGE), lines
    assert feed_spy == []
    assert not out.exists()


# ---------------------------------------------------------------------------
# HTTP ?language_id=
# ---------------------------------------------------------------------------


def _client(name: str, work: Path, **patch):
    from fastapi.testclient import TestClient

    from piper_plus.http_server import create_app
    from piper_plus.voice import PiperVoice

    model, config = _model(name, work, **patch)
    voice = PiperVoice.load(model, config_path=config)
    voice.phonemize = lambda text, language_id=None, **kw: PHONEMES
    return TestClient(create_app(voice, synthesize_args={}))


ROUTES = ["root", "root-streaming", "timing"]


def _post(client, route: str, params: dict):
    body = {"text": "abc"}
    if route == "root":
        return client.post("/", json=body, params=params)
    if route == "root-streaming":
        return client.post("/", json=body, params={**params, "streaming": "true"})
    return client.post("/api/phoneme-timing", json=body, params=params)


WRONG_DTYPE = "piper-plus: language_id: wrong-dtype"
# The key of the Python HTTP server's 400 body (its other 400s use it too).
ERROR_KEY = "error"

# (id, model, config patch, ?language_id=, expected status, expected lid for
# a 200 / the line's prefix for a 400)
HTTP_CASES = [
    ("no-map-no-num-languages-id-1", NO_MAP, {"num_languages": None}, "1", 200, 0),
    ("no-map-no-num-languages-id-5", NO_MAP, {"num_languages": None}, "5", 200, 0),
    ("no-map-one-language-id-5", NO_MAP, {"num_languages": 1}, "5", 200, 0),
    (
        "no-map-no-num-languages-id--1",
        NO_MAP,
        {"num_languages": None},
        "-1",
        400,
        OUT_OF_RANGE,
    ),
    ("no-map-two-languages-id-1", NO_MAP, {"num_languages": 2}, "1", 200, 1),
    ("no-map-two-languages-id-5", NO_MAP, {"num_languages": 2}, "5", 400, OUT_OF_RANGE),
    (
        "no-map-two-languages-id--1",
        NO_MAP,
        {"num_languages": 2},
        "-1",
        400,
        OUT_OF_RANGE,
    ),
    ("empty-map-id-5", NO_MAP, {"language_id_map": {}}, "5", 200, 0),
    ("map-id-1", MAP, {}, "1", 200, 1),
    ("map-id-5", MAP, {}, "5", 400, OUT_OF_RANGE),
    ("map-id--1", MAP, {}, "-1", 400, OUT_OF_RANGE),
    (
        "sparse-map-id-1",
        MAP,
        {"language_id_map": {"ja": 0, "en": 2}},
        "1",
        400,
        OUT_OF_RANGE,
    ),
    # [language_resolution.http_language_id] not_an_integer: 400 wrong-dtype,
    # as a JSONL line's string id (before B-3: "not given", lid 0).
    ("map-not-an-integer", MAP, {}, "abc", 400, WRONG_DTYPE),
    ("map-float", MAP, {}, "1.5", 400, WRONG_DTYPE),
    ("map-underscore", MAP, {}, "1_0", 400, WRONG_DTYPE),
    (
        "no-map-not-an-integer",
        NO_MAP,
        {"num_languages": None},
        "abc",
        400,
        WRONG_DTYPE,
    ),
]


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize(
    "case_id,name,patch,value,status,expect",
    HTTP_CASES,
    ids=[c[0] for c in HTTP_CASES],
)
def test_http_language_id(
    case_id, name, patch, value, status, expect, route, feed_spy, tmp_path, caplog
):
    client = _client(name, tmp_path / "m", **patch)
    with caplog.at_level(logging.WARNING):
        resp = _post(client, route, {"language_id": value})
    assert resp.status_code == status, resp.text
    no_map_records = [
        r
        for r in caplog.records
        if r.levelno >= logging.WARNING and NO_MAP_WARNING in r.getMessage()
    ]
    if status == 400:
        assert resp.headers["content-type"].startswith("application/json")
        error = resp.json()[ERROR_KEY]
        assert error.startswith(expect), error
        assert "\n" not in error
        assert feed_spy == [], "the request was synthesized"
        return
    assert feed_spy, resp.text
    assert {tuple(x) for x in _lids(feed_spy)} == {(expect,)}
    warns = "no-map" in case_id or "empty-map" in case_id
    warns = warns and "two-languages" not in case_id
    assert len(no_map_records) == (1 if warns else 0), [
        r.getMessage() for r in no_map_records
    ]


@pytest.mark.parametrize("route", ROUTES)
def test_http_empty_language_id_is_not_given(route, feed_spy, tmp_path):
    """``?language_id=`` with no value is not given, as ``?language=``
    ([language_resolution] empty_code)."""
    client = _client(MAP, tmp_path / "m")
    resp = _post(client, route, {"language_id": ""})
    assert resp.status_code == 200, resp.text
    assert {tuple(x) for x in _lids(feed_spy)} == {(0,)}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("phoneme_type", ["multilingual", "openjtalk"])
@pytest.mark.parametrize("code", ["xx", "ja-xx"])
def test_http_language_code_no_g2p_reads_without_map_is_400(
    code, phoneme_type, route, feed_spy, tmp_path
):
    """[language_resolution] no_map_unknown_text_code over HTTP: 400 with
    the one line, nothing synthesized."""
    client = _client(NO_MAP, tmp_path / "m", phoneme_type=phoneme_type)
    resp = _post(client, route, {"language": code})
    assert resp.status_code == 400, resp.text
    error = resp.json()[ERROR_KEY]
    assert error.startswith(UNKNOWN_CODE), error
    assert "'xx'" in error
    assert feed_spy == []


@pytest.mark.parametrize("route", ROUTES)
def test_http_language_code_g2p_reads_without_map_warns(
    route, feed_spy, tmp_path, caplog
):
    client = _client(NO_MAP, tmp_path / "m")
    with caplog.at_level(logging.WARNING):
        resp = _post(client, route, {"language": "en"})
    assert resp.status_code == 200, resp.text
    records = [r for r in caplog.records if NO_MAP_WARNING in r.getMessage()]
    assert len(records) == 1, [r.getMessage() for r in records]
    assert {tuple(x) for x in _lids(feed_spy)} == {(0,)}


def test_http_language_id_without_map_warns_once_per_server(feed_spy, tmp_path, caplog):
    client = _client(NO_MAP, tmp_path / "m", num_languages=None)
    with caplog.at_level(logging.WARNING):
        for value in ("1", "5", "2"):
            assert _post(client, "root", {"language_id": value}).status_code == 200
    records = [r for r in caplog.records if NO_MAP_WARNING in r.getMessage()]
    assert len(records) == 1, [r.getMessage() for r in records]
    assert {tuple(x) for x in _lids(feed_spy)} == {(0,)}


# ---------------------------------------------------------------------------
# Library: PiperVoice / PiperPlus
# ---------------------------------------------------------------------------


def _voice(name: str, work: Path, **patch):
    from piper_plus.voice import PiperVoice

    model, config = _model(name, work, **patch)
    voice = PiperVoice.load(model, config_path=config)
    voice.phonemize = lambda text, language_id=None, **kw: PHONEMES
    return voice


def _synthesize(voice, **kwargs) -> None:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize("abc", wav_file, **kwargs)


def _no_map_records(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING and NO_MAP_WARNING in r.getMessage()
    ]


def test_piper_voice_code_without_map_warns_once_per_voice(feed_spy, tmp_path, caplog):
    voice = _voice(NO_MAP, tmp_path / "m")
    with caplog.at_level(logging.WARNING):
        _synthesize(voice, language="en")
        _synthesize(voice, language="es")
    records = _no_map_records(caplog)
    assert len(records) == 1, records
    assert "'en'" in records[0]
    assert {tuple(x) for x in _lids(feed_spy)} == {(0,)}


def test_piper_voice_code_with_map_does_not_warn(feed_spy, tmp_path, caplog):
    voice = _voice(MAP, tmp_path / "m")
    with caplog.at_level(logging.WARNING):
        _synthesize(voice, language="en")
    assert _no_map_records(caplog) == []
    assert {tuple(x) for x in _lids(feed_spy)} == {(1,)}


def test_piper_plus_code_without_map_warns_once(tmp_path, caplog):
    from piper_plus.api.api import PiperPlus

    model, config = _model(NO_MAP, tmp_path / "m")
    tts = PiperPlus(str(model), config=str(config), download=False)
    with caplog.at_level(logging.WARNING):
        tts.synthesize("abc", language="en")
        tts.synthesize("abc", language="en")
    records = _no_map_records(caplog)
    assert len(records) == 1, records


@pytest.mark.parametrize("name", [NO_MAP, MAP])
@pytest.mark.parametrize(
    "call", ["synthesize", "synthesize_with_language", "phonemize", "stream"]
)
def test_piper_voice_negative_language_id_is_out_of_range(
    name, call, feed_spy, tmp_path
):
    from unittest.mock import MagicMock

    voice = _voice(name, tmp_path / "m")
    wav_file = MagicMock()
    with pytest.raises(ValueError, match=r"^piper-plus: language_id: out-of-range"):
        if call == "synthesize":
            voice.synthesize("abc", wav_file, language_id=-1)
        elif call == "synthesize_with_language":
            voice.synthesize("abc", wav_file, language_id=-1, language="en")
        elif call == "phonemize":
            type(voice).phonemize(voice, "abc", language_id=-1)
        else:
            list(voice.synthesize_stream_raw("abc", language_id=-1))
    assert feed_spy == []
    # Refused at the entry: the WAV was not started.
    assert wav_file.method_calls == []


# ---------------------------------------------------------------------------
# speaker_embedding_mask (fill_declared_inputs, as piper_train.ort_utils)
# ---------------------------------------------------------------------------


class _FakeSession:
    def __init__(self, names: list[str]):
        self._names = names

    def get_inputs(self):
        from types import SimpleNamespace

        return [
            SimpleNamespace(name=n, shape=[1], type="tensor(int64)")
            for n in self._names
        ]


@pytest.mark.parametrize("embedding", [None, np.ones(4, dtype=np.float32)])
def test_mask_declared_without_speaker_embedding_is_fed_0(embedding):
    from piper_plus.voice import fill_declared_inputs

    feed: dict = {}
    fill_declared_inputs(
        _FakeSession(["input", "speaker_embedding_mask"]),
        feed,
        speaker_embedding=embedding,
    )
    assert "speaker_embedding" not in feed
    assert feed["speaker_embedding_mask"].tolist() == [[0]]
    assert feed["speaker_embedding_mask"].dtype == np.int64


@pytest.mark.parametrize(
    "embedding,mask", [(None, 0), (np.ones(4, dtype=np.float32), 1)]
)
def test_mask_with_speaker_embedding_is_unchanged(embedding, mask):
    from piper_plus.voice import fill_declared_inputs

    feed: dict = {}
    fill_declared_inputs(
        _FakeSession(["input", "speaker_embedding", "speaker_embedding_mask"]),
        feed,
        speaker_embedding=embedding,
        speaker_embedding_dim=4,
    )
    assert feed["speaker_embedding"].shape == (1, 4)
    assert feed["speaker_embedding_mask"].tolist() == [[mask]]


# ---------------------------------------------------------------------------
# no_map_unknown_text_code at the library and the JSONL text lines
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phoneme_type", ["multilingual", "openjtalk"])
@pytest.mark.parametrize("code", ["xx", "ja-xx"])
@pytest.mark.parametrize(
    "call", ["synthesize", "phonemize", "stream", "plus", "plus-stream"]
)
def test_library_code_no_g2p_reads_without_map_is_unknown_code(
    call, code, phoneme_type, feed_spy, tmp_path, caplog
):
    """A text API given a code no G2P reads, for a model without a map: the
    one ``unknown-language-code`` line as a ``ValueError``, before the WAV,
    the G2P and the session; no no_map warning first."""
    from unittest.mock import MagicMock

    from piper_plus.api.api import PiperPlus
    from piper_plus.voice import PiperVoice

    model, config = _model(NO_MAP, tmp_path / "m", phoneme_type=phoneme_type)
    voice = PiperVoice.load(model, config_path=config)
    wav_file = MagicMock()
    with (
        caplog.at_level(logging.WARNING),
        pytest.raises(ValueError, match=rf"^{UNKNOWN_CODE} .*'xx'") as excinfo,
    ):
        if call == "synthesize":
            voice.synthesize("abc", wav_file, language=code)
        elif call == "phonemize":
            voice.phonemize("abc", language=code)
        elif call == "stream":
            list(voice.synthesize_stream_raw("abc", language=code))
        else:
            tts = PiperPlus(str(model), config=str(config), download=False)
            if call == "plus":
                tts.synthesize("abc", language=code)
            else:
                list(tts.synthesize_stream("abc", language=code))
    assert "\n" not in str(excinfo.value)
    assert feed_spy == []
    assert wav_file.method_calls == []
    assert not [r for r in caplog.records if NO_MAP_WARNING in r.getMessage()]


def _jsonl_text_argv(model: Path, config: Path) -> list[str]:
    return [
        "--model",
        str(model),
        "--config",
        str(config),
        "--json-input",
        "--streaming",
    ]


@pytest.mark.parametrize(
    "line,flag",
    [
        ({"text": "abc", "language": "xx"}, None),
        ({"text": "abc", "language": "ja-xx"}, None),
        ({"text": "abc"}, "xx"),
    ],
    ids=["line-code", "line-combination", "language-flag-default"],
)
def test_cli_jsonl_text_line_code_no_g2p_reads_without_map(
    line, flag, feed_spy, monkeypatch, tmp_path, capsysbinary
):
    """A JSONL text line (``--streaming --json-input``) read with a code no
    G2P reads, its own or ``--language``'s: one line ending in ``[JSONL
    line 1]``, exit 1, no PCM, no inference."""
    model, config = _model(NO_MAP, tmp_path / "m")
    argv = _jsonl_text_argv(model, config)
    if flag is not None:
        argv += ["--language", flag]
    status = _run_main(monkeypatch, argv, json.dumps(line) + "\n")
    captured = capsysbinary.readouterr()
    lines = _err_lines(captured)
    assert status == 1, lines
    if flag is not None:
        # --language with --json-input warns at the start (the lines may be
        # phoneme_ids lines, which need no G2P); the text line then stops.
        assert len(lines) == 2 and "language_id_map" in lines[0], lines
    else:
        assert len(lines) == 1, lines
    assert lines[-1].startswith(UNKNOWN_CODE), lines
    assert lines[-1].endswith("[JSONL line 1]"), lines
    assert feed_spy == []
    assert captured.out == b""


def test_cli_jsonl_phoneme_ids_line_code_no_g2p_reads_without_map_warns(
    feed_spy, monkeypatch, tmp_path, capsysbinary
):
    """The same code on a phoneme_ids line needs no G2P: no_map, one warning,
    lid 0 (as the shared case no-map-no-num-languages-code-xx), also with
    ``--language xx`` as the lines' default."""
    model, config = _model(NO_MAP, tmp_path / "m")
    line = {"phoneme_ids": [1, 8, 9, 10, 2], "language": "xx"}
    argv = [*_jsonl_text_argv(model, config), "--language", "xx"]
    status = _run_main(monkeypatch, argv, json.dumps(line) + "\n")
    lines = _err_lines(capsysbinary.readouterr())
    assert status == 0, lines
    assert len(lines) == 1 and "language_id_map" in lines[0], lines
    assert _lids(feed_spy) == [[0]]
