"""``piper_train.infer_onnx --language``: language codes (#1399, #1019).

The rules every runtime follows (Issue #1399 / #1019):

* The five Portuguese codes of ``docs/spec/pt-dialect-contract.toml``
  ``[language_codes]`` (``pt`` / ``pt-BR`` / ``pt-br`` -> BR, ``pt-PT`` /
  ``pt-pt`` -> EU) select the G2P dialect and all use the model's ``"pt"``
  language id.
* A code that the model's ``language_id_map`` does not have stops the CLI
  with a non-zero exit and the available codes.
* A model with no ``language_id_map`` warns once when ``--language`` is given
  and goes on.

The tests run ``infer_onnx.main()`` in-process with the ONNX session mocked,
so the IDs fed to the model are the ones the real G2P and encoder produce.
The expected phonemes are read from the shared fixture
``tests/fixtures/g2p/pt_dialect_parity.json``.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "src" / "python"))

from piper_train import infer_onnx  # noqa: E402


pytestmark = pytest.mark.unit

_FIXTURE = _REPO_ROOT / "tests" / "fixtures" / "g2p" / "pt_dialect_parity.json"
_SIX_LANGS = {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5}
# docs/spec/pt-dialect-contract.toml [language_codes]
_PT_CODES = {"pt": "br", "pt-BR": "br", "pt-br": "br", "pt-PT": "eu", "pt-pt": "eu"}


def _examples() -> list[dict]:
    data = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    return [ex for case in data["test_cases"] for ex in case["examples"]]


def _chars(tokens: list[str]) -> list[str]:
    """The phoneme_id_map characters of G2P tokens (tʃ / dʒ -> their PUA)."""
    from piper_plus_g2p.encode.pua import map_token

    return [ch for token in tokens for ch in map_token(token)]


def _phoneme_id_map() -> dict[str, list[int]]:
    """``^ _ $`` plus every character the fixture's BR and EU phonemes use."""
    chars: list[str] = []
    for ex in _examples():
        for ch in _chars(ex["br"]) + _chars(ex["eu"]):
            if ch not in chars:
                chars.append(ch)
    id_map = {"_": [0], "^": [1], "$": [2]}
    for i, ch in enumerate(chars):
        id_map[ch] = [i + 3]
    return id_map


def _session(input_names: list[str]) -> MagicMock:
    session = MagicMock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    inputs = []
    for name in input_names:
        m = MagicMock()
        m.name = name
        inputs.append(m)
    session.get_inputs.return_value = inputs
    # The CLI reads the outputs by name (docs/spec/onnx-io-signature.toml
    # [runtime_feed]), so the graph's output names are declared too.
    outputs = []
    for name in ("output", "durations"):
        m = MagicMock()
        m.name = name
        outputs.append(m)
    session.get_outputs.return_value = outputs
    session.run.return_value = [
        np.zeros((1, 1, 4096), dtype=np.float32),
        np.ones((1, 8), dtype=np.float32),
    ]
    return session


def _write_config(model_path: Path, language_id_map: dict[str, int] | None) -> None:
    config: dict = {
        "audio": {"sample_rate": 22050, "hop_size": 256},
        "phoneme_type": "multilingual",
        "phoneme_id_map": _phoneme_id_map(),
        "num_speakers": 1,
    }
    if language_id_map is not None:
        config["language_id_map"] = language_id_map
        config["num_languages"] = len(language_id_map)
    (model_path.parent / (model_path.name + ".json")).write_text(
        json.dumps(config, ensure_ascii=False), encoding="utf-8"
    )


def _run_main(
    tmp_path: Path,
    text: str,
    language: str | None,
    *,
    language_id_map: dict[str, int] | None = _SIX_LANGS,
    input_names: tuple[str, ...] = ("input", "input_lengths", "scales", "lid"),
) -> MagicMock:
    tmp_path.mkdir(parents=True, exist_ok=True)
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"\x00")
    _write_config(model_path, language_id_map)
    argv = [
        "piper_train.infer_onnx",
        "--model",
        str(model_path),
        "--output-dir",
        str(tmp_path / "out"),
        "--text",
        text,
    ]
    if language is not None:
        argv += ["--language", language]
    session = _session(list(input_names))
    with (
        patch.object(infer_onnx, "create_session_with_cache", return_value=session),
        patch.object(infer_onnx, "warmup_onnx_session"),
        patch.object(sys, "argv", argv),
    ):
        infer_onnx.main()
    return session


def _feeds(session: MagicMock) -> dict:
    assert session.run.called, "session.run was never called"
    args, kwargs = session.run.call_args
    return args[1] if len(args) > 1 else kwargs["input_feed"]


def _fed_chars(feeds: dict) -> list[str]:
    """The phoneme characters fed to the model, without BOS / PAD / EOS."""
    by_id = {ids[0]: ch for ch, ids in _phoneme_id_map().items()}
    return [
        by_id[i] for i in feeds["input"][0].tolist() if by_id[i] not in ("^", "_", "$")
    ]


# ---------------------------------------------------------------------------
# pt dialect codes: G2P dialect and the model's "pt" language id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", sorted(_PT_CODES))
def test_pt_codes_read_the_fixture_dialect_with_the_pt_language_id(tmp_path, code):
    dialect = _PT_CODES[code]
    examples = _examples()
    assert examples, "fixture has no examples"
    for i, ex in enumerate(examples):
        session = _run_main(tmp_path / str(i), ex["word"], code)
        feeds = _feeds(session)
        assert feeds["lid"].tolist() == [_SIX_LANGS["pt"]], (code, ex["word"])
        assert _fed_chars(feeds) == _chars(ex[dialect]), (code, ex["word"])


# ---------------------------------------------------------------------------
# Codes the model does not have
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("language_id_map", "value"),
    [
        ({"es": 0}, "fr"),
        ({"es": 0}, "7"),
        ({"es": 0, "fr": 1}, "pt-PT"),
        (_SIX_LANGS, "PT-pt"),  # only the five contract spellings
        (_SIX_LANGS, "pt-AO"),
        (_SIX_LANGS, "ja-ko"),  # a combination with a code the map lacks
    ],
)
def test_code_not_in_language_id_map_exits_non_zero(
    tmp_path, capsys, language_id_map, value
):
    with pytest.raises(SystemExit) as excinfo:
        _run_main(tmp_path, "hola", value, language_id_map=language_id_map)
    assert excinfo.value.code not in (0, None)
    err = capsys.readouterr().err
    assert repr(value) in err
    available = ", ".join(sorted(language_id_map, key=language_id_map.__getitem__))
    assert f"available: {available}" in err


def test_unknown_code_errors_even_when_the_model_has_no_lid_input(tmp_path, capsys):
    """The config's map decides, whether or not the graph takes ``lid``."""
    with pytest.raises(SystemExit) as excinfo:
        _run_main(
            tmp_path,
            "hola",
            "fr",
            language_id_map={"es": 0},
            input_names=("input", "input_lengths", "scales"),
        )
    assert excinfo.value.code not in (0, None)
    assert "available: es" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Models with no language_id_map
# ---------------------------------------------------------------------------


def _no_map_warnings(caplog) -> list[str]:
    return [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING and "language_id_map" in r.getMessage()
    ]


def test_explicit_language_without_map_warns_once_and_synthesizes(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    ex = _examples()[0]
    session = _run_main(
        tmp_path,
        ex["word"],
        "pt-PT",
        language_id_map=None,
        input_names=("input", "input_lengths", "scales"),
    )
    feeds = _feeds(session)
    assert "lid" not in feeds
    # The G2P still reads the text with the requested dialect.
    assert _fed_chars(feeds) == _chars(ex["eu"])
    warnings = _no_map_warnings(caplog)
    assert len(warnings) == 1, warnings
    assert "'pt-PT'" in warnings[0]


def test_no_language_without_map_does_not_warn(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    with patch.object(
        infer_onnx,
        "text_to_phoneme_ids_and_prosody",
        return_value=([1, 3, 2], [None, None, None]),
    ):
        session = _run_main(
            tmp_path,
            "x",
            None,
            language_id_map=None,
            input_names=("input", "input_lengths", "scales"),
        )
    assert session.run.called
    assert _no_map_warnings(caplog) == []


# ---------------------------------------------------------------------------
# Unchanged: codes in the map and multilingual combinations
# ---------------------------------------------------------------------------


def test_code_in_map_uses_its_id(tmp_path):
    session = _run_main(tmp_path, "noite", "es")
    assert _feeds(session)["lid"].tolist() == [_SIX_LANGS["es"]]


def test_combination_detects_the_language_from_the_text(tmp_path):
    session = _run_main(tmp_path, "noite", "ja-en-zh-es-fr-pt")
    expected = infer_onnx._detect_dominant_language("noite", _SIX_LANGS)
    assert _feeds(session)["lid"].tolist() == [expected]


# ---------------------------------------------------------------------------
# resolve_language_id (shared with docker/python-inference and docker/webui)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", sorted(_PT_CODES))
def test_resolve_language_id_maps_pt_codes_to_pt(code):
    assert infer_onnx.resolve_language_id(code, _SIX_LANGS) == 5


def test_resolve_language_id_without_map_is_none():
    assert infer_onnx.resolve_language_id("es", None) is None
    assert infer_onnx.resolve_language_id("es", {}) is None


def test_resolve_language_id_combination_is_none():
    assert infer_onnx.resolve_language_id("ja-en", _SIX_LANGS) is None


def test_resolve_language_id_unknown_raises_value_error():
    with pytest.raises(ValueError, match=r"'ko'.*available: ja, en, zh, es, fr, pt"):
        infer_onnx.resolve_language_id("ko", _SIX_LANGS)


# ---------------------------------------------------------------------------
# Rule 8: an empty code is no code
# ---------------------------------------------------------------------------


def test_resolve_language_id_empty_code_is_none():
    assert infer_onnx.resolve_language_id("", _SIX_LANGS) is None
    assert infer_onnx.resolve_language_id("", None) is None


@pytest.mark.parametrize("language_id_map", [_SIX_LANGS, None])
def test_empty_language_is_the_default(tmp_path, caplog, language_id_map):
    """``--language ""`` reads the text as without ``--language``: no error,
    no warning, the default ``ja`` G2P and id."""
    caplog.set_level(logging.WARNING)
    seen: dict = {}

    def _encode(text, phoneme_id_map, **kwargs):
        seen.update(kwargs)
        return [1, 3, 2], [None, None, None]

    with patch.object(infer_onnx, "text_to_phoneme_ids_and_prosody", _encode):
        session = _run_main(tmp_path, "x", "", language_id_map=language_id_map)
    assert seen["language"] == "ja"
    if language_id_map is not None:
        assert _feeds(session)["lid"].tolist() == [language_id_map["ja"]]
    assert _no_map_warnings(caplog) == []


# ---------------------------------------------------------------------------
# Rule 9: combinations name each language; a pt dialect code is one language
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "codes"),
    [
        ("ja", ["ja"]),
        ("pt-PT", ["pt-PT"]),
        ("ja-en", ["ja", "en"]),
        ("ja-pt-PT", ["ja", "pt-PT"]),
        ("pt-br-ja", ["pt-br", "ja"]),
        ("ja-pt-pt-en", ["ja", "pt-pt", "en"]),
        ("es-pt", ["es", "pt"]),
    ],
)
def test_split_language_codes(value, codes):
    assert infer_onnx.split_language_codes(value) == codes


@pytest.mark.parametrize("value", ["ja-pt-PT", "ja-pt-BR", "pt-pt-en", "ja-pt-br"])
def test_resolve_language_id_combination_with_a_pt_dialect_is_none(value):
    assert infer_onnx.resolve_language_id(value, _SIX_LANGS) is None


@pytest.mark.parametrize(
    ("language_id_map", "value", "missing"),
    [
        ({"ja": 0, "en": 1}, "ja-pt-PT", "pt-PT"),
        ({"ja": 0, "pt": 1}, "ja-pt-PT-ko", "ko"),
        (_SIX_LANGS, "ja-PT", "PT"),
    ],
)
def test_combination_with_a_code_not_in_the_map_exits_non_zero(
    tmp_path, capsys, language_id_map, value, missing
):
    with pytest.raises(SystemExit) as excinfo:
        _run_main(tmp_path, "hola", value, language_id_map=language_id_map)
    assert excinfo.value.code not in (0, None)
    err = capsys.readouterr().err
    assert repr(value) in err
    assert repr(missing) in err
    available = ", ".join(sorted(language_id_map, key=language_id_map.__getitem__))
    assert f"available: {available}" in err


@pytest.mark.parametrize(("value", "dialect"), [("ja-pt-PT", "eu"), ("ja-pt-BR", "br")])
def test_combination_with_a_pt_dialect_reads_the_dialect(tmp_path, value, dialect):
    """``ja-pt-PT`` is ja and pt-PT: Latin-script words read with the EU rules."""
    examples = _examples()
    for i, ex in enumerate(examples):
        session = _run_main(tmp_path / str(i), ex["word"], value)
        feeds = _feeds(session)
        assert _fed_chars(feeds) == _chars(ex[dialect]), (value, ex["word"])
        expected = infer_onnx._detect_dominant_language(ex["word"], _SIX_LANGS)
        assert feeds["lid"].tolist() == [expected]


# ---------------------------------------------------------------------------
# JSONL input: a line's language (code) and language_id (Issue #1019 rule 5)
# ---------------------------------------------------------------------------


def _run_jsonl(
    tmp_path: Path,
    lines: list[dict],
    *,
    language_id_map: dict[str, int] | None = _SIX_LANGS,
    input_names: tuple[str, ...] = ("input", "input_lengths", "scales", "lid"),
    write_config: bool = True,
) -> MagicMock:
    import io

    tmp_path.mkdir(parents=True, exist_ok=True)
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"\x00")
    if write_config:
        _write_config(model_path, language_id_map)
    argv = [
        "piper_train.infer_onnx",
        "--model",
        str(model_path),
        "--output-dir",
        str(tmp_path / "out"),
    ]
    stdin = io.StringIO("".join(json.dumps(line) + "\n" for line in lines))
    session = _session(list(input_names))
    with (
        patch.object(infer_onnx, "create_session_with_cache", return_value=session),
        patch.object(infer_onnx, "warmup_onnx_session"),
        patch.object(sys, "argv", argv),
        patch.object(sys, "stdin", stdin),
    ):
        infer_onnx.main()
    return session


def _lids(session: MagicMock) -> list[list[int]]:
    feeds = [
        (args[1] if len(args) > 1 else kwargs["input_feed"])
        for args, kwargs in session.run.call_args_list
    ]
    return [feed["lid"].tolist() for feed in feeds]


_IDS = [1, 3, 2]


def test_jsonl_line_language_code_selects_its_id(tmp_path):
    session = _run_jsonl(
        tmp_path,
        [
            {"phoneme_ids": _IDS, "language": "es"},
            {"phoneme_ids": _IDS, "language": "pt-PT"},
            {"phoneme_ids": _IDS, "language": "pt-br"},
            {"phoneme_ids": _IDS, "language_id": 4},
            {"phoneme_ids": _IDS},
        ],
    )
    assert _lids(session) == [[3], [5], [5], [4], [0]]


def test_jsonl_line_empty_language_is_the_default(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    session = _run_jsonl(tmp_path, [{"phoneme_ids": _IDS, "language": ""}])
    assert _lids(session) == [[0]]
    assert _no_map_warnings(caplog) == []


@pytest.mark.parametrize(
    ("line", "needle"),
    [
        ({"language": "ko"}, "'ko'"),
        ({"language": "PT-pt"}, "'PT-pt'"),
        ({"language": "ja-en"}, "'ja-en'"),  # one line, one language
        ({"language_id": 9}, "language_id 9"),
    ],
)
def test_jsonl_line_not_in_the_map_stops_before_synthesis(
    tmp_path, capsys, line, needle
):
    lines = [{"phoneme_ids": _IDS}, {"phoneme_ids": _IDS, **line}]
    with pytest.raises(SystemExit) as excinfo:
        _run_jsonl(tmp_path, lines)
    message = str(excinfo.value.code) + capsys.readouterr().err
    assert excinfo.value.code not in (0, None)
    assert needle in message
    assert "line 2" in message
    assert "available: ja, en, zh, es, fr, pt" in message


@pytest.mark.parametrize(
    ("value", "code"),
    [(-1, "out-of-range"), ("3", "wrong-dtype"), (True, "wrong-dtype")],
)
def test_jsonl_language_id_that_is_not_an_id_is_refused_before_the_map(
    tmp_path, value, code
):
    """A language_id that is not a JSON integer >= 0 gets the
    [runtime_feed.jsonl_ids] code (docs/spec/onnx-io-signature.toml), not
    "not in the map", also for a model with a language_id_map."""
    lines = [{"phoneme_ids": _IDS}, {"phoneme_ids": _IDS, "language_id": value}]
    with pytest.raises(SystemExit) as excinfo:
        _run_jsonl(tmp_path, lines)
    message = str(excinfo.value.code)
    assert message.startswith(f"piper-plus: language_id: {code}"), message
    assert "[JSONL line 2]" in message
    assert "\n" not in message


def test_jsonl_null_language_id_is_not_given_with_a_map(tmp_path):
    """``"language_id": null`` is "not given" ([runtime_feed.jsonl_ids]): the
    line's ``language`` (or the default id 0) is used, not an error."""
    session = _run_jsonl(
        tmp_path,
        [
            {"phoneme_ids": _IDS, "language_id": None},
            {"phoneme_ids": _IDS, "language_id": None, "language": "es"},
        ],
    )
    assert _lids(session) == [[0], [3]]


def test_jsonl_line_not_in_the_map_runs_nothing(tmp_path):
    import io

    session = _session(["input", "input_lengths", "scales", "lid"])
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(b"\x00")
    _write_config(model_path, _SIX_LANGS)
    lines = [
        {"phoneme_ids": _IDS, "language": "es"},
        {"phoneme_ids": _IDS, "language": "ko"},
    ]
    argv = ["infer_onnx", "--model", str(model_path), "--output-dir", str(tmp_path)]
    stdin = io.StringIO("".join(json.dumps(line) + "\n" for line in lines))
    with (
        patch.object(infer_onnx, "create_session_with_cache", return_value=session),
        patch.object(infer_onnx, "warmup_onnx_session"),
        patch.object(sys, "argv", argv),
        patch.object(sys, "stdin", stdin),
        pytest.raises(SystemExit),
    ):
        infer_onnx.main()
    assert not session.run.called


def test_jsonl_line_language_without_map_warns_once(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    session = _run_jsonl(
        tmp_path,
        [
            {"phoneme_ids": _IDS, "language": "es"},
            {"phoneme_ids": _IDS, "language": "fr"},
        ],
        language_id_map=None,
        input_names=("input", "input_lengths", "scales"),
    )
    assert session.run.call_count == 2
    warnings = _no_map_warnings(caplog)
    assert len(warnings) == 1, warnings
    assert "'es'" in warnings[0]


def test_jsonl_line_language_without_config_stops(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        _run_jsonl(
            tmp_path, [{"phoneme_ids": _IDS, "language": "es"}], write_config=False
        )
    assert excinfo.value.code not in (0, None)
    assert "config" in str(excinfo.value.code) + capsys.readouterr().err


def test_jsonl_numeric_language_id_without_config_passes_through(tmp_path):
    """As before: no config to check the id against, so it goes to the model."""
    session = _run_jsonl(
        tmp_path, [{"phoneme_ids": _IDS, "language_id": 7}], write_config=False
    )
    assert _lids(session) == [[7]]
