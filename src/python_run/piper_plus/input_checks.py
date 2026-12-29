"""Checks that refuse an invalid inference input before the session runs.

Spec: ``docs/spec/inference-input-contract.toml`` (``[speaker_id]``,
``[speaker_embedding.error_codes]``, ``[phoneme_ids.jsonl]``, ``[jsonl]``,
``[config_file]``) and ``docs/spec/onnx-io-signature.toml``
(``[runtime_feed.jsonl_ids]``, ``[runtime_feed.jsonl_speaker_embedding]``).
Every error is a ``ValueError`` whose message is one line
``piper-plus: <field>: <code> (<details>)``; the CLI prints it and exits 1,
the HTTP server answers it, the library raises it.

The training-side twins live in ``piper_train.ort_utils`` /
``piper_train.infer_onnx`` (the canonical of the shared fixture
``tests/fixtures/onnx_io_kinds/invalid_input_cases.json``); the two packages
do not depend on each other, so the rules are written out here.
"""

from __future__ import annotations

import json
import numbers
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np


# The largest id an int64 sid / lid / input tensor holds.
INT64_MAX = 2**63 - 1
INT64_MIN = -(2**63)

SPEAKER_ID_ERROR_PREFIX = "piper-plus: speaker_id: "
LANGUAGE_ID_ERROR_PREFIX = "piper-plus: language_id: "
SPEAKER_EMBEDDING_WRONG_DTYPE_ERROR = "piper-plus: speaker_embedding: wrong-dtype"
PHONEME_IDS_ERROR_PREFIX = "piper-plus: phoneme_ids: "
JSONL_ERROR_PREFIX = "piper-plus: jsonl: "
CONFIG_ERROR_PREFIX = "piper-plus: config: "
MODEL_ERROR_PREFIX = "piper-plus: model: "
UNKNOWN_LANGUAGE_CODE_ERROR = f"{LANGUAGE_ID_ERROR_PREFIX}unknown-language-code"
LANGUAGE_ID_OUT_OF_RANGE_ERROR = f"{LANGUAGE_ID_ERROR_PREFIX}out-of-range"


def is_json_int(value: Any) -> bool:
    """Whether *value* is an integer as JSON decodes one (not a bool)."""
    return isinstance(value, int) and not isinstance(value, bool)


def short_repr(value: Any, limit: int = 40) -> str:
    """``repr(value)`` cut to *limit* characters for a one-line error."""
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def json_type_name(value: Any) -> str:
    """The JSON name of a decoded value's type (``null`` for ``None``)."""
    return "null" if value is None else type(value).__name__


def check_speaker_id(speaker_id: Any, num_speakers: Any = None) -> int:
    """*speaker_id* as an int, refused before any inference.

    * Not an integer (a bool, a string, a float) raises
      ``piper-plus: speaker_id: wrong-dtype``.
    * A negative id, one past int64, or (when *num_speakers* is an integer
      > 1) one ``>= num_speakers`` raises ``piper-plus: speaker_id:
      out-of-range``. *num_speakers* 1 or ``None`` sets no upper bound: a
      single-speaker config whose graph declares ``sid`` still takes the
      caller's id (``inference-input-contract.toml`` ``[speaker_id]``).
    """
    if isinstance(speaker_id, bool | np.bool_) or not isinstance(
        speaker_id, numbers.Integral
    ):
        raise ValueError(
            f"{SPEAKER_ID_ERROR_PREFIX}wrong-dtype (got "
            f"{type(speaker_id).__name__} {short_repr(speaker_id)}; expected an "
            "integer >= 0)"
        )
    value = int(speaker_id)
    if value < 0:
        raise ValueError(
            f"{SPEAKER_ID_ERROR_PREFIX}out-of-range (got {value}; must be >= 0)"
        )
    if value > INT64_MAX:
        raise ValueError(
            f"{SPEAKER_ID_ERROR_PREFIX}out-of-range (got {value}; must be "
            f"<= {INT64_MAX})"
        )
    if is_json_int(num_speakers) and num_speakers > 1 and value >= num_speakers:
        raise ValueError(
            f"{SPEAKER_ID_ERROR_PREFIX}out-of-range (got {value}; the model has "
            f"{num_speakers} speakers, ids 0..{num_speakers - 1})"
        )
    return value


def check_language_id(language_id: Any) -> int:
    """*language_id* as an int: a negative id or one past int64 raises
    ``piper-plus: language_id: out-of-range`` (onnxruntime's Gather would
    read a negative id from the end of the language table)."""
    if isinstance(language_id, bool | np.bool_) or not isinstance(
        language_id, numbers.Integral
    ):
        raise ValueError(
            f"{LANGUAGE_ID_ERROR_PREFIX}wrong-dtype (got "
            f"{type(language_id).__name__} {short_repr(language_id)}; expected an "
            "integer >= 0)"
        )
    value = int(language_id)
    if value < 0 or value > INT64_MAX:
        bound = "must be >= 0" if value < 0 else f"must be <= {INT64_MAX}"
        raise ValueError(f"{LANGUAGE_ID_OUT_OF_RANGE_ERROR} (got {value}; {bound})")
    return value


def _embedding_wrong_dtype(reason: str) -> ValueError:
    return ValueError(f"{SPEAKER_EMBEDDING_WRONG_DTYPE_ERROR} ({reason})")


def parse_speaker_embedding_values(value: Any) -> np.ndarray:
    """A caller's speaker embedding as a flat float32 array, checked for type.

    Accepted: a list / tuple of finite numbers (not bool; a JSON array of
    JSON numbers), or a numpy array of an integer / float dtype with finite
    values (flattened). Anything else raises ``ValueError``
    ``piper-plus: speaker_embedding: wrong-dtype``: a value that is not an
    array (``"abc"``, ``123``, ``{}``), an element that is not a number
    (``"0.5"``, ``true``, ``null``, a nested array), a value that is not
    finite as float32 (NaN, ``1e400``). The width is not checked here: an
    empty array passes and is ``wrong-dim`` against the model's width.
    """
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iuf":
            raise _embedding_wrong_dtype(f"an array of {value.dtype}, expected numbers")
        with np.errstate(over="ignore"):
            array = value.astype(np.float32).reshape(-1)
    elif isinstance(value, list | tuple):
        for index, element in enumerate(value):
            if isinstance(element, bool | np.bool_) or not isinstance(
                element, numbers.Real
            ):
                raise _embedding_wrong_dtype(
                    f"element {index} is {json_type_name(element)} "
                    f"{short_repr(element)}, expected a number"
                )
        try:
            array = np.array([float(e) for e in value], dtype=np.float64)
        except OverflowError:
            array = np.array([np.inf])
        with np.errstate(over="ignore"):
            array = array.astype(np.float32)
    else:
        raise _embedding_wrong_dtype(
            f"got {json_type_name(value)}, expected an array of numbers"
        )
    finite = np.isfinite(array)
    if not finite.all():
        index = int(np.argmin(finite))
        raise _embedding_wrong_dtype(f"element {index} is not a finite float32 number")
    return array


def parse_jsonl_speaker_embedding(entry: Mapping[str, Any]) -> np.ndarray | None:
    """A JSONL line's ``speaker_embedding``, checked for type.

    ``null`` or a missing key is "not given" (``None``). Anything else must
    be a flat array of finite JSON numbers (not bool), else
    ``piper-plus: speaker_embedding: wrong-dtype``. Checked whether or not
    the model declares the input; the width is checked against the model
    afterwards (an empty array is ``wrong-dim`` there).
    """
    value = entry.get("speaker_embedding")
    if value is None:
        return None
    return parse_speaker_embedding_values(value)


def config_num_speakers(config: Mapping[str, Any] | None) -> int | None:
    """config.json's ``num_speakers`` when it is a JSON integer, else ``None``."""
    if not isinstance(config, Mapping):
        return None
    value = config.get("num_speakers")
    return value if is_json_int(value) else None


def config_num_symbols(config: Mapping[str, Any] | None) -> int | None:
    """How many phoneme ids the model has, from config.json, else ``None``.

    ``num_symbols`` when it is a positive JSON integer; without it, the
    largest id in ``phoneme_id_map`` plus one. ``None`` when neither gives a
    number: only a negative id is refused then.
    """
    if not isinstance(config, Mapping):
        return None
    value = config.get("num_symbols")
    if is_json_int(value) and value > 0:
        return value
    id_map = config.get("phoneme_id_map")
    if not isinstance(id_map, Mapping):
        return None
    ids = [
        i
        for v in id_map.values()
        for i in (v if isinstance(v, list) else [v])
        if is_json_int(i)
    ]
    return max(ids) + 1 if ids else None


def parse_jsonl_phoneme_ids(
    entry: Mapping[str, Any], num_symbols: int | None = None
) -> list[int]:
    """A JSONL line's ``phoneme_ids``: an array of JSON integers.

    Each error is a ``ValueError`` starting with ``piper-plus: phoneme_ids:``:

    * ``missing``: no ``phoneme_ids`` key, or ``null``;
    * ``wrong-dtype``: a value that is not an array or an element that is
      not a JSON integer (a float is never truncated to an id);
    * ``empty``: ``[]``;
    * ``out-of-range``: an element outside int64, a negative id, or (when
      *num_symbols* is given, :func:`config_num_symbols`) an id
      ``>= num_symbols``.
    """
    value = entry.get("phoneme_ids")
    if value is None:
        raise ValueError(
            f"{PHONEME_IDS_ERROR_PREFIX}missing (the line has no phoneme_ids; "
            "expected an array of JSON integers)"
        )
    if not isinstance(value, list):
        raise ValueError(
            f"{PHONEME_IDS_ERROR_PREFIX}wrong-dtype (got {json_type_name(value)} "
            f"{short_repr(value)}; expected an array of JSON integers)"
        )
    if not value:
        raise ValueError(
            f"{PHONEME_IDS_ERROR_PREFIX}empty (the line has no phoneme ids; "
            "expected at least one)"
        )
    for index, element in enumerate(value):
        if not is_json_int(element):
            raise ValueError(
                f"{PHONEME_IDS_ERROR_PREFIX}wrong-dtype (element {index} is "
                f"{json_type_name(element)} {short_repr(element)}; expected a "
                "JSON integer)"
            )
        if not INT64_MIN <= element <= INT64_MAX:
            raise ValueError(
                f"{PHONEME_IDS_ERROR_PREFIX}out-of-range (element {index} is "
                f"{element}; must be within int64)"
            )
    for index, element in enumerate(value):
        if element < 0:
            raise ValueError(
                f"{PHONEME_IDS_ERROR_PREFIX}out-of-range (element {index} is "
                f"{element}; must be >= 0)"
            )
        if num_symbols is not None and element >= num_symbols:
            raise ValueError(
                f"{PHONEME_IDS_ERROR_PREFIX}out-of-range (element {index} is "
                f"{element}; the model has {num_symbols} symbols, ids "
                f"0..{num_symbols - 1})"
            )
    return value


def parse_jsonl_line(line: str, where: str) -> dict:
    """One non-blank JSONL line as a dict.

    ``piper-plus: jsonl: invalid-json (<reason>) [<where>]`` for a line that
    is not JSON, ``piper-plus: jsonl: wrong-dtype (the line is <type>,
    expected an object) [<where>]`` for one that is JSON but not an object.
    """
    try:
        entry = json.loads(line)
    except json.JSONDecodeError as e:
        raise ValueError(f"{JSONL_ERROR_PREFIX}invalid-json ({e}) [{where}]") from None
    if not isinstance(entry, dict):
        raise ValueError(
            f"{JSONL_ERROR_PREFIX}wrong-dtype (the line is {json_type_name(entry)}, "
            f"expected an object) [{where}]"
        )
    return entry


def jsonl_where(line_number: int) -> str:
    """The ``JSONL line N`` of an error (``inference-input-contract.toml``
    ``[jsonl]`` line_suffix)."""
    return f"JSONL line {line_number}"


def iter_jsonl_lines(stream: Iterable[Any]) -> Iterator[tuple[int, str]]:
    """``(line_number, line)`` for each non-blank line of a JSONL stream.

    ``line_number`` is the physical line, counted from 1 with blank lines
    included. *stream* yields ``bytes`` (pass ``sys.stdin.buffer``, so a line
    that is not UTF-8 is named) or ``str``; a text stream that cannot decode
    its bytes names the line after the last one read. Bytes that are not
    UTF-8 raise ``piper-plus: jsonl: invalid-utf8 (<reason>) [JSONL line N]``.
    The line is returned stripped and still to be parsed
    (:func:`parse_jsonl_line`).
    """
    line_number = 0
    lines = iter(stream)
    while True:
        try:
            raw = next(lines)
        except StopIteration:
            return
        except UnicodeDecodeError as e:
            raise ValueError(
                f"{JSONL_ERROR_PREFIX}invalid-utf8 ({e}) "
                f"[{jsonl_where(line_number + 1)}]"
            ) from None
        line_number += 1
        if isinstance(raw, bytes):
            try:
                raw = raw.decode("utf-8")
            except UnicodeDecodeError as e:
                raise ValueError(
                    f"{JSONL_ERROR_PREFIX}invalid-utf8 ({e}) "
                    f"[{jsonl_where(line_number)}]"
                ) from None
        line = raw.strip()
        if line:
            yield line_number, line


def missing_config_error(path: Any, reason: str) -> ValueError:
    """``piper-plus: config: missing (<path>: <reason>)``."""
    return ValueError(f"{CONFIG_ERROR_PREFIX}missing ({path}: {reason})")


# docs/spec/inference-input-contract.toml [config_file.wrong_dtype]: the
# largest integer a checked key holds (the C# runtime reads them as Int32).
CONFIG_INT_MAX = 2**31 - 1
_CONFIG_SCALE_KEYS = ("noise_scale", "length_scale", "noise_w", "noise_scale_w")


def config_json_type(value: Any) -> str:
    """The JSON type name of a parsed value, as the wrong-dtype line says it:
    ``null`` / ``boolean`` / ``integer`` (a number written without a fraction
    or an exponent) / ``number`` (any other number) / ``string`` / ``array``
    / ``object``."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    return "object"


def _config_map_key_path(parent: str, key: str) -> str:
    """``parent["key"]``: the map key as a JSON string (``"`` / ``\\`` and the
    control characters escaped, everything else as is)."""
    return f"{parent}[{json.dumps(key, ensure_ascii=False)}]"


def _config_wrong_dtype(keypath: str, value: Any, expected: str) -> ValueError:
    return ValueError(
        f"{CONFIG_ERROR_PREFIX}wrong-dtype ({keypath} is {config_json_type(value)}, "
        f"expected {expected})"
    )


def _check_config_int(keypath: str, value: Any, minimum: int | None) -> None:
    """An integer in ``[minimum, CONFIG_INT_MAX]`` (no lower bound for
    ``None``); a bool or a number with a fraction / exponent is wrong-dtype."""
    if not is_json_int(value):
        raise _config_wrong_dtype(keypath, value, "integer")
    if value > CONFIG_INT_MAX or (minimum is not None and value < minimum):
        expected = (
            f"at most {CONFIG_INT_MAX}"
            if minimum is None
            else f"{minimum} to {CONFIG_INT_MAX}"
        )
        raise ValueError(
            f"{CONFIG_ERROR_PREFIX}out-of-range ({keypath} is {value}, expected "
            f"{expected})"
        )


def _check_config_object(keypath: str, value: Any) -> bool:
    """``True`` for an object, ``False`` for null (the key is absent),
    wrong-dtype for anything else."""
    if value is None:
        return False
    if not isinstance(value, dict):
        raise _config_wrong_dtype(keypath, value, "object")
    return True


def check_config_dtypes(config: Mapping[str, Any]) -> None:
    """Refuse a config.json value of the wrong JSON type (B-7).

    docs/spec/inference-input-contract.toml ``[config_file.wrong_dtype]``,
    the rules of the training-side ``piper_train.ort_utils.
    check_config_dtypes``: the keys any runtime synthesizes with are checked
    in this order, and the first wrong one raises ``ValueError``
    ``piper-plus: config: wrong-dtype (<keypath> is <type>, expected <type>)``
    (an integer outside its range: ``piper-plus: config: out-of-range
    (<keypath> is <value>, expected <range>)``):

    * ``audio``: an object; ``audio.sample_rate`` an integer >= 1,
      ``audio.hop_size`` an integer (0 and below fall back to 256,
      :func:`piper_plus.config.resolve_hop_size`);
    * ``inference``: an object; ``noise_scale`` / ``length_scale`` /
      ``noise_w`` / ``noise_scale_w`` numbers (an integer is a number);
    * ``num_speakers`` / ``num_languages`` / ``num_symbols``: integers >= 0;
    * ``speaker_id_map`` / ``language_id_map``: objects of integers >= 0;
    * ``phoneme_id_map``: an object of arrays of integers >= 0;
    * ``phoneme_map``: an object of arrays of strings;
    * ``phoneme_id_aliases``: :func:`check_phoneme_id_aliases` (its own
      ``piper-plus: config: phoneme_id_aliases:`` line).

    Every integer is at most 2^31 - 1. A bool is never a number, and a
    number written with a fraction or an exponent (``2.0``) is not an
    integer. A checked key whose value is null is the absent key; a null map
    value or array element is wrong-dtype. Keys not listed (``dataset``,
    ``espeak``, ``language``, ``piper_version``, ``prosody_*``,
    ``audio.quality``, unknown keys) are not looked at, whatever their type;
    keys match exactly (``Num_Speakers`` is another key). ``phoneme_type``
    and ``speaker_embedding_dim`` keep their own codes
    (:func:`piper_plus.config.parse_phoneme_type`,
    :func:`piper_plus.config.resolve_speaker_embedding_dim`).
    """
    audio = config.get("audio")
    if _check_config_object("audio", audio):
        rate = audio.get("sample_rate")
        if rate is not None:
            _check_config_int("audio.sample_rate", rate, 1)
        hop = audio.get("hop_size")
        if hop is not None:
            _check_config_int("audio.hop_size", hop, None)
    inference = config.get("inference")
    if _check_config_object("inference", inference):
        for key in _CONFIG_SCALE_KEYS:
            value = inference.get(key)
            if value is None:
                continue
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise _config_wrong_dtype(f"inference.{key}", value, "number")
    for key in ("num_speakers", "num_languages", "num_symbols"):
        value = config.get(key)
        if value is not None:
            _check_config_int(key, value, 0)
    for key in ("speaker_id_map", "language_id_map"):
        id_map = config.get(key)
        if _check_config_object(key, id_map):
            for name, value in id_map.items():
                _check_config_int(_config_map_key_path(key, name), value, 0)
    for key, element in (("phoneme_id_map", "integer"), ("phoneme_map", "string")):
        table = config.get(key)
        if not _check_config_object(key, table):
            continue
        for name, values in table.items():
            path = _config_map_key_path(key, name)
            if not isinstance(values, list):
                raise _config_wrong_dtype(path, values, "array")
            for i, value in enumerate(values):
                if element == "integer":
                    _check_config_int(f"{path}[{i}]", value, 0)
                elif not isinstance(value, str):
                    raise _config_wrong_dtype(f"{path}[{i}]", value, "string")
    check_phoneme_id_aliases(config)


PHONEME_ID_ALIASES_KEY = "phoneme_id_aliases"
PHONEME_ID_ALIASES_ERROR_PREFIX = f"{CONFIG_ERROR_PREFIX}{PHONEME_ID_ALIASES_KEY}: "


def check_phoneme_id_aliases(config: Mapping[str, Any]) -> dict[str, str]:
    """config.json's ``phoneme_id_aliases`` (alias key -> canonical key).

    docs/spec/phoneme-alias-contract.toml ``[config]``: both keys are
    ``phoneme_id_map`` keys as written in the map, with the same id list.
    An absent or null value is ``{}`` (every published model). A value that
    is not an object of string -> string, names a key missing from
    ``phoneme_id_map``, gives an alias other ids than its canonical key, or
    names a canonical key that is itself an alias (a chain, or an alias of
    itself: the reverse map skips alias keys, so the id would lose its name)
    raises ``ValueError`` ``piper-plus: config: phoneme_id_aliases: <what is
    wrong>``. Called by :func:`check_config_dtypes` after ``phoneme_id_map``
    is checked, so every loader refuses it before the model is read.
    """
    aliases = config.get(PHONEME_ID_ALIASES_KEY)
    if aliases is None:
        return {}
    if not isinstance(aliases, dict):
        raise ValueError(
            f"{PHONEME_ID_ALIASES_ERROR_PREFIX}is {config_json_type(aliases)}, "
            "expected an object of strings"
        )
    id_map = config.get("phoneme_id_map") or {}
    for alias, canonical in aliases.items():
        name = json.dumps(alias, ensure_ascii=False)
        if not isinstance(canonical, str):
            raise ValueError(
                f"{PHONEME_ID_ALIASES_ERROR_PREFIX}{name} is "
                f"{config_json_type(canonical)}, expected a string"
            )
        target = json.dumps(canonical, ensure_ascii=False)
        if alias not in id_map:
            raise ValueError(
                f"{PHONEME_ID_ALIASES_ERROR_PREFIX}alias {name} is not a "
                "phoneme_id_map key"
            )
        if canonical not in id_map:
            raise ValueError(
                f"{PHONEME_ID_ALIASES_ERROR_PREFIX}canonical key {target} of "
                f"{name} is not a phoneme_id_map key"
            )
        if list(id_map[alias]) != list(id_map[canonical]):
            raise ValueError(
                f"{PHONEME_ID_ALIASES_ERROR_PREFIX}{name} has ids "
                f"{list(id_map[alias])}, its canonical key {target} has "
                f"{list(id_map[canonical])}"
            )
        if canonical in aliases:
            # The reverse map skips alias keys: a canonical key that is an
            # alias (a chain, or an alias of itself) would leave the id
            # without a name.
            raise ValueError(
                f"{PHONEME_ID_ALIASES_ERROR_PREFIX}canonical key {target} of "
                f"{name} is itself an alias"
            )
    return dict(aliases)


def check_loaded_config(config: Any, path: str | Path) -> dict:
    """*config*, the JSON read from *path*, when it is an object whose values
    have the right types.

    A top level that is not an object is ``piper-plus: config: invalid-json
    (<path>: <reason>)``; a value :func:`check_config_dtypes` refuses is its
    line followed by `` [<path>]``. Both are ``ValueError``.
    """
    if not isinstance(config, dict):
        raise ValueError(
            f"{CONFIG_ERROR_PREFIX}invalid-json ({path}: the top level is "
            f"{json_type_name(config)}, expected an object)"
        )
    try:
        check_config_dtypes(config)
    except ValueError as e:
        raise ValueError(f"{e} [{path}]") from None
    return config


def load_config_json(path: str | Path) -> dict:
    """config.json as a dict.

    Each failure is a ``ValueError`` with one line, before the model is used:

    * no file at *path*: ``piper-plus: config: missing (<path>: <reason>)``;
    * a path that cannot be read (a directory, no permission, another
      ``OSError``): ``piper-plus: config: unreadable (<path>: <reason>)``;
    * a file that is not JSON (a syntax error, an empty file, bytes that are
      not UTF-8) or whose top level is not an object:
      ``piper-plus: config: invalid-json (<path>: <reason>)``;
    * a value of a key some runtime synthesizes with that has the wrong JSON
      type, or an integer outside its range (:func:`check_config_dtypes`):
      ``piper-plus: config: wrong-dtype (<keypath> is <type>, expected
      <type>) [<path>]`` / ``piper-plus: config: out-of-range (<keypath> is
      <value>, expected <range>) [<path>]``.
    """
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError as e:
        raise missing_config_error(path, e.strerror or str(e)) from None
    except OSError as e:
        raise ValueError(
            f"{CONFIG_ERROR_PREFIX}unreadable ({path}: {e.strerror or e})"
        ) from None
    try:
        config = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{CONFIG_ERROR_PREFIX}invalid-json ({path}: {e})") from None
    return check_loaded_config(config, path)


def default_config_path(model_path: str | Path) -> Path:
    """The config.json a model is read with when none is given:
    ``<model>.json`` when it exists, else ``config.json`` beside the model
    (as :meth:`piper_plus.voice.PiperVoice.load` looks)."""
    candidate = Path(f"{model_path}.json")
    if candidate.exists():
        return candidate
    return Path(model_path).parent / "config.json"


def model_missing_error(path: Any, reason: str = "no such file") -> ValueError:
    """``piper-plus: model: missing (<path>: <reason>)``."""
    return ValueError(f"{MODEL_ERROR_PREFIX}missing ({path}: {reason})")


def invalid_onnx_error(path: Any, error: BaseException) -> ValueError:
    """``piper-plus: model: invalid-onnx (<path>: <reason>)`` for a file
    onnxruntime cannot load as a model."""
    reason = " ".join(str(error).split())
    return ValueError(f"{MODEL_ERROR_PREFIX}invalid-onnx ({path}: {reason})")


def onnx_load_errors() -> tuple[type[BaseException], ...]:
    """The onnxruntime exceptions a session load raises for a file that is
    not a loadable model (empty when onnxruntime has no such classes)."""
    try:
        from onnxruntime.capi import onnxruntime_pybind11_state as state
    except ImportError:  # pragma: no cover - onnxruntime is a dependency
        return ()
    names = (
        "Fail",
        "InvalidArgument",
        "InvalidGraph",
        "InvalidProtobuf",
        "NoSuchFile",
        "NotImplemented",
        "RuntimeException",
    )
    return tuple(getattr(state, n) for n in names if hasattr(state, n))
