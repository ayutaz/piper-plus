#!/usr/bin/env python3
"""Write the ONNX compatibility fixture (#1442).

``tests/fixtures/audio-corpus/parity/onnx_compat_cases.json`` lists every case
the cross-runtime comparison synthesizes (``scripts/onnx_parity_driver.py``
and the WASM runner run them; ``scripts/onnx_compat_report.py`` judges the
cells of ``docs/spec/onnx-compat-matrix.toml``):

* lang       six languages from fixed phoneme IDs (multilingual-test-medium)
* short      a Japanese input shorter than the short-text padding threshold
* prosody    the Japanese case with its A1/A2/A3 prosody features
* length     the Japanese case with length_scale 1.3
* kinds      the onnx_io_kinds models that return audio, one case per feed
             scenario of tests/fixtures/onnx_io_kinds/cases.json
* zero-shot  test/models/zero-shot-test.onnx with test_speaker.npy
* streaming  the Japanese and English cases through --streaming
* cache      the Japanese case with the ORT optimisation cache on
* e2e        the six manifest ``*-long-001`` texts through each runtime's G2P

and the sensitivity controls: pairs of cases that differ in one conditioning
input (lid / sid / speaker_embedding / prosody), so a model that ignores the
input shows up as such instead of passing.

The phoneme IDs and prosody come from the training side, the steps of
``piper_train.preprocess`` (``MultilingualPhonemizer.phonemize_with_prosody``,
EOS markers stripped and the last kept as the EOS, ``PiperEncoder``
``encode_with_prosody``), never from a runtime. Every case runs with noise 0
(``noise_scale = noise_w = 0``): the default noise makes the output random
(SNR 0.19 dB between two runs).

    python scripts/build_onnx_compat_cases.py            # write the fixture
    python scripts/build_onnx_compat_cases.py --check    # exit 1 on drift
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = REPO_ROOT / "tests/fixtures/audio-corpus/parity/onnx_compat_cases.json"
KINDS = REPO_ROOT / "tests/fixtures/onnx_io_kinds/cases.json"
MANIFEST = REPO_ROOT / "tests/fixtures/audio-corpus/manifest.json"
ZERO_SHOT_IDS = (
    REPO_ROOT / "tests/fixtures/audio-corpus/parity/zero_shot_phoneme_ids.jsonl"
)
TEST_SPEAKER = REPO_ROOT / "test/models/test_speaker.npy"
MEDIUM = "test/models/multilingual-test-medium.onnx"
ZERO_SHOT = "test/models/zero-shot-test.onnx"
SIX = ["ja", "en", "zh", "es", "fr", "pt"]

# lang: one sentence per language, long enough for the short-text padding
# (min_phoneme_ids = 15) not to apply. Japanese is the 70-ID sentence
# runtime-parity-deep.yml has compared since #1068.
LANG_TEXTS = {
    "ja": "こんにちは、今日はいい天気ですね。",
    "en": "Hello, today is a beautiful day.",
    "zh": "你好，今天天气很好。",
    "es": "Hola, buenos días a todos.",
    "fr": "Bonjour, le soleil brille.",
    "pt": "Olá, hoje está um belo dia.",
}
# short: 13 IDs, under min_phoneme_ids, so the padding and its trim run.
SHORT_TEXT = "はい"
STREAMING_LANGUAGES = ("ja", "en")
LENGTH_SCALE = 1.3

# piper_train.preprocess (_phonemize_batch_multilingual_impl): EOS markers it
# strips from the tokens, keeping the last one as the EOS.
EOS_TOKENS = frozenset({"$", "?", "?!", "?.", "?~"})

SOURCE = "training: MultilingualPhonemizer.phonemize_with_prosody + PiperEncoder.encode_with_prosody (piper_train.preprocess)"
KINDS_SOURCE = "tests/fixtures/onnx_io_kinds/cases.json phoneme_ids (BOS, the 7 inner IDs three times, EOS) and expected_feed"

DEFAULT_SCALES = {"noise_scale": 0.0, "noise_w": 0.0, "length_scale": 1.0}
DEFAULT_ENV = {"PIPER_PLUS_DISABLE_WARMUP": "1", "PIPER_PLUS_DISABLE_CACHE": "1"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _import_g2p():
    """``piper_plus_g2p`` from this checkout (an installed copy may be older)."""
    g2p = str(REPO_ROOT / "src/python/g2p")
    if g2p not in sys.path:
        sys.path.insert(0, g2p)
    from piper_plus_g2p.encode.encoder import PiperEncoder  # noqa: PLC0415
    from piper_plus_g2p.multilingual import MultilingualPhonemizer  # noqa: PLC0415

    return MultilingualPhonemizer, PiperEncoder


def training_ids(
    text: str, language: str, id_map: dict[str, list[int]]
) -> tuple[list[int], list[list[int]]]:
    """The phoneme IDs and prosody rows piper_train.preprocess writes for ``text``.

    A symbol missing from ``id_map`` raises ``KeyError`` (the encoder runs in
    strict mode): a dropped phoneme would make the case test a different
    sentence than it says.
    """
    phonemizer_cls, encoder_cls = _import_g2p()
    latin = language if language in {"en", "es", "fr", "pt"} else "en"
    phonemizer = phonemizer_cls(SIX, default_latin_language=latin)
    tokens, prosody = phonemizer.phonemize_with_prosody(text)
    clean_tokens, clean_prosody, last_eos = [], [], "$"
    for token, info in zip(tokens, prosody, strict=True):
        if token in EOS_TOKENS:
            last_eos = token
            continue
        clean_tokens.append(token)
        clean_prosody.append(info)
    ids, prosody_out = encoder_cls(id_map, strict=True).encode_with_prosody(
        clean_tokens, clean_prosody, eos_token=last_eos
    )
    rows = [[0, 0, 0] if p is None else [p.a1, p.a2, p.a3] for p in prosody_out]
    return ids, rows


def _model_entry(model: str, kind: str) -> dict:
    config_path = REPO_ROOT / f"{model}.json"
    config = _read_json(config_path)
    return {
        "model": model,
        "config": _rel(config_path),
        "kind": kind,
        "model_sha256": _sha256(REPO_ROOT / model),
        "config_sha256": _sha256(config_path),
        "sample_rate": config["audio"]["sample_rate"],
        "hop_length": config["audio"].get("hop_size", 256),
    }


def _case(
    key: str,
    group: str,
    model: str,
    language: str | None,
    given: dict,
    cells: list[str],
    *,
    layer: str = "fixed_ids",
    mode: str = "batch",
    scales: dict | None = None,
    env: dict | None = None,
    warm_cache_runs: int = 0,
    same_runtime_as: str | None = None,
    scenario: str | None = None,
    source: str = SOURCE,
) -> dict:
    if layer == "fixed_ids":
        given = {
            "phoneme_ids": given["phoneme_ids"],
            "language_id": given.get("language_id"),
            "speaker_id": given.get("speaker_id"),
            "speaker_embedding": given.get("speaker_embedding"),
            "prosody_features": given.get("prosody_features"),
        }
    case = {
        "key": key,
        "group": group,
        "layer": layer,
        "model": model,
        "language": language,
        "mode": mode,
        "input": given,
        "scales": dict(scales or DEFAULT_SCALES),
        "env": dict(env or {}),
        "warm_cache_runs": warm_cache_runs,
        "timing": layer == "e2e",
        "cells": cells,
        "compare": {"cross_runtime": bool(cells), "same_runtime_as": same_runtime_as},
        "source": source,
    }
    if scenario is not None:
        case["scenario"] = scenario
    return case


def _medium_cases(config: dict, manifest: dict) -> list[dict]:
    id_map = config["phoneme_id_map"]
    lid = config["language_id_map"]
    cases: list[dict] = []
    lang_inputs: dict[str, dict] = {}
    for language in SIX:
        ids, _ = training_ids(LANG_TEXTS[language], language, id_map)
        lang_inputs[language] = {"phoneme_ids": ids, "language_id": lid[language]}
        cases.append(
            _case(
                f"lang-{language}",
                "lang",
                "multilingual-test-medium",
                language,
                lang_inputs[language],
                ["fixed_ids"],
            )
        )
    ids, _ = training_ids(SHORT_TEXT, "ja", id_map)
    cases.append(
        _case(
            "short-ja",
            "short",
            "multilingual-test-medium",
            "ja",
            {"phoneme_ids": ids, "language_id": lid["ja"]},
            ["short"],
        )
    )
    ids, prosody = training_ids(LANG_TEXTS["ja"], "ja", id_map)
    cases.append(
        _case(
            "prosody-ja",
            "prosody",
            "multilingual-test-medium",
            "ja",
            {"phoneme_ids": ids, "language_id": lid["ja"], "prosody_features": prosody},
            ["prosody"],
        )
    )
    cases.append(
        _case(
            "length-ja",
            "length",
            "multilingual-test-medium",
            "ja",
            lang_inputs["ja"],
            ["length"],
            scales={**DEFAULT_SCALES, "length_scale": LENGTH_SCALE},
        )
    )
    for language in STREAMING_LANGUAGES:
        cases.append(
            _case(
                f"streaming-{language}",
                "streaming",
                "multilingual-test-medium",
                language,
                lang_inputs[language],
                ["streaming"],
                mode="streaming",
                same_runtime_as=f"lang-{language}",
            )
        )
    cases.append(
        _case(
            "cache-ja",
            "cache",
            "multilingual-test-medium",
            "ja",
            lang_inputs["ja"],
            ["cache"],
            env={"PIPER_PLUS_DISABLE_CACHE": None},
            warm_cache_runs=1,
            same_runtime_as="lang-ja",
        )
    )
    # Control only: the same IDs with lid 1. The model was exported with
    # emb_lang unified (single-speaker multilingual FT), so lid is ignored.
    cases.append(
        _case(
            "lang-ja-lid1",
            "lang",
            "multilingual-test-medium",
            "ja",
            {**lang_inputs["ja"], "language_id": lid["en"]},
            [],
        )
    )
    texts = {
        sample["language"]: sample["text"]
        for sample in manifest["samples"]
        if sample["id"].endswith("-long-001")
    }
    for language in SIX:
        cases.append(
            _case(
                f"e2e-{language}",
                "e2e",
                "multilingual-test-medium",
                language,
                {"text": texts[language], "language": language},
                ["e2e", "timing"],
                layer="e2e",
                source=f"tests/fixtures/audio-corpus/manifest.json {language}-long-001",
            )
        )
    return cases


def _kinds_cases(kinds: dict) -> tuple[dict[str, dict], list[dict]]:
    inner = kinds["phoneme_ids"][1:-1]
    ids = [kinds["phoneme_ids"][0], *inner * 3, kinds["phoneme_ids"][-1]]
    models: dict[str, dict] = {}
    cases: list[dict] = []
    for kind in kinds["cases"]:
        if kind["expect"] != "audio":
            continue
        key = f"kinds/{kind['name']}"
        label = (
            kind["kind"]
            or f"{kind['base_kind']} ({', '.join(kind.get('deviation', {}))} deviation)"
        )
        models[key] = _model_entry(kind["model"], label)
        for scenario, feed in kind["expected_feed"].items():
            given = {
                "phoneme_ids": ids,
                "language_id": feed["lid"]["fill"] if "lid" in feed else None,
                "speaker_id": 1 if scenario == "with_speaker_id_1" else None,
                "speaker_embedding": (
                    [feed["speaker_embedding"]["fill"]]
                    * kind["speaker_embedding_width"]
                    if scenario == "with_embedding"
                    else None
                ),
            }
            cells = ["load", "fixed_ids"] if scenario == "default" else ["speaker"]
            cases.append(
                _case(
                    f"kinds-{kind['name']}-{scenario}",
                    "kinds",
                    key,
                    kind["language"],
                    given,
                    cells,
                    scenario=scenario,
                    source=KINDS_SOURCE,
                )
            )
    return models, cases


def _control_cases(kinds_cases: list[dict]) -> list[dict]:
    """Cases that only a control compares (cells = [])."""
    by_key = {case["key"]: case for case in kinds_cases}
    out = []
    for name in ("zero-shot-multilingual-prosody", "multilingual-prosody"):
        base = by_key[f"kinds-{name}-default"]
        given = {**base["input"], "language_id": 0}
        out.append(
            _case(
                f"kinds-{name}-lid0",
                "kinds",
                base["model"],
                "ja",
                given,
                [],
                source=KINDS_SOURCE,
            )
        )
    base = by_key["kinds-zero-shot-multilingual-prosody-with_embedding"]
    given = {
        **base["input"],
        "speaker_embedding": [-x for x in base["input"]["speaker_embedding"]],
    }
    out.append(
        _case(
            "kinds-zero-shot-multilingual-prosody-embedding-negated",
            "kinds",
            base["model"],
            base["language"],
            given,
            [],
            source=KINDS_SOURCE,
        )
    )
    return out


def _zero_shot_cases() -> list[dict]:
    import numpy as np  # noqa: PLC0415

    line = json.loads(ZERO_SHOT_IDS.read_text(encoding="utf-8").splitlines()[0])
    embedding = np.load(TEST_SPEAKER).astype(np.float32).tolist()
    source = "tests/fixtures/audio-corpus/parity/zero_shot_phoneme_ids.jsonl phoneme_ids + test/models/test_speaker.npy"
    # The graph has no lid input: language_id is left out.
    plain = _case(
        "zero-shot-speaker",
        "zero-shot",
        "zero-shot-test",
        None,
        {"phoneme_ids": line["phoneme_ids"], "speaker_embedding": embedding},
        ["fixed_ids", "speaker"],
        source=source,
    )
    negated = _case(
        "zero-shot-speaker-negated",
        "zero-shot",
        "zero-shot-test",
        None,
        {
            "phoneme_ids": line["phoneme_ids"],
            "speaker_embedding": [-x for x in embedding],
        },
        [],
        source=source,
    )
    return [plain, negated]


def _control(model: str, given: str, a: str, b: str, expect: str, reason: str) -> dict:
    slug = model.replace("/", "-")
    return {
        "key": f"sensitivity-{given.replace('_', '-')}-{slug}",
        "model": model,
        "input": given,
        "check": f"sensitivity:{given}",
        "a": a,
        "b": b,
        "expect": expect,
        "reason": reason,
    }


CONTROLS = [
    _control(
        "multilingual-test-medium",
        "lid",
        "lang-ja",
        "lang-ja-lid1",
        "identical",
        "single-speaker multilingual FT exported with emb_lang unified: lid does not change the audio, so a lost or wrong lid cannot be seen with this model",
    ),
    _control(
        "kinds/multilingual-prosody",
        "lid",
        "kinds-multilingual-prosody-default",
        "kinds-multilingual-prosody-lid0",
        "identical",
        "the fixture's emb_lang rows are the same (unified like a single-speaker multilingual export): lid does not change the audio",
    ),
    _control(
        "kinds/zero-shot-multilingual-prosody",
        "lid",
        "kinds-zero-shot-multilingual-prosody-default",
        "kinds-zero-shot-multilingual-prosody-lid0",
        "differs",
        "lid 1 against lid 0 measured 12.8 dB (#1442 plan, section 0): a dropped lid fails the pair",
    ),
    _control(
        "kinds/zero-shot-multilingual-prosody",
        "speaker_embedding",
        "kinds-zero-shot-multilingual-prosody-with_embedding",
        "kinds-zero-shot-multilingual-prosody-embedding-negated",
        "differs",
        "the embedding with its sign flipped measured 17.9 dB: a dropped embedding fails the pair",
    ),
    _control(
        "zero-shot-test",
        "speaker_embedding",
        "zero-shot-speaker",
        "zero-shot-speaker-negated",
        "differs",
        "test_speaker.npy against its negation: the embedding reaches the decoder",
    ),
    _control(
        "kinds/legacy-upstream-multispeaker",
        "sid",
        "kinds-legacy-upstream-multispeaker-default",
        "kinds-legacy-upstream-multispeaker-with_speaker_id_1",
        "differs",
        "sid 0 against sid 1 measured 21.0 dB: a dropped speaker id fails the pair",
    ),
    _control(
        "kinds/fixture-426-sid-mask",
        "sid",
        "kinds-fixture-426-sid-mask-default",
        "kinds-fixture-426-sid-mask-with_speaker_id_1",
        "differs",
        "sid 0 against sid 1 with the embedding masked: the speaker id reaches the decoder",
    ),
    _control(
        "multilingual-test-medium",
        "prosody",
        "lang-ja",
        "prosody-ja",
        "differs",
        "prosody changes the predicted durations: 46080 against 49920 frames with the Python runtime",
    ),
]


def build() -> dict:
    kinds = _read_json(KINDS)
    manifest = _read_json(MANIFEST)
    medium_config = _read_json(REPO_ROOT / f"{MEDIUM}.json")
    kinds_models, kinds_cases = _kinds_cases(kinds)
    models = {
        "multilingual-test-medium": _model_entry(
            MEDIUM, "legacy-hifigan-multilingual-prosody"
        ),
        "zero-shot-test": _model_entry(ZERO_SHOT, "zero-shot-prosody"),
        **kinds_models,
    }
    cases = [
        *_medium_cases(medium_config, manifest),
        *kinds_cases,
        *_control_cases(kinds_cases),
        *_zero_shot_cases(),
    ]
    sources = [
        KINDS,
        MANIFEST,
        ZERO_SHOT_IDS,
        TEST_SPEAKER,
        REPO_ROOT / f"{MEDIUM}.json",
    ]
    return {
        "schema_version": 1,
        "generated_by": "scripts/build_onnx_compat_cases.py",
        "description": (
            "Cases of the cross-runtime ONNX compatibility check (#1442). Phoneme IDs and "
            "prosody come from the training-side Python; every case runs with noise 0. "
            "Regenerate with python scripts/build_onnx_compat_cases.py (--check finds drift)."
        ),
        "contract": "docs/spec/audio-parity-contract.toml",
        "matrix": "docs/spec/onnx-compat-matrix.toml",
        "sources": {_rel(path): _sha256(path) for path in sources},
        "defaults": {
            "scales": dict(DEFAULT_SCALES),
            "sentence_silence": 0.0,
            "env": dict(DEFAULT_ENV),
        },
        "models": models,
        "cases": cases,
        "controls": CONTROLS,
    }


def _dump(value, indent: int = 0) -> str:
    """JSON with one line per object member and lists of scalars on one line."""
    pad = "  " * indent
    inner = "  " * (indent + 1)
    if isinstance(value, dict):
        if not value:
            return "{}"
        items = [
            f"{inner}{json.dumps(k, ensure_ascii=False)}: {_dump(v, indent + 1)}"
            for k, v in value.items()
        ]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    if isinstance(value, list):
        if all(not isinstance(v, (dict, list)) for v in value):
            return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))
        if all(
            isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v)
            for v in value
        ):
            return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        items = [f"{inner}{_dump(v, indent + 1)}" for v in value]
        return "[\n" + ",\n".join(items) + "\n" + pad + "]"
    return json.dumps(value, ensure_ascii=False)


def render(data: dict) -> str:
    return _dump(data) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="exit 1 if the file differs"
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    text = render(build())
    if args.check:
        current = (
            args.output.read_text(encoding="utf-8") if args.output.exists() else ""
        )
        if current != text:
            print(
                f"{args.output} is out of date: run python scripts/build_onnx_compat_cases.py",
                file=sys.stderr,
            )
            return 1
        print(f"{args.output}: up to date")
        return 0
    args.output.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
