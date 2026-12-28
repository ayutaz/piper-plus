"""``piper_train.preprocess`` on the native G2P only (Issue #995).

The legacy eSpeak / codepoint workers (``piper_phonemize``) are gone. These
tests pin:

* the Japanese, JA+EN bilingual and 3+ language outputs, which must not
  change: ``tests/fixtures/preprocess/legacy_paths_golden.json`` was produced
  by the implementation before the change (dev 120c7ede);
* single-language preprocessing on the native G2P (en/zh/es/fr/pt/sv), its
  config and its parity with the runtime phonemizer (``piper_plus``);
* the language codes and phoneme types that are refused, and why;
* the guard against appending native IDs to a dataset made with another
  phoneme set (``dataset.jsonl`` is opened in append mode);
* multiprocessing and a run with real (synthetic) audio.

The end-to-end tests run ``python -m piper_train.preprocess`` in a
subprocess, as a user would, so the worker processes are real.
"""

from __future__ import annotations

import json
import logging
import math
import struct
import subprocess
import sys
import types
import wave
from pathlib import Path

import pytest


pytest.importorskip("pyopenjtalk", reason="pyopenjtalk required for preprocess")
# preprocess imports f0_extraction, which needs torch; the Windows CI job
# installs no torch.
pytest.importorskip("torch", reason="torch required to import preprocess")

from piper_plus_g2p.encode.id_maps import get_phoneme_id_map  # noqa: E402
from piper_plus_g2p.encode.pua import map_token  # noqa: E402
from piper_train import preprocess  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[3]
GOLDEN = REPO_ROOT / "tests" / "fixtures" / "preprocess" / "legacy_paths_golden.json"

PAD, BOS, EOS = 0, 1, 2

# One sentence per language; every token of these reaches the model in both
# the training-side G2P and the runtime G2P (no known divergence).
NATIVE_TEXTS: dict[str, list[str]] = {
    "en": ["Hello world, this is a test.", "Where are you going?"],
    "zh": ["你好，今天天气很好。", "我们去公园吧。"],
    "es": ["El perro corre rápido.", "¿Dónde está la biblioteca?"],
    "fr": ["Bonjour tout le monde.", "Il fait beau aujourd'hui."],
    "pt": ["O gato está dormindo.", "Onde fica a estação?"],
    "sv": ["Hej, jag heter Anna och bor i Stockholm.", "Det är en fin dag."],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_metadata(in_dir: Path, texts: list[str]) -> None:
    in_dir.mkdir(parents=True, exist_ok=True)
    (in_dir / "metadata.csv").write_text(
        "".join(f"utt{i:02d}|{t}\n" for i, t in enumerate(texts)), encoding="utf-8"
    )


def _run_preprocess(
    in_dir: Path,
    out_dir: Path,
    language: str,
    *extra: str,
    skip_audio: bool = True,
    max_workers: int = 1,
    check: bool = True,
) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable,
        "-m",
        "piper_train.preprocess",
        "--input-dir",
        str(in_dir),
        "--output-dir",
        str(out_dir),
        "--language",
        language,
        "--sample-rate",
        "22050",
        "--dataset-format",
        "ljspeech",
        "--max-workers",
        str(max_workers),
        "--single-speaker",
        *extra,
    ]
    if skip_audio:
        cmd.append("--skip-audio")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if check and proc.returncode != 0:
        raise AssertionError(
            f"preprocess failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return proc


def _read_output(out_dir: Path) -> tuple[dict, list[dict]]:
    config = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (out_dir / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rows.sort(key=lambda r: Path(r["audio_path"]).name)
    return config, rows


def _preprocess_texts(
    tmp_path: Path, language: str, texts: list[str], **kwargs
) -> tuple[dict, list[dict]]:
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(in_dir, texts)
    _run_preprocess(in_dir, out_dir, language, **kwargs)
    return _read_output(out_dir)


def _write_custom_dict(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "version": "2.0",
                "entries": {"UniqueZZZ": {"pronunciation": "テスト", "priority": 100}},
            }
        ),
        encoding="utf-8",
    )


def _is_interspersed(ids: list[int]) -> bool:
    """``[BOS, PAD, p1, PAD, p2, ..., PAD, EOS]`` (the PiperEncoder layout)."""
    if len(ids) < 3 or len(ids) % 2 == 0:
        return False
    return all(i == PAD for i in ids[1::2])


def _runtime_ids_in_training_layout(
    runtime_ids: list[int], id_map: dict[str, list[int]]
) -> list[int]:
    """Runtime IDs (``piper_plus.voice.phonemes_to_ids``) in the preprocess layout.

    The runtime writes the ``_post_process_ids`` layout of
    ``prepare_multilingual_dataset.py`` (Issue #1068), which made the released
    datasets. ``preprocess`` differs in one place: it uses a sentence-final
    ``?`` as the EOS symbol, where the runtime (and ``_post_process_ids``)
    keeps it as a phoneme and appends ``$``.

    Everything else must match token for token.
    """
    ids = list(runtime_ids)
    question = id_map["?"][0]
    if ids[-3:] == [question, PAD, EOS]:
        ids = ids[:-2]
    return ids


@pytest.fixture
def runtime_voice():
    """Build a ``piper_plus`` voice from a preprocess ``config.json``.

    ``src/python/tests`` runs without the runtime package installed in CI, so
    fall back to the source tree. Other tests in the same process may have put
    a stub ``piper_plus`` in ``sys.modules`` (test_wyoming_handler.py): the
    real package replaces it for this test (the voice imports submodules
    lazily) and the previous entries are restored afterwards.
    Phonemization never touches the ONNX session.
    """

    def is_runtime(name: str) -> bool:
        return name == "piper_plus" or name.startswith("piper_plus.")

    saved = {n: m for n, m in sys.modules.items() if is_runtime(n)}
    real = isinstance(saved.get("piper_plus"), types.ModuleType) and hasattr(
        saved["piper_plus"], "__path__"
    )
    if not real:
        for name in saved:
            del sys.modules[name]
    try:
        try:
            from piper_plus.config import PiperConfig  # noqa: PLC0415
            from piper_plus.voice import PiperVoice  # noqa: PLC0415
        except ImportError:
            sys.path.insert(0, str(REPO_ROOT / "src" / "python_run"))
            from piper_plus.config import PiperConfig  # noqa: PLC0415
            from piper_plus.voice import PiperVoice  # noqa: PLC0415

        def build(config: dict):
            return PiperVoice(session=None, config=PiperConfig.from_dict(config))  # type: ignore[arg-type]

        yield build
    finally:
        if not real:
            for name in [n for n in sys.modules if is_runtime(n)]:
                del sys.modules[name]
            sys.modules.update(saved)


def _write_sine_wav(path: Path, seconds: float = 0.6, rate: int = 22050) -> None:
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


# ---------------------------------------------------------------------------
# No eSpeak dependency
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_preprocess_does_not_import_piper_phonemize():
    source = Path(preprocess.__file__).read_text(encoding="utf-8")
    assert "piper_phonemize" not in source
    assert "phonemize_espeak" not in source
    assert "tashkeel_run" not in source


@pytest.mark.unit
def test_preprocess_imports_with_piper_phonemize_blocked():
    """The module must load on machines without the bundled eSpeak wheel."""
    code = (
        "import sys; sys.modules['piper_phonemize'] = None\n"
        "import piper_train.preprocess as p\n"
        "assert not hasattr(p, 'phonemize_batch_espeak')\n"
        "assert not hasattr(p, 'phonemize_batch_text')\n"
        "assert 'espeak' not in [t.value for t in p.PhonemeType]\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# Language resolution
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("language", "phoneme_type", "code"),
    [
        ("ja", "openjtalk", "ja"),
        ("ja-en", "bilingual", "ja-en"),
        ("ja-en-zh-es-fr-pt", "multilingual", "ja-en-zh-es-fr-pt"),
        ("ja-en-zh-ko-es-fr-pt-sv", "multilingual", "ja-en-zh-ko-es-fr-pt-sv"),
        ("en-zh-es", "multilingual", "en-zh-es"),
    ],
)
def test_existing_language_paths_resolve_as_before(language, phoneme_type, code):
    plan = preprocess.resolve_language(language)
    assert plan.phoneme_type.value == phoneme_type
    assert plan.language_code == code
    expected_map = get_phoneme_id_map("ja" if language == "ja" else "multilingual")
    assert plan.phoneme_id_map == expected_map


@pytest.mark.unit
@pytest.mark.parametrize(
    ("language", "canonical"),
    [
        ("en", "en"),
        ("en-us", "en"),
        ("en_US", "en"),
        ("EN", "en"),
        ("zh", "zh"),
        ("zh-cn", "zh"),
        ("zh_CN", "zh"),
        ("cmn", "zh"),
        ("es", "es"),
        ("fr", "fr"),
        ("fr-FR", "fr"),
        ("pt", "pt"),
        ("pt-br", "pt"),
        ("pt-BR", "pt"),
        ("pt_BR", "pt"),
        ("sv", "sv"),
        ("sv-SE", "sv"),
        ("ja-JP", "ja"),
        ("ja_jp", "ja"),
    ],
)
def test_locale_aliases_resolve_to_canonical_codes(language, canonical):
    plan = preprocess.resolve_language(language)
    assert plan.language_code == canonical


# The locale spellings used to be a second copy of the G2P registry's alias
# table, and the two had drifted: the registry resolved "pt-pt" and preprocess
# did not (#1084). Both now read piper_plus_g2p.registry.LANGUAGE_ALIASES.
@pytest.mark.unit
def test_preprocess_reads_aliases_from_the_g2p_registry(monkeypatch):
    from piper_plus_g2p import registry

    monkeypatch.setitem(registry.LANGUAGE_ALIASES, "sv-fi", "sv")
    assert preprocess.resolve_language("sv-FI").language_code == "sv"


# "pt-pt" resolves to European Portuguese through the shared table, and
# preprocess still refuses it on purpose: the runtimes read a "pt" model as
# Brazilian Portuguese.
@pytest.mark.unit
@pytest.mark.parametrize("language", ["pt-PT", "pt-pt", "pt_PT", "PT_pt"])
def test_european_portuguese_resolves_and_is_still_refused(language):
    from piper_plus_g2p.registry import resolve_language_alias

    assert resolve_language_alias(language) == "pt-PT"
    with pytest.raises(preprocess.LanguageError, match="European Portuguese"):
        preprocess.resolve_language(language)


@pytest.mark.unit
@pytest.mark.parametrize("language", ["en", "zh", "es", "fr", "pt", "sv"])
def test_single_language_plan_uses_shared_native_map(language):
    plan = preprocess.resolve_language(language)
    assert plan.phoneme_type == preprocess.PhonemeType.MULTILINGUAL
    # The shared map of the 3+ language path: same IDs, PUA keys, BOS/EOS/PAD.
    assert plan.phoneme_id_map == get_phoneme_id_map("multilingual")
    assert plan.phoneme_id_map["_"] == [PAD]
    assert plan.phoneme_id_map["^"] == [BOS]
    assert plan.phoneme_id_map["$"] == [EOS]
    assert plan.language_id_map == {language: 0}
    assert plan.default_latin_language == (language if language != "zh" else "en")
    # Same language set as the runtime (piper_plus.voice._multilingual_languages)
    expected = ["ja", "en", "zh", "es", "fr", "pt"] + (
        ["sv"] if language == "sv" else []
    )
    assert plan.phonemizer_languages == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("language", "fragment"),
    [
        ("ko", "Korean"),
        ("ko-kr", "Korean"),
        ("pt-PT", "European Portuguese"),
        ("pt_pt", "European Portuguese"),
        ("en-gb", "US English"),
        ("es-es", "seseo"),
        ("de", "Unsupported language"),
        ("ar", "Unsupported language"),
        ("ja-zh", "ja-en"),
        ("en-ja", "ja-en"),
        ("ja-en-xx", "Unsupported language"),
        ("ja-en-ja", "more than once"),
        ("", "Unsupported language"),
    ],
)
def test_unsupported_languages_are_refused(language, fragment):
    with pytest.raises(preprocess.LanguageError, match=fragment):
        preprocess.resolve_language(language)


@pytest.mark.unit
@pytest.mark.parametrize("legacy", ["espeak", "text"])
def test_legacy_phoneme_types_are_refused_with_migration_hint(legacy):
    with pytest.raises(preprocess.LanguageError) as excinfo:
        preprocess.resolve_language("en", phoneme_type=legacy)
    message = str(excinfo.value)
    assert legacy in message
    assert "#995" in message
    assert "--phoneme-type" in message


@pytest.mark.unit
def test_explicit_phoneme_type_matching_language_is_accepted():
    plan = preprocess.resolve_language("ja", phoneme_type="openjtalk")
    assert plan.phoneme_type == preprocess.PhonemeType.OPENJTALK


@pytest.mark.unit
def test_mismatching_phoneme_type_warns_and_language_wins(caplog):
    with caplog.at_level("WARNING", logger="preprocess"):
        plan = preprocess.resolve_language("ja", phoneme_type="multilingual")
    assert plan.phoneme_type == preprocess.PhonemeType.OPENJTALK
    assert "ignored" in caplog.text


# ---------------------------------------------------------------------------
# config.json
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("language", ["en", "es", "sv"])
def test_single_language_config(language, runtime_voice):
    plan = preprocess.resolve_language(language)
    config = preprocess.build_config(
        plan,
        dataset_name="ds",
        audio_quality="medium",
        sample_rate=22050,
        num_speakers=1,
        speaker_id_map={},
    )
    id_map = config["phoneme_id_map"]
    assert config["phoneme_type"] == "multilingual"
    assert (
        config["num_symbols"] == len(id_map) == max(v[0] for v in id_map.values()) + 1
    )
    assert all(len(k) == 1 for k in id_map)  # PUA-encoded single codepoints
    assert config["language"] == {"code": language}
    # Kept for model-config compatibility only; no eSpeak is involved.
    assert config["espeak"] == {"voice": language}
    assert config["language_id_map"] == {language: 0}
    assert config["num_languages"] == 1
    # Prosody config is written only when Japanese is in the language set.
    assert "prosody_num_symbols" not in config
    runtime_config = runtime_voice(config).config
    assert runtime_config.phoneme_type.value == "multilingual"
    assert runtime_config.num_symbols == len(id_map)


@pytest.mark.unit
@pytest.mark.parametrize("legacy", ["espeak", "text"])
def test_output_dir_with_legacy_dataset_is_refused(tmp_path, legacy):
    (tmp_path / "config.json").write_text(
        json.dumps({"phoneme_type": legacy, "phoneme_id_map": {"_": [0]}}),
        encoding="utf-8",
    )
    plan = preprocess.resolve_language("en")
    config = preprocess.build_config(
        plan,
        dataset_name="ds",
        audio_quality="medium",
        sample_rate=22050,
        num_speakers=1,
        speaker_id_map={},
    )
    with pytest.raises(preprocess.LanguageError, match=legacy):
        preprocess.check_output_dir(tmp_path, config)


@pytest.mark.unit
def test_output_dir_with_other_phoneme_map_is_refused(tmp_path):
    ja = preprocess.resolve_language("ja")
    en = preprocess.resolve_language("en")
    kwargs = {
        "dataset_name": "ds",
        "audio_quality": "medium",
        "sample_rate": 22050,
        "num_speakers": 1,
        "speaker_id_map": {},
    }
    (tmp_path / "config.json").write_text(
        json.dumps(preprocess.build_config(ja, **kwargs)), encoding="utf-8"
    )
    with pytest.raises(preprocess.LanguageError, match="phoneme"):
        preprocess.check_output_dir(tmp_path, preprocess.build_config(en, **kwargs))
    # Re-running with the same phoneme set (resuming) is allowed.
    preprocess.check_output_dir(tmp_path, preprocess.build_config(ja, **kwargs))


# ---------------------------------------------------------------------------
# End to end: existing outputs are unchanged (golden)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize(
    "language",
    ["ja", "ja-en", "ja-en-zh-es-fr-pt", "ja-en-zh-ko-es-fr-pt-sv"],
)
def test_existing_outputs_match_golden(tmp_path, language):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["cases"][language]
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(in_dir, golden["texts"])
    _run_preprocess(
        in_dir,
        out_dir,
        language,
        "--dataset-name",
        "golden",
        "--audio-quality",
        "medium",
    )
    config, rows = _read_output(out_dir)
    config.pop("piper_version")
    assert config == golden["config"]
    for row in rows:
        row["audio_path"] = Path(row["audio_path"]).name
    assert rows == golden["dataset"]


@pytest.mark.integration
def test_explicit_custom_dictionary_changes_openjtalk_preprocess(tmp_path):
    dictionary = tmp_path / "custom.json"
    _write_custom_dict(dictionary)

    _, baseline_rows = _preprocess_texts(
        tmp_path / "baseline", "ja", ["UniqueZZZです。"]
    )
    custom_in = tmp_path / "custom" / "in"
    custom_out = tmp_path / "custom" / "out"
    _write_metadata(custom_in, ["UniqueZZZです。"])
    _run_preprocess(
        custom_in,
        custom_out,
        "ja",
        "--custom-dict",
        str(dictionary),
    )
    _, custom_rows = _read_output(custom_out)

    assert custom_rows[0]["phoneme_ids"] != baseline_rows[0]["phoneme_ids"]


@pytest.mark.integration
def test_missing_explicit_custom_dictionary_is_a_cli_error(tmp_path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    _write_metadata(in_dir, ["こんにちは。"])
    missing = tmp_path / "missing.json"

    proc = _run_preprocess(
        in_dir,
        out_dir,
        "ja",
        "--custom-dict",
        str(missing),
        check=False,
    )

    assert proc.returncode == 2
    assert "--custom-dict" in proc.stderr
    assert str(missing) in proc.stderr


@pytest.mark.unit
def test_missing_default_custom_dictionary_logs_info(monkeypatch, caplog, tmp_path):
    missing = tmp_path / "user_custom_dict.json"
    monkeypatch.setattr(preprocess, "_DEFAULT_CUSTOM_DICT_PATH", missing)
    caplog.set_level(logging.INFO, logger=preprocess._LOGGER.name)

    assert preprocess._resolve_custom_dict_path(None) is None
    assert "No custom dictionary found" in caplog.text


@pytest.mark.integration
def test_custom_dictionary_is_rejected_for_non_openjtalk_language(tmp_path):
    dictionary = tmp_path / "custom.json"
    _write_custom_dict(dictionary)
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    _write_metadata(in_dir, ["Hello world."])

    proc = _run_preprocess(
        in_dir,
        out_dir,
        "en",
        "--custom-dict",
        str(dictionary),
        check=False,
    )

    assert proc.returncode == 2
    assert "only supported with --language ja" in proc.stderr


# ---------------------------------------------------------------------------
# End to end: single-language native preprocessing
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.parametrize("language", sorted(NATIVE_TEXTS))
def test_single_language_preprocess(tmp_path, language, runtime_voice):
    texts = NATIVE_TEXTS[language]
    config, rows = _preprocess_texts(tmp_path, language, texts)
    assert config["phoneme_type"] == "multilingual"
    assert config["language_id_map"] == {language: 0}
    assert len(rows) == len(texts)

    id_map = config["phoneme_id_map"]
    voice = runtime_voice(config)
    for row in rows:
        ids = row["phoneme_ids"]
        assert row["language_id"] == 0
        assert ids[0] == BOS and ids[-1] in (EOS, *id_map["?"])
        assert _is_interspersed(ids), ids
        assert all(0 <= i < config["num_symbols"] for i in ids)
        assert len(ids) > 7, f"no phonemes for {row['text']!r}"
        # prosody_features line up with phoneme_ids (training reads them 1:1)
        assert len(row["prosody_features"]) == len(ids)

        # Parity with the runtime: same tokens, same IDs.
        sentences = voice.phonemize(row["text"], language_id=0)
        runtime_ids = voice.phonemes_to_ids([p for s in sentences for p in s])
        assert ids == _runtime_ids_in_training_layout(runtime_ids, id_map), row["text"]


@pytest.mark.integration
def test_single_language_reads_latin_text_with_its_own_rules(tmp_path):
    """Spanish text is phonemized by the Spanish G2P, not read as English."""
    _, rows = _preprocess_texts(tmp_path, "es", ["El perro corre."])
    rr = get_phoneme_id_map("multilingual")[map_token("rr")][0]
    assert rr in rows[0]["phoneme_ids"]


@pytest.mark.integration
def test_locale_alias_is_written_canonically(tmp_path):
    config, rows = _preprocess_texts(tmp_path, "pt_BR", ["O gato está dormindo."])
    assert config["language"] == {"code": "pt"}
    assert config["espeak"] == {"voice": "pt"}
    assert rows[0]["language_id"] == 0


@pytest.mark.integration
def test_multiprocessing_matches_single_worker(tmp_path):
    texts = [
        "Hello world.",
        "This is a test.",
        "Where are you going?",
        "The quick brown fox jumps over the lazy dog.",
        "Good morning!",
    ]
    _, one = _preprocess_texts(tmp_path / "one", "en", texts, max_workers=1)
    _, many = _preprocess_texts(tmp_path / "many", "en", texts, max_workers=3)
    assert len(many) == len(texts)
    for a, b in zip(one, many, strict=True):
        assert a["phoneme_ids"] == b["phoneme_ids"]
        assert a["prosody_features"] == b["prosody_features"]


@pytest.mark.integration
def test_fewer_utterances_than_workers(tmp_path):
    """One utterance with several workers used to make a zero-sized batch."""
    _, rows = _preprocess_texts(tmp_path, "en", ["Hello."], max_workers=4)
    assert len(rows) == 1


@pytest.mark.integration
@pytest.mark.parametrize(
    ("argv", "fragment"),
    [
        (["--language", "ko"], "Korean"),
        (["--language", "de"], "Unsupported language"),
        (["--language", "en", "--phoneme-type", "espeak"], "espeak"),
        (["--language", "en", "--phoneme-type", "text"], "text"),
        (["--language", "en", "--tashkeel"], "tashkeel"),
    ],
)
def test_cli_refuses_with_message(tmp_path, argv, fragment):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(in_dir, ["Hello."])
    language = argv[1]
    proc = _run_preprocess(in_dir, out_dir, language, *argv[2:], check=False)
    assert proc.returncode == 2
    assert fragment in proc.stderr
    assert not (out_dir / "dataset.jsonl").exists()


@pytest.mark.integration
def test_cli_refuses_to_append_to_legacy_dataset(tmp_path):
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    _write_metadata(in_dir, ["Hello."])
    out_dir.mkdir()
    (out_dir / "config.json").write_text(
        json.dumps({"phoneme_type": "espeak", "phoneme_id_map": {"_": [0]}}),
        encoding="utf-8",
    )
    legacy_rows = '{"phoneme_ids": [1, 0, 2]}\n'
    (out_dir / "dataset.jsonl").write_text(legacy_rows, encoding="utf-8")
    proc = _run_preprocess(in_dir, out_dir, "en", check=False)
    assert proc.returncode == 2
    assert "espeak" in proc.stderr
    assert (out_dir / "dataset.jsonl").read_text(encoding="utf-8") == legacy_rows


@pytest.mark.integration
def test_single_language_with_audio_and_finetune_alignment(tmp_path):
    """Real audio caching, then alignment with a 6-language base config."""
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    texts = ["Hello world.", "Good morning!"]
    _write_metadata(in_dir, texts)
    for i in range(len(texts)):
        _write_sine_wav(in_dir / "wavs" / f"utt{i:02d}.wav")
    _run_preprocess(in_dir, out_dir, "en", skip_audio=False)
    config, rows = _read_output(out_dir)
    for row in rows:
        assert Path(row["audio_norm_path"]).is_file()
        assert Path(row["audio_spec_path"]).is_file()

    import importlib.util  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location(
        "prepare_ft", REPO_ROOT / "scripts" / "prepare_single_speaker_finetune.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = {
        **config,
        "num_speakers": 571,
        "language_id_map": {"ja": 0, "en": 1, "zh": 2, "es": 3, "fr": 4, "pt": 5},
    }
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    module.prepare(out_dir, base_path, tmp_path / "ft")
    ft_rows = [
        json.loads(line)
        for line in (tmp_path / "ft" / "dataset.jsonl").read_text("utf-8").splitlines()
    ]
    assert [r["language_id"] for r in ft_rows] == [1, 1]
    # Same native map: IDs carry over unchanged.
    assert sorted(r["phoneme_ids"] for r in ft_rows) == sorted(
        r["phoneme_ids"] for r in rows
    )


SIX_LANGUAGES = "ja-en-zh-es-fr-pt"
JA_TEXTS = ["今日はいい天気ですね。", "どこへ行きますか？"]


def _ja_dataset_with_audio(in_dir: Path, out_dir: Path, language: str) -> None:
    _write_metadata(in_dir, JA_TEXTS)
    for i in range(len(JA_TEXTS)):
        _write_sine_wav(in_dir / "wavs" / f"utt{i:02d}.wav")
    _run_preprocess(in_dir, out_dir, language, skip_audio=False)


def _six_language_base(tmp_path: Path) -> Path:
    """A ``zs-v1``-shaped base config: 6 languages, multilingual, 571 speakers."""
    in_dir, out_dir = tmp_path / "base-in", tmp_path / "base-out"
    _write_metadata(in_dir, JA_TEXTS)
    _run_preprocess(in_dir, out_dir, SIX_LANGUAGES)
    config, _ = _read_output(out_dir)
    config["num_speakers"] = 571
    path = tmp_path / "base.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _run_prepare_finetune(
    source: Path, base: Path, output: Path
) -> subprocess.CompletedProcess:
    script = REPO_ROOT / "scripts" / "prepare_single_speaker_finetune.py"
    return subprocess.run(
        [
            sys.executable,
            str(script),
            "--input-dir",
            str(source),
            "--base-config",
            str(base),
            "--output-dir",
            str(output),
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def _has_pad_layout(ids: list[int]) -> bool:
    """``^ _ x _ y _ ... $``: every ID but the last is a pad or followed by one."""
    return all(a == PAD or b == PAD for a, b in zip(ids, ids[1:]))


@pytest.mark.integration
def test_openjtalk_dataset_is_refused_for_a_multilingual_base(tmp_path):
    """``--language ja`` writes no pad between phonemes; the ``zs-v1`` base
    (multilingual) is trained and synthesized with one. Aligning the two
    would train a model on IDs the runtime never sends, so the alignment
    stops and names the preprocessing that matches the base."""
    base = _six_language_base(tmp_path)
    prepared, aligned = tmp_path / "prepared", tmp_path / "aligned"
    _ja_dataset_with_audio(tmp_path / "in", prepared, "ja")
    config, rows = _read_output(prepared)
    assert config["phoneme_type"] == "openjtalk"
    assert not any(_has_pad_layout(r["phoneme_ids"]) for r in rows)

    proc = _run_prepare_finetune(prepared, base, aligned)
    assert proc.returncode == 1, proc.stderr
    assert "openjtalk" in proc.stderr
    assert f"--language {SIX_LANGUAGES}" in proc.stderr
    assert not aligned.exists()


@pytest.mark.integration
def test_six_language_preprocess_aligns_japanese_data_to_the_base(tmp_path):
    """The documented route: preprocess with the base's languages."""
    base = _six_language_base(tmp_path)
    prepared, aligned = tmp_path / "prepared", tmp_path / "aligned"
    _ja_dataset_with_audio(tmp_path / "in", prepared, SIX_LANGUAGES)

    proc = _run_prepare_finetune(prepared, base, aligned)
    assert proc.returncode == 0, proc.stderr
    config, rows = _read_output(aligned)
    assert config["phoneme_type"] == "multilingual"
    assert config["num_speakers"] == 1
    assert [r["language_id"] for r in rows] == [0, 0]  # "ja" in the base
    assert all(_has_pad_layout(r["phoneme_ids"]) for r in rows)
