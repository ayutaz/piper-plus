"""Align a preprocessed single-speaker dataset with a trained base vocabulary.

Equal vocabulary sizes do not imply equal token IDs. Audio caches remain in
the input directory; the new dataset references them by absolute path.

The output takes the base's config, so the dataset must also have the base's
ID layout: a multilingual / bilingual base is trained and synthesized with a
pad between phonemes, an openjtalk one (``--language ja``) without.

Phoneme aliases (docs/spec/phoneme-alias-contract.toml): a dataset prepared
with ``--phoneme-aliases`` has ``phoneme_id_aliases`` (alias key -> canonical
key, the alias sharing the canonical key's ids). The alias keys are left out
of the id -> token inverse, and when the base has no aliases the output config
gets them, pointing at the base's ids (so ``num_symbols`` stays). A base
trained with aliases refuses a dataset whose ``phonemes`` hold an alias token
its table dropped.

Keys are compared in their PUA spelling (``src/python/g2p/piper_plus_g2p/
data/pua.json``): preprocess writes ``ɐ̃`` / ``ɔɪ`` as one PUA code point, the
zs-v1 config as two code points, with the same ids.
"""

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path


LEGACY_PHONEME_TYPES = ("espeak", "text")
# The runtime reads a config without phoneme_type as multilingual.
DEFAULT_PHONEME_TYPE = "multilingual"
UNPADDED_PHONEME_TYPES = ("openjtalk",)
ALIASES_KEY = "phoneme_id_aliases"
PUA_JSON = (
    Path(__file__).resolve().parents[1] / "src/python/g2p/piper_plus_g2p/data/pua.json"
)


def load_pua(path=PUA_JSON):
    """Multi-codepoint token -> its PUA character; empty when *path* is missing."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {e["token"]: chr(int(e["codepoint"], 16)) for e in data.get("entries", [])}


def _key_finder(id_map, pua):
    """``find(token)`` -> the key of *id_map* for *token*, in any spelling."""
    by_spelling = dict(zip(id_map, id_map, strict=True))
    for key in id_map:
        by_spelling.setdefault(pua.get(key, key), key)

    def find(token):
        if token in by_spelling:
            return by_spelling[token]
        return by_spelling.get(pua.get(token, token))

    return find


def _align_aliases(old, base, pua):
    """Check the aliases of *old* against *base*; add them to *base* if it has none.

    Returns ``{alias key: canonical key}`` of the base aliases the input
    dataset's table lacks (its IDs dropped those tokens).
    """
    old_aliases = old.get(ALIASES_KEY) or {}
    base_aliases = base.get(ALIASES_KEY) or {}
    base_map = base["phoneme_id_map"]
    find = _key_finder(base_map, pua)
    added = {}
    for alias, canonical in old_aliases.items():
        target = find(canonical)
        if target is None:
            raise ValueError(
                f"The input dataset maps {alias!r} onto {canonical!r} "
                f"({ALIASES_KEY}), but the base vocabulary has no {canonical!r}"
            )
        if base_aliases:
            mapped = base_aliases.get(alias)
            if mapped is None or pua.get(mapped, mapped) != pua.get(target, target):
                raise ValueError(
                    f"The input dataset maps {alias!r} onto {canonical!r} "
                    f"({ALIASES_KEY}) but the base reads it as {mapped!r}; the "
                    "fine-tuned model would see that alias differently from the base"
                )
            continue
        if alias in base_map and base_map[alias] != base_map[target]:
            raise ValueError(
                f"The input dataset maps {alias!r} onto {canonical!r} "
                f"({ALIASES_KEY}) but the base gives {alias!r} its own ID "
                f"{base_map[alias]}"
            )
        added[alias] = target
    if added:
        for alias, target in added.items():
            base_map[alias] = list(base_map[target])
        base[ALIASES_KEY] = added
    old_map = old["phoneme_id_map"]
    find_old = _key_finder(old_map, pua)
    return {
        alias: canonical
        for alias, canonical in base_aliases.items()
        if find_old(alias) is None
    }


def _check_dropped_aliases(phonemes, dropped, pua, number):
    """Refuse a row whose ``phonemes`` hold a base alias its table dropped."""
    for token in phonemes or ():
        key = pua.get(token, token)
        if key in dropped:
            raise ValueError(
                f"Line {number}: phoneme {token!r} is missing from the input "
                f"dataset's phoneme_id_map, so its phoneme IDs dropped it, but the "
                f"base was trained with it as {dropped[key]!r} ({ALIASES_KEY}). "
                "Re-run piper_train.preprocess with --phoneme-aliases, or "
                "re-encode the dataset with `python -m "
                "piper_train.tools.phoneme_aliases remap`, and align that output."
            )


def _phoneme_type(config):
    return config.get("phoneme_type") or DEFAULT_PHONEME_TYPE


def _layout(phoneme_type):
    if phoneme_type in UNPADDED_PHONEME_TYPES:
        return "no pad between phonemes"
    return "a pad between phonemes"


def _preprocess_language(base):
    """``--language`` that preprocesses with the base's phoneme type."""
    if _phoneme_type(base) in UNPADDED_PHONEME_TYPES:
        return "ja"
    languages = base.get("language_id_map") or {"ja": 0}
    return "-".join(sorted(languages, key=languages.get))


def _check_layout(old, base):
    """Refuse a dataset whose pad layout differs from the base's.

    preprocess ``--language ja`` (openjtalk) writes ``^ x y $``; the
    multilingual / bilingual paths write ``^ _ x _ y _ $``, and the runtime
    builds the IDs the same way for the base's phoneme type. A dataset in the
    other layout trains a model on sequences it is never given at inference
    (Issue #1216: the zs-v1 base reads unpadded Japanese at CER 143%).
    """
    source_type, base_type = _phoneme_type(old), _phoneme_type(base)
    if (source_type in UNPADDED_PHONEME_TYPES) == (base_type in UNPADDED_PHONEME_TYPES):
        return
    raise ValueError(
        f"The input dataset uses phoneme_type {source_type!r} "
        f"({_layout(source_type)}) but the base uses {base_type!r} "
        f"({_layout(base_type)}); the fine-tuned model would be trained on "
        "phoneme IDs the runtime never gives it. Re-run piper_train.preprocess "
        f"with --language {_preprocess_language(base)} (the base's languages) "
        "and align that output."
    )


def _check_pads(ids, pad, number):
    """``^ _ x _ y _ $``: every ID but the last is a pad or followed by one."""
    for position, (current, following) in enumerate(pairwise(ids)):
        if pad not in (current, following):
            raise ValueError(
                f"Line {number}: phoneme IDs {current} and {following} at "
                f"position {position} have no pad between them; the base "
                "expects a pad between phonemes. Re-run piper_train.preprocess "
                "with the base's languages."
            )


def source_language_id_map(config: dict) -> dict[str, int]:
    """``language_id_map`` of a preprocessed dataset's ``config.json``.

    ``piper_train.preprocess --language ja`` writes no ``language_id_map``
    (#987); such a dataset is the single language of ``language.code`` (the
    preprocess ``--language``), with ID 0. Older configs without
    ``language.code`` are Japanese, as before.
    """
    language_id_map = config.get("language_id_map")
    if language_id_map:
        return language_id_map
    code = (config.get("language") or {}).get("code") or "ja"
    return {code: 0}


def prepare(source: Path, base_config: Path, output: Path) -> int:
    source, base_config, output = map(Path, (source, base_config, output))
    if output.exists():
        raise FileExistsError(output)
    old = json.loads((source / "config.json").read_text(encoding="utf-8"))
    base = json.loads(base_config.read_text(encoding="utf-8"))
    for name, config in (("input dataset", old), ("base", base)):
        # eSpeak / codepoint tokens can share spellings with native G2P tokens
        # but not their meaning; never remap them by spelling (Issue #995).
        if config.get("phoneme_type") in LEGACY_PHONEME_TYPES:
            raise ValueError(
                f"The {name} config uses phoneme_type "
                f"{config['phoneme_type']!r} (eSpeak/codepoint phonemes); its "
                "IDs cannot be aligned with a native G2P vocabulary. "
                "Re-run piper_train.preprocess with a native --language."
            )
    _check_layout(old, base)
    if old["num_speakers"] != 1:
        raise ValueError("This helper requires a single-speaker input dataset")
    pua = load_pua()
    dropped_aliases = _align_aliases(old, base, pua)
    old_aliases = old.get(ALIASES_KEY) or {}
    find_base = _key_finder(base["phoneme_id_map"], pua)
    inverse = {}
    for token, ids in old["phoneme_id_map"].items():
        if token in old_aliases:
            continue
        if len(ids) != 1 or ids[0] in inverse:
            raise ValueError("Source vocabulary must assign a unique ID to each token")
        inverse[ids[0]] = token
    old_languages = {v: k for k, v in source_language_id_map(old).items()}
    # An openjtalk (--language ja) base has no language map: it is Japanese.
    new_languages = base.get("language_id_map") or {"ja": 0}
    padded = _phoneme_type(base) not in UNPADDED_PHONEME_TYPES
    pad = old["phoneme_id_map"].get("_", [0])[0]
    entries = []
    for number, line in enumerate(
        (source / "dataset.jsonl").read_text(encoding="utf-8").splitlines(), 1
    ):
        entry = json.loads(line)
        if padded:
            _check_pads(entry["phoneme_ids"], pad, number)
        _check_dropped_aliases(entry.get("phonemes"), dropped_aliases, pua, number)
        remapped = []
        for old_id in entry["phoneme_ids"]:
            token = inverse.get(old_id)
            key = find_base(token) if token is not None else None
            target = base["phoneme_id_map"].get(key) if key is not None else None
            if target is None or len(target) != 1:
                raise ValueError(
                    f"Line {number}: token {token!r} (ID {old_id}) is absent from the base vocabulary"
                )
            if not 0 <= target[0] < base["num_symbols"]:
                raise ValueError(f"Invalid base token ID for {token!r}")
            remapped.append(target[0])
        prosody = entry.get("prosody_features")
        if prosody is not None and len(prosody) != len(remapped):
            raise ValueError(f"Line {number}: prosody length differs from phoneme IDs")
        language_id = entry.get("language_id")
        if language_id is None:
            # The training loader reads a null or absent language_id as 0.
            language_id = 0
        language = old_languages.get(language_id)
        if language is None:
            raise ValueError(
                f"Line {number}: language ID {language_id!r} is not in the input "
                f"dataset's language_id_map {sorted(old_languages.items())}"
            )
        if language not in new_languages:
            raise ValueError(
                f"Line {number}: language {language!r} is absent from the base"
            )
        entry["phoneme_ids"] = remapped
        entry["language_id"] = new_languages[language]
        entry.pop("speaker_embedding_path", None)
        entry.pop("speaker_id", None)
        for key in ["audio_norm_path", "audio_spec_path"]:
            # preprocess wrote paths relative to its working directory when
            # given a relative --output-dir (it now writes absolute paths);
            # older prepared datasets use dataset-relative paths.
            candidates = {(source / entry[key]).resolve(), Path(entry[key]).resolve()}
            matches = [path for path in candidates if path.is_file()]
            if not matches:
                raise ValueError(f"Line {number}: missing cache {entry[key]}")
            if len(matches) != 1:
                raise ValueError(
                    f"Line {number}: ambiguous cache {entry[key]}; use an absolute path"
                )
            path = matches[0]
            entry[key] = str(path)
        entries.append(entry)
    if not entries:
        raise ValueError("Input dataset is empty")
    # Validate every utterance before creating an output or writing files.
    output.mkdir(parents=True)
    base.update(num_speakers=1, speaker_id_map={}, dataset=output.name)
    (output / "config.json").write_text(
        json.dumps(base, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "dataset.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in entries),
        encoding="utf-8",
    )
    return len(entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--base-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        count = prepare(args.input_dir, args.base_config, args.output_dir)
    except (ValueError, FileExistsError) as exc:
        sys.exit(f"error: {exc}")
    print(json.dumps({"utterances": count}))


if __name__ == "__main__":
    main()
