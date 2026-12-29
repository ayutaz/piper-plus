"""Map tokens the phoneme table lacks onto symbols it already has.

The multilingual G2P emits tokens that the built-in multilingual phoneme_id_map
(and the zs-v1 base) do not contain: the word-boundary space and the
punctuation of en/es/fr/pt/zh, pt ``ã``, es ``ʝ`` and fr ``ɥ``.  Training data
preparation drops them, so a model never sees a word boundary or a pause in
those languages.  Adding new symbols would change ``num_symbols`` (a model
fine-tuned from a base must keep the base's table) and grow the embedding, so
each token is mapped onto a symbol the table already has:

- space -> ``#`` (the Japanese accent-phrase boundary)
- ``, . ! ; : —`` -> ``_`` (the Japanese short pause; the pause gets no extra
  pad, so it becomes two pads in a row)
- ``ã`` -> ``ɐ̃`` (its IPA, already in the table), ``ʝ`` -> ``j``, ``ɥ`` -> ``y``

The aliases are opt-in and only for models trained with them.  They go into the
model config as extra ``phoneme_id_map`` keys pointing at existing ids, so a
runtime that looks tokens up in the config map (all of them do) produces the
ids training used, and ``num_symbols`` stays the same.  The config also gets
``phoneme_id_aliases`` (alias key -> canonical key) so that a runtime turning
ids back into names (phoneme timing) shows the canonical key, and refuses an
alias in ``--phoneme-silence`` (``,`` is the pad id there, so a silence after it
would follow every pad).  Contract: ``docs/spec/phoneme-alias-contract.toml``.

usage (re-encode an already prepared dataset from its stored ``phonemes``):
  python -m piper_train.tools.phoneme_aliases remap --jsonl IN --config IN \
      --out-jsonl OUT --out-config OUT [--report OUT.json]
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

from piper_plus_g2p.encode.pua import map_token


# raw token -> raw canonical token.  Keys and values go through map_token; the
# canonical value is looked up as the mapped key first and as written second
# (the built-in table stores ``ɐ̃`` as its PUA code point, the zs-v1 config as
# the two code points).
ALIASES: dict[str, str] = {
    " ": "#",
    ",": "_",
    ".": "_",
    "!": "_",
    ";": "_",
    ":": "_",
    "\u2014": "_",  # em dash
    "\u00e3": "\u0250\u0303",  # ã -> ɐ̃
    "\u029d": "j",  # ʝ
    "\u0265": "y",  # ɥ
}

CONFIG_KEY = "phoneme_id_aliases"


def _canonical_key(target: str, id_map: dict[str, list[int]]) -> str | None:
    for key in (map_token(target), target):
        if key in id_map:
            return key
    return None


def alias_table(id_map: dict[str, list[int]]) -> dict[str, str]:
    """Return ``{alias key: canonical key}`` for the aliases *id_map* can take.

    An alias is skipped when its key is already in the table (the token has its
    own id, as in the legacy 173-key maps) or when its canonical key is not
    (a single-language table without ``ɐ̃``).
    """
    table: dict[str, str] = {}
    for raw, target in ALIASES.items():
        key = map_token(raw)
        if key in id_map:
            continue
        canonical = _canonical_key(target, id_map)
        if canonical is None:
            continue
        table[key] = canonical
    return table


def extend_id_map(
    id_map: dict[str, list[int]],
) -> tuple[dict[str, list[int]], dict[str, str]]:
    """Return *id_map* plus the alias keys, and the alias table.

    Every alias key points at the ids of its canonical key, so the set of ids
    (and ``num_symbols``) does not change.
    """
    table = alias_table(id_map)
    out = dict(id_map)
    for key, canonical in table.items():
        out[key] = list(id_map[canonical])
    return out, table


def apply_to_config(config: dict) -> dict[str, str]:
    """Add the aliases to *config* in place and return the alias table.

    ``num_symbols`` is kept (written from the original table when missing).
    Applying twice is a no-op: keys already listed as aliases are kept.
    """
    id_map = config["phoneme_id_map"]
    existing = dict(config.get(CONFIG_KEY) or {})
    base = {k: v for k, v in id_map.items() if k not in existing}
    new_map, table = extend_id_map(base)
    table = {**existing, **table}
    for key, canonical in existing.items():
        new_map[key] = list(base[canonical])
    if "num_symbols" not in config:
        config["num_symbols"] = max(i for ids in base.values() for i in ids) + 1
    config["phoneme_id_map"] = new_map
    config[CONFIG_KEY] = table
    return table


def canonical_keys(id_map: dict[str, list[int]], aliases: dict[str, str]) -> list[str]:
    """Keys of *id_map* that are not aliases, in the map's order."""
    return [k for k in id_map if k not in aliases]


def _encode(tokens, prosody, id_map, eos):
    pad = id_map.get("_", [0])
    ids: list[int] = list(id_map["^"]) + [pad[0]]
    pros: list = [None] * len(ids)
    for i, p in zip(tokens, prosody, strict=True):
        ids.append(i)
        pros.append(p)
        if i not in pad:
            ids.extend(pad)
            pros.extend([None] * len(pad))
    ids.extend(eos)
    pros.extend([None] * len(eos))
    return ids, pros


def remap_row(
    row: dict, old_map: dict[str, list[int]], new_map: dict[str, list[int]]
) -> dict:
    """Re-encode one dataset row with *new_map*; raise if *old_map* does not reproduce it."""
    phonemes = row.get("phonemes") or []
    if not phonemes:
        return row
    pad = old_map.get("_", [0])
    old_ids: list[int] = []
    src: list[int] = []  # per old id: index of its token
    for k, tok in enumerate(phonemes):
        key = map_token(tok)
        if key in old_map:
            old_ids.extend(old_map[key])
            src.extend([k] * len(old_map[key]))
    stored = row["phoneme_ids"]
    # The EOS is '$', or the last token itself (rows ending in '?' use it as the EOS).
    for n_body, eos in ((len(old_ids), old_map["$"]), (len(old_ids) - 1, old_ids[-1:])):
        body = old_ids[:n_body]
        if _encode(body, [None] * len(body), old_map, eos)[0] == stored:
            break
    else:
        raise ValueError(
            f"row is not reproduced by the original map: {row.get('audio_path')}"
        )
    eos_token = None if n_body == len(old_ids) else src[-1]
    stored_pros = row.get("prosody_features") or [None] * len(stored)
    # prosody of each kept token, read at the position the old encoding put it
    tok_pros: dict[int, object] = {}
    pos = len(old_map["^"]) + 1
    for i, k in zip(body, src[:n_body], strict=True):
        tok_pros.setdefault(k, stored_pros[pos])
        pos += 1 + (0 if i in pad else len(pad))
    new_ids: list[int] = []
    new_pros: list = []
    for k, tok in enumerate(phonemes):
        if k == eos_token:
            break
        key = map_token(tok)
        if key in old_map:
            new_ids.extend(old_map[key])
            new_pros.extend([tok_pros[k]] * len(old_map[key]))
        elif key in new_map:
            new_ids.extend(new_map[key])
            new_pros.extend([None] * len(new_map[key]))
    ids, pros = _encode(new_ids, new_pros, new_map, eos)
    out = dict(row)
    out["phoneme_ids"] = ids
    if "prosody_features" in row:
        out["prosody_features"] = pros
    return out


def _open(path: Path, mode: str):
    if path.suffix == ".gz":
        return gzip.open(path, mode + "t", encoding="utf-8", newline="\n")
    return open(path, mode, encoding="utf-8", newline="\n")


def cmd_remap(a: argparse.Namespace) -> int:
    config = json.loads(a.config.read_text(encoding="utf-8"))
    if config.get(CONFIG_KEY):
        print(f"{a.config} already has {CONFIG_KEY}", file=sys.stderr)
        return 2
    old_map = dict(config["phoneme_id_map"])
    table = apply_to_config(config)
    new_map = config["phoneme_id_map"]
    max_ids = a.max_phoneme_ids
    rows = collections.Counter()
    changed = collections.Counter()
    over_old = collections.Counter()
    over_new = collections.Counter()
    added = collections.Counter()
    with _open(a.jsonl, "r") as fi, _open(a.out_jsonl, "w") as fo:
        for line in fi:
            if not line.strip():
                continue
            row = json.loads(line)
            lid = str(row.get("language_id", ""))
            out = remap_row(row, old_map, new_map)
            rows[lid] += 1
            if out["phoneme_ids"] != row["phoneme_ids"]:
                changed[lid] += 1
                for tok in row.get("phonemes") or []:
                    if map_token(tok) in table:
                        added[f"{lid} {tok!r}"] += 1
            over_old[lid] += len(row["phoneme_ids"]) > max_ids
            over_new[lid] += len(out["phoneme_ids"]) > max_ids
            fo.write(json.dumps(out, ensure_ascii=False) + "\n")
    a.out_config.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "rows": dict(rows),
        "changed": dict(changed),
        f"over_{max_ids}_before": dict(over_old),
        f"over_{max_ids}_after": dict(over_new),
        "alias_tokens_added": dict(added.most_common()),
        "aliases": table,
        "num_symbols": config.get("num_symbols"),
        "distinct_ids": len({i for ids in new_map.values() for i in ids}),
    }
    text = json.dumps(report, ensure_ascii=False, indent=1)
    if a.report:
        a.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("remap", help="re-encode a dataset jsonl with the alias map")
    r.add_argument("--jsonl", type=Path, required=True)
    r.add_argument("--config", type=Path, required=True)
    r.add_argument("--out-jsonl", type=Path, required=True)
    r.add_argument("--out-config", type=Path, required=True)
    r.add_argument("--report", type=Path)
    r.add_argument("--max-phoneme-ids", type=int, default=400)
    a = ap.parse_args(argv)
    return cmd_remap(a)


if __name__ == "__main__":
    sys.exit(main())
