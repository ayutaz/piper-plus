# Custom Dictionary

## Overview

A custom dictionary replaces words in the input text with a reading before
G2P runs. It is meant for technical terms, product names and acronyms that the
Japanese G2P would otherwise read letter by letter or wrongly:

```bash
echo "DockerとGitHubを使います" | ./bin/piper-plus --model ja_model.onnx --custom-dict my_dict.json -f output.wav
```

The Python, Rust, Go, C# and C++ runtimes (and the Kotlin/Android G2P, which
uses the C++ implementation through the C API) read the same dictionary
files and apply them with the same rules. In Python there are two
implementations: `piper_plus_g2p.custom_dict.CustomDictionary` (the G2P
package and training preprocessing) and
`piper_plus.phonemize.japanese.CustomDictionary` in the runtime package,
which mirrors it so `piper-plus` needs no `piper-plus-g2p` dependency. The
runtime one also still reads the older `{"replacements": {"word": "reading"}}`
file, whose words are priority-5 entries under the same rules. For an
OpenJTalk (Japanese-only) model, the Python runtime applies
`data/dictionaries/user_custom_dict.json` when it finds that file above the
package (a repository checkout; wheels do not ship it). The Python runtime CLI
(`python -m piper_plus --custom-dict FILE`, repeatable) loads only the given
files into this runtime `CustomDictionary` and stops with an error on a
missing, oversized or non-JSON file. The npm `@piper-plus/g2p`
`CustomDictionary` is a different dictionary: it maps words to phoneme tokens
and is not covered here.

## File formats

### JSON v1.0

```json
{
  "version": "1.0",
  "entries": {
    "Docker": "ドッカー",
    "API": "エーピーアイ"
  }
}
```

Every entry has priority 5.

### JSON v2.0

```json
{
  "version": "2.0",
  "entries": {
    "// cloud services": "",
    "API": {"pronunciation": "エーピーアイ", "priority": 9},
    "GPU": {"pronunciation": "ジーピーユー"},
    "CPU": "シーピーユー"
  }
}
```

- `priority` is optional and defaults to 5.
- A plain string value is accepted, with priority 5.
- A key that starts with `//` is a comment and is skipped.

### TSV (C# only)

```text
# technical terms
AI	エーアイ
C++	シープラスプラス
```

One `key<TAB>reading` per line, priority 5. Empty lines and lines that start
with `#` are skipped. The C# runtime reads a file as JSON when its name ends
with `.json` and as TSV otherwise.

## Matching rules

| Rule | Example |
|---|---|
| A key that contains any non-ASCII character is replaced wherever it occurs. | `APIキー` is replaced in `新APIキーです` and in `myAPIキー`. |
| An ASCII-only key is replaced only when the character before it and the character after it are not ASCII letters or digits (`[A-Za-z0-9]`). Japanese text, punctuation, `_` and the ends of the text are all boundaries. | `AI` is replaced in `AIです`, `「AI」` and `AI_model`, not in `RAID`, `OpenAI` or `AI2`. `C++` is replaced in `C++ is fast`, not in `C++17`. |
| A key with both upper- and lower-case letters matches only that spelling. Any other key matches in any case. | `GitHub` does not match `github`; `API` matches `api` and `Api`. |
| Case-sensitive keys are applied first, then case-insensitive keys. Within each group, longer keys go first; length is counted in characters (code points), not bytes. | With `API` and `APIキー`, `APIキーとAPI` becomes `エーピーアイキーとエーピーアイ`. |
| When two case-insensitive entries have the same key (compared in lower case), the later one replaces the earlier one only if its priority is higher. | With the same priority, the dictionary loaded first wins. |

Replacements are applied one key after another, so a later key can match
text produced by an earlier replacement. Not specified, and different between
runtimes: which of two equally long keys is applied first, and which of two
entries with the same mixed-case key wins. Avoid dictionaries whose result
depends on either.

## Parity fixture

`tests/fixtures/dictionary/apply_cases.json` holds dictionaries, inputs and
the expected output. It is generated from the Python implementation
(`src/python/g2p/piper_plus_g2p/custom_dict.py`) by
`scripts/regenerate_custom_dict_fixture.py`, and the Python (G2P package and
runtime), Rust, Go, C# and C++ tests compare their output with it. After changing the Python rules or
adding a case, regenerate it:

```bash
uv run python scripts/regenerate_custom_dict_fixture.py
```

`--check` (run by pre-commit and the Parity Hub workflow) fails when the
fixture is out of date or a runtime test no longer reads it.
