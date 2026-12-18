# piper-plus-g2p

Multilingual G2P (Grapheme-to-Phoneme) for TTS. eSpeak-ng free. MIT licensed. 8 languages.

**Standalone package** — piper-plus TTS エンジンなしで G2P 単体として利用可能です。任意の TTS エンジンと組み合わせて使えます。

## Why piper-plus-g2p?

- **MIT licensed** -- no eSpeak-ng (GPL) dependency in your TTS pipeline
- **8 languages** -- JA, EN, ZH, KO, ES, FR, PT, SV with consistent IPA output
- **IPA-first design** -- returns pure IPA token sequences, ready for any TTS model

## Comparison

| | piper-plus-g2p | phonemizer | gruut | Misaki |
|---|---|---|---|---|
| License | MIT | GPL (eSpeak-ng) | MIT | Apache-2.0 |
| Languages | 8 | 100+ | 20+ | EN only |
| eSpeak-ng required | No | Yes | No | No |
| IPA output | Yes | Yes | Yes | Yes |

## Installation

```bash
pip install "piper-plus-g2p==0.4.0"       # Rule-based languages (ES, FR, PT, SV)
pip install "piper-plus-g2p[ja,en]==0.4.0" # Japanese + English
pip install "piper-plus-g2p[all]==0.4.0"   # All 8 languages
```

> **Note:** The `ja` extra requires `pyopenjtalk-plus`, which provides pre-built wheels for Linux, macOS, and Windows. See [pyopenjtalk-plus](https://pypi.org/project/pyopenjtalk-plus/) for platform details.
>
> The `ja` extra pins `pyopenjtalk-plus==0.4.1.post9`, the version the training environment and the bundled OpenJTalk dictionary use. Newer releases read some Japanese text differently (readings, devoicing, accents), so the phonemes would no longer match the training data. post9 has no wheel for Python 3.15, so 3.15 builds it from source (a C/C++ compiler and CMake are required). The bump procedure is in [docs/guides/development/pyopenjtalk-plus-upgrade.md](https://github.com/ayutaz/piper-plus/blob/dev/docs/guides/development/pyopenjtalk-plus-upgrade.md).

## Quick Start

```python
from piper_plus_g2p import get_phonemizer

ja = get_phonemizer("ja")
ja.phonemize("こんにちは")
# -> ["k", "o", "[", "N_n", "n", "i", "ch", "i", "w", "a"]

en = get_phonemizer("en")
en.phonemize("Hello world")
# -> ["h", "ə", "l", "ˈ", "o", "ʊ", " ", "w", "ˈ", "ɜ", "ː", "l", "d"]
```

## Supported Languages

| Language | Code | Extra | Backend | Notes |
|---|---|---|---|---|
| Japanese | `ja` | `piper-plus-g2p[ja]` | pyopenjtalk-plus | Context-dependent N variants, prosody info |
| English | `en` | `piper-plus-g2p[en]` | Bundled `g2p-en` 2.1.0 source | CMU-dict + neural fallback; Apache-2.0 / MIT notices included |
| Chinese | `zh` | `piper-plus-g2p[zh]` | pypinyin | Pinyin-to-IPA, ZH-EN code-switching (loanword pinyinisation) |
| Korean | `ko` | `piper-plus-g2p[ko]` | g2pk2 + python-mecab-ko | Linux / macOS with Python 3.11-3.12 (python-mecab-ko has no other wheels; on Windows g2pk2 needs the GPL-3.0 `eunjeon`) |
| Spanish | `es` | -- | Rule-based | No external dependency |
| French | `fr` | -- | Rule-based | No external dependency |
| Portuguese | `pt` | -- | Rule-based | No external dependency |
| Swedish | `sv` | -- | Rule-based | No external dependency |

## Advanced Usage

### Multilingual (Composite Language Code)

Pass a hyphen-joined code like `"ja-en-zh"` to `get_phonemizer` to
automatically create a `MultilingualPhonemizer`. Language detection is
Unicode-based, so mixed-script text is handled without explicit tagging.

```python
from piper_plus_g2p import get_phonemizer

multi = get_phonemizer("ja-en-zh")
tokens = multi.phonemize("こんにちは Hello 你好")
```

Version 0.3.1 bundles the reviewed English backend under a private
namespace; the `en` extra installs NumPy, NLTK, joblib and inflect, without
installing the external `g2p-en` distribution or its unused GPL `Distance`
dependency. The vendored namespace is an implementation detail, not a public
import path. The already published `piper-plus-g2p==0.3.0` wheel still has the
old dependency metadata. See the
[migration guide](../../../docs/migration/python-g2p-license.md) and
[third-party notices](THIRD_PARTY_LICENSES.md).

### ZH-EN Code-Switching (English Inside Chinese Context)

When an English token (acronym, brand, technical term) appears next
to a Chinese segment, ``MultilingualPhonemizer`` routes it through
``ChinesePhonemizer.phonemize_embedded_english`` so it is rendered as
Mandarin pinyin instead of US English -- matching how Chinese
speakers naturally pronounce inserted English words.

```python
from piper_plus_g2p import get_phonemizer

multi = get_phonemizer("zh-en")
multi.phonemize("请打开 GPS")          # GPS -> ji4-pi4-ai1-si4 (pinyin)
multi.phonemize("我喜欢用 Python 写代码")  # Python -> pai4-sen1
multi.phonemize("Hello world")        # No zh context -> bundled English backend
```

Custom overrides (acronym/loanword/letter_fallback) are loaded from a
JSON file shaped like the bundled ``data/zh_en_loanword.json``:

```python
from piper_plus_g2p.chinese import ChinesePhonemizer

zh = ChinesePhonemizer(zh_en_loanword_dict_paths="my_overrides.json")
zh.phonemize_embedded_english("MYORG")
```

### PiperEncoder

Converts IPA token lists into integer `phoneme_ids` for Piper ONNX models.

```python
from piper_plus_g2p.encode import PiperEncoder, get_phoneme_id_map

id_map = get_phoneme_id_map("ja")
encoder = PiperEncoder(id_map)
phoneme_ids = encoder.encode(["k", "o", "[", "N_n", "n", "i", "ch", "i", "w", "a"])
```

## Piper Model Compatibility

piper-plus-g2p produces phoneme tokens directly compatible with
[Piper TTS](https://github.com/rhasspy/piper) ONNX models. Use
`PiperEncoder` with the model's `phoneme_id_map` from `config.json`:

```python
import json
from piper_plus_g2p import get_phonemizer
from piper_plus_g2p.encode import PiperEncoder

with open("model/config.json") as f:
    config = json.load(f)

encoder = PiperEncoder(config["phoneme_id_map"])
phonemizer = get_phonemizer("ja")
tokens = phonemizer.phonemize("こんにちは")
phoneme_ids = encoder.encode(tokens)
# -> ready for ONNX inference
```

Use `strict=True` to raise errors on unknown tokens instead of silently
skipping them:

```python
encoder = PiperEncoder(config["phoneme_id_map"], strict=True)
```

## Cross-Platform Consistency

piper-plus-g2p is also available as:

- **Rust crate**: `piper-plus-g2p` on crates.io
- **Go module**: `github.com/ayutaz/piper-plus/src/go/phonemize`
- **npm package**: `@piper-plus/g2p` for browser/WASM

All three implementations share the same PUA mapping table and are
validated against a common test fixture.

## Requirements

- Python >= 3.11
- Language backends are installed via extras (see [Supported Languages](#supported-languages))

## License

MIT
