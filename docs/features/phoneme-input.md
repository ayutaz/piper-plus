# Phoneme Input Feature

## Overview

The phoneme input feature allows users to directly specify phonemes using the `[[ phonemes ]]` notation within their text input. This provides fine-grained control over pronunciation, which is especially useful for:

- Proper names with specific pronunciations
- Technical terms or acronyms
- Non-standard pronunciations
- Mixed language content

## Usage

### Basic Syntax

Wrap phonemes in double square brackets:

These examples use the C++ CLI and a local piper-plus model with the matching
language and phoneme inventory. Replace `model.onnx` with your downloaded model
and keep its companion config. Upstream Piper/eSpeak models such as
`en_US-lessac-medium.onnx` are not interchangeable with piper-plus models; see
the [model guide](../guides/development/pretrained-models.md).

```bash
echo "A [[ t ɛ s t ]]" | piper-plus --model model.onnx --language en -f output.wav
```

The C++ CLI reads `[[ ]]` and `--raw-phonemes` input with one rule for
OpenJTalk and multilingual models (#1011), as the C# runtime does. For each
space-separated token:

1. `pau` and `_` become the pause `_`.
2. A token listed in `pua.json` (`ch`, `ky`, `N_m`, `a:`, `?!`, `tɕ`,
   `tone1`, `ɔɪ`, `tʃ`, ...) becomes its PUA symbol (see the tables below)
   if the model's `phoneme_id_map` has that symbol. If it does not, the token
   is split into its characters, with a warning.
3. A single character (`a`, `N`, `ə`, or a PUA character written directly) is
   kept as it is.
4. Any other token is split into its characters, with a warning.

A multi-character token is looked up in `pua.json` whatever the language of
the text around it. `aɪ` and `oʊ` are the Chinese PUA symbols (U+E028,
U+E02B), and `iː` and `uː` are the Swedish ones (U+E059, U+E060). The English
G2P sends one symbol per character, so write English phonemes separated by
spaces, `a ɪ` and `i ː`, to get the same symbols the model was trained on.
Use the [Rust encoder API](#rust-ipa-directly-to-model-ids) when a
transcription should be segmented against the model's own vocabulary.

### Runtime support

| Runtime | `[[ ]]` in text | Where |
|---------|-----------------|-------|
| C++ | Yes | CLI text input (`--raw-phonemes` reads the same tokens, see [below](#raw-phoneme-input---raw-phonemes)) |
| C# | Yes | CLI `--text` and `--streaming` sentences (`--raw-phonemes` reads the same tokens, see [below](#raw-phoneme-input---raw-phonemes)) |
| Go | Yes (#1087) | `Voice.Synthesize`, so the CLI and `serve` read it too (the CLI has no `--raw-phonemes`) |
| Python runtime | Yes (#1087) | `PiperVoice.phonemize`, so `synthesize`, `synthesize_stream_raw`, the CLI and the HTTP server read it too |
| Rust | No | Text is phonemized as is; use [`PiperEncoder::encode_ipa`](#rust-ipa-directly-to-model-ids) for IPA |
| WASM / npm | No | Text is phonemized as is |

An utterance with `[[ ]]` is one inference. Text segments are phonemized as
usual and `[[ ]]` segments add their phonemes with zero prosody; the joined
phonemes get one BOS and one EOS in the layout the model was trained on
(OpenJTalk models: no PAD; multilingual models: a PAD after each phoneme).
The EOS is the one the text ends with (a question's `?`), or `$` when the
utterance ends with `[[ ]]`. A `^` that starts the utterance and a `$` that
ends it are that BOS and EOS, not phonemes written a second time: on an
OpenJTalk model `[[ ^ o i $ ]]` is `^ o i $`, and on a multilingual model
`[[ ^ o i $ ]]` is `^ _ o _ i _ $`, the same IDs as `[[ o i ]]`. Before
#1015 the C++ runtime made each `[[ ]]` block and each text segment its own
inference, so `[[ o i ]]` on an OpenJTalk model had no BOS or EOS, and a `^`
or `$` written for a multilingual model came on top of the ones it adds.
A `[[ ]]` with no phoneme of the model is the frame alone (`^ $` /
`^ _ $`), which the C++ and C# runtimes synthesize as `PiperVoice` does.

Sentence splitting never cuts a `[[ ]]` block, even when its phonemes hold a
terminator (`[[ k a ? ]]`, `[[ t . a ]]`): `こんにちは。[[ k a ? ]] です。` is
the two sentences `こんにちは。` and `[[ k a ? ]] です。` in every runtime,
Rust and WASM included (`inline_phoneme_blocks` in
`docs/spec/text-splitter-contract.toml`, #1016). A `[[` without a closing `]]`
is text and is split like text.

The segmenting, the token rule above and the joined IDs are pinned by
`tests/fixtures/phoneme_input/inline_cases.json`, which the C++, C#, Go and
Python runtime tests all read, so a runtime that drifts fails its own CI.

### Raw phoneme input (`--raw-phonemes`)

The C++ and C# CLIs read each stdin line of `--raw-phonemes` as one
utterance, the same as a line that is only `[[ line ]]`: the tokens above,
framed in the layout the model was trained on (#1015, #1088).

| Model `phoneme_type` | Input line | Phoneme IDs |
|---|---|---|
| `openjtalk` | `o i` | `^ o i $` (BOS, IDs, EOS, no PAD) |
| `openjtalk` | `^ o i $` | `^ o i $` (a BOS or EOS you write is not added again) |
| `openjtalk` | `k a ?` / `o ?!` | `^ k a ?` / `^ o ?!` (a line that ends with `$`, `?`, `?!`, `?.` or `?~` keeps it as the EOS) |
| `multilingual` / `bilingual` | `t pau ɛ` | `^ _ t _ _ ɛ _ $` (BOS, PAD, each ID followed by PAD except a PAD, `$`) |
| `multilingual` / `bilingual` | `^ o i $` | `^ _ o _ i _ $` (a `^` the line starts with and a `$` it ends with are not added again; a final `?` is a phoneme and stays: `o ?` gives `^ _ o _ ? _ $`) |
| any | a line with no token of the model (`Q`) | the frame alone: `^ $` (`openjtalk`) / `^ _ $` (multilingual), synthesized like `[[ Q ]]` |
| any | an empty line or white space only | no utterance: the line is skipped and nothing is written, as the CLIs skip a blank text line (`raw_blank_lines` in the fixture) |

Write only the phonemes; the CLI adds the BOS, EOS and PAD. Before #1015 the
C# CLI passed the token IDs with no BOS, EOS or PAD, and the C++ CLI added no
BOS or EOS for an `openjtalk` model. These IDs are pinned by `raw_cases` in
the same fixture, read by the C++ and C# tests. The Go and Python CLIs have no
`--raw-phonemes`; Go's `phonemize.ParseRawPhonemes` only splits a line into
tokens and assigns no IDs.

### Examples

> **Note:** piper-plus は eSpeak-ng に依存しません。以下の eSpeak 音素形式はレガシー互換のための参考情報です。piper-plus の G2P パイプライン (`piper-plus-g2p`) は独自の IPA ベース音素を使用します。

#### English (IPA overrides)

```text
# Custom pronunciation for a name
My name is [[ d ʒ ɒ n ]] (John)

# Technical acronym
The [[ a ɪ d i ː i ː ]] (IDE) is ready
```

#### Japanese (OpenJTalk phonemes)

These work with an OpenJTalk model (`phoneme_type` `openjtalk`) and with a
multilingual model that includes Japanese. `ky` is sent as its PUA symbol
(U+E006), as the OpenJTalk G2P sends it.

```bash
# Hiragana with custom reading
echo "今日は [[ ky o o w a ]] いい天気です" | piper-plus --model model.onnx --language ja -f weather.wav

# Foreign name in katakana context
echo "私は [[ m a i k u r u ]] です" | piper-plus --model model.onnx --language ja -f michael.wav
```

### Phoneme Systems

> **Note:** piper-plus は eSpeak-ng に依存しません。以下の eSpeak 音素形式はレガシー互換のための参考情報です。piper-plus の G2P パイプライン (`piper-plus-g2p`) は独自の IPA ベース音素を使用します。

#### Legacy eSpeak-ng reference

- Uses IPA (International Phonetic Alphabet) symbols
- Space-separated phonemes
- Common symbols: `ə` (schwa), `ɪ` (near-close front unrounded), `ʊ` (near-close back rounded)
- Reference: [eSpeak-ng Phoneme Documentation](https://github.com/espeak-ng/espeak-ng/blob/master/docs/phonemes.md)

#### OpenJTalk (Japanese)

- Uses romanized Japanese phonemes
- Space-separated
- Multi-character phonemes supported: `ky`, `sh`, `ch`, `ts`, etc. The C++
  CLI sends each of them as one PUA symbol (see
  [Japanese Multi-Character Phonemes](#japanese-multi-character-phonemes)),
  for both `[[ ]]` and `--raw-phonemes`
- Special phonemes:
  - `N` - moraic nasal (ん); `N_m` / `N_n` / `N_ng` / `N_uvular` select the
    variant explicitly
  - `cl` - geminate (っ)
  - `_` - pause (the C++ parser also reads `pau` as `_`)

#### Chinese (pypinyin-based IPA)

```text
# Mandarin with tone markers
今天 [[ tɕ in tone1 tʰ iɛn tone1 ]] 很好

# Pinyin "拼音"
[[ pʰ in tone1 i in tone1 ]]
```

#### Spanish (rule-based IPA)

```text
# Standard greeting
[[ ˈ o l a ]]

# Mixed text and phoneme override
Buenos [[ d i a s ]]
```

#### Portuguese (Brazilian IPA)

```text
# "obrigado" with nasal vowel
[[ o b ɾ i ɡ a d u ]]

# Nasal vowel example: "bom"
[[ b õ ]]
```

#### French (rule-based IPA)

```text
# "bonjour"
[[ b ɔ̃ ʒ u ʁ ]]

# Nasal vowel example: "vin blanc"
[[ v ɛ̃ b l ɑ̃ ]]
```

### Phoneme System Details

#### pypinyin IPA (Chinese / Mandarin)

- Uses pypinyin for character-to-pinyin conversion, then maps to IPA
- Space-separated IPA tokens
- Tone markers appended after each syllable: `tone1` through `tone5`
- Aspirated consonants use IPA superscript h: `pʰ`, `tʰ`, `kʰ`, `tɕʰ`, `tʂʰ`, `tsʰ`
- Compound finals are single tokens: `aɪ` (ai), `aʊ` (ao), `iɛn` (ian), `uan` (uan), etc.
- The close front rounded vowel (pinyin u) is represented as `y_vowel` to avoid collision with the Japanese glide `y`
- Tone sandhi is applied automatically by the phonemizer (e.g. T3+T3 -> T2+T3)

**Initials (consonants):**

| Pinyin | IPA     | Description                              |
|--------|---------|------------------------------------------|
| b      | p       | Voiceless bilabial (unaspirated)         |
| p      | pʰ      | Aspirated bilabial                       |
| d      | t       | Voiceless alveolar (unaspirated)         |
| t      | tʰ      | Aspirated alveolar                       |
| g      | k       | Voiceless velar (unaspirated)            |
| k      | kʰ      | Aspirated velar                          |
| j      | tɕ      | Voiceless alveolo-palatal affricate      |
| q      | tɕʰ     | Aspirated alveolo-palatal affricate      |
| x      | ɕ       | Voiceless alveolo-palatal fricative      |
| zh     | tʂ      | Voiceless retroflex affricate            |
| ch     | tʂʰ     | Aspirated retroflex affricate            |
| sh     | ʂ       | Voiceless retroflex fricative            |
| r      | ɻ       | Voiced retroflex approximant             |
| z      | ts      | Voiceless alveolar affricate             |
| c      | tsʰ     | Aspirated alveolar affricate             |
| h      | x       | Voiceless velar fricative                |
| m/n/l/f/s | m/n/l/f/s | Same as IPA                          |

**Finals (vowels and compound finals):**

| Pinyin | IPA     | Description                              |
|--------|---------|------------------------------------------|
| a      | a       | Open central vowel                       |
| o      | o       | Close-mid back rounded                   |
| e      | ɤ       | Close-mid back unrounded                 |
| i      | i       | Close front unrounded                    |
| u      | u       | Close back rounded                       |
| u (after j/q/x) | y_vowel | Close front rounded              |
| ai     | aɪ      | Diphthong                                |
| ei     | eɪ      | Diphthong                                |
| ao     | aʊ      | Diphthong                                |
| ou     | oʊ      | Diphthong                                |
| er     | ɚ       | Rhotacized schwa                         |

**Tone markers:**

| Marker | Tone      | Description     |
|--------|-----------|-----------------|
| tone1  | 阴平 (˥)  | High level      |
| tone2  | 阳平 (˧˥) | Rising          |
| tone3  | 上声 (˨˩˦)| Dipping         |
| tone4  | 去声 (˥˩) | Falling         |
| tone5  | 轻声      | Neutral tone    |

#### Rule-based IPA (Spanish)

- Uses IPA directly with rule-based grapheme-to-phoneme conversion
- Latin American pronunciation by default (seseo: c/z before e/i -> s, yeismo: ll/y -> ʝ)
- Space-separated IPA phonemes
- Stress marker `ˈ` placed before the stressed vowel
- Allophonic variation is captured: b/v -> β (intervocalic), d -> ð (intervocalic), g -> ɣ (intervocalic)

**Consonant phonemes:**

| Phoneme | Description                                | Example          |
|---------|--------------------------------------------|------------------|
| p       | Voiceless bilabial plosive                 | padre            |
| b       | Voiced bilabial plosive (initial/post-nasal)| bien            |
| β       | Bilabial fricative (intervocalic b/v)      | haber, ave       |
| t       | Voiceless alveolar plosive                 | tres             |
| d       | Voiced alveolar plosive (initial/post-nasal)| donde           |
| ð       | Dental fricative (intervocalic d)          | todo             |
| k       | Voiceless velar plosive                    | casa             |
| ɡ       | Voiced velar plosive (initial/post-nasal)  | gato             |
| ɣ       | Velar fricative (intervocalic g)           | agua             |
| tʃ      | Voiceless postalveolar affricate           | chico            |
| f       | Voiceless labiodental fricative            | fuego            |
| s       | Voiceless alveolar fricative               | sol, casa, zona  |
| x       | Voiceless velar fricative                  | jardín, gente    |
| ʝ       | Palatal fricative (y, ll)                  | yo, calle        |
| m       | Bilabial nasal                             | mesa             |
| n       | Alveolar nasal                             | no               |
| ɲ       | Palatal nasal (n)                          | año              |
| l       | Alveolar lateral                           | luz              |
| ɾ       | Alveolar tap (single r)                    | pero, caro       |
| rr      | Alveolar trill (rr, initial r)             | perro, rosa      |
| w       | Labio-velar approximant                    | hueso            |

**Vowel phonemes:**

| Phoneme | Description                                | Example          |
|---------|--------------------------------------------|------------------|
| a       | Open central vowel                         | casa             |
| e       | Close-mid front unrounded                  | mesa             |
| i       | Close front unrounded                      | si               |
| o       | Close-mid back rounded                     | todo             |
| u       | Close back rounded                         | tu               |

#### Rule-based IPA (Brazilian Portuguese)

- Uses IPA with rule-based grapheme-to-phoneme conversion
- Brazilian Portuguese pronunciation (carioca-style)
- T/D palatalization: t before i -> tʃ, d before i -> dʒ, also applies to unstressed final -e
- Nasal vowels: vowel + n/m before consonant or word-end produces a nasal vowel
- Coda-l vocalization: l in syllable coda -> w (e.g. Brasil -> [bɾaziw])
- Unstressed final vowel reduction: -e -> i, -o -> u

> **European Portuguese (`pt-PT` / `pt-pt`)** is supported by the same
> `PortuguesePhonemizer` class via `Dialect.EU`. Five EU-specific
> post-processing rules differentiate from BR (palatalisation suppression,
> final-e reduction, final-s shibilation, coda-l velarisation, r-realization)
> and introduce two IPA-only codepoints: `ɨ` (close central unrounded vowel)
> and `ɫ` (velarised lateral). Spec: `docs/spec/pt-dialect-contract.toml`.

**Consonant phonemes:**

| Phoneme | Description                                | Example              |
|---------|--------------------------------------------|----------------------|
| p       | Voiceless bilabial plosive                 | pai                  |
| b       | Voiced bilabial plosive                    | bom                  |
| t       | Voiceless alveolar plosive                 | tudo                 |
| tʃ      | Voiceless postalveolar affricate (ti, te#) | tipo, gente          |
| d       | Voiced alveolar plosive                    | dado                 |
| dʒ      | Voiced postalveolar affricate (di, de#)    | dia, cidade          |
| k       | Voiceless velar plosive                    | casa                 |
| ɡ       | Voiced velar plosive                       | gato                 |
| f       | Voiceless labiodental fricative            | fogo                 |
| v       | Voiced labiodental fricative               | voz                  |
| s       | Voiceless alveolar fricative               | sol, ssc             |
| z       | Voiced alveolar fricative (intervocalic s) | casa, zero           |
| ʃ       | Voiceless postalveolar fricative           | xadrez, chave        |
| ʒ       | Voiced postalveolar fricative              | gente, janela        |
| ʁ       | Uvular fricative (rr, initial/coda r)      | carro, rio, mar      |
| ɾ       | Alveolar tap (intervocalic r)              | caro, para           |
| m       | Bilabial nasal                             | mesa                 |
| n       | Alveolar nasal                             | no                   |
| ɲ       | Palatal nasal (nh)                         | banho                |
| l       | Alveolar lateral (onset only)              | lua                  |
| ʎ       | Palatal lateral (lh)                       | filho                |
| w       | Labio-velar approximant (coda l, ou)       | Brasil, ouro         |

**Vowel phonemes (oral):**

| Phoneme | Description                                | Example              |
|---------|--------------------------------------------|----------------------|
| a       | Open central vowel                         | casa                 |
| e       | Close-mid front unrounded                  | mesa                 |
| ɛ       | Open-mid front unrounded (acute accent)    | cafe                 |
| i       | Close front unrounded                      | vida                 |
| o       | Close-mid back rounded                     | bolo                 |
| ɔ       | Open-mid back rounded (acute accent)       | avó                  |
| u       | Close back rounded                         | tu                   |

**Nasal vowels:**

| Phoneme | Description                                | Example              |
|---------|--------------------------------------------|----------------------|
| ã       | Nasalized a                                | mão, cã              |
| ẽ       | Nasalized e                                | bem, tem             |
| ĩ       | Nasalized i                                | sim, fim             |
| õ       | Nasalized o                                | bom, som             |
| ũ       | Nasalized u                                | um, algum            |

#### Rule-based IPA (French)

- Uses IPA with rule-based grapheme-to-phoneme conversion
- No external G2P engine required
- Nasal vowels: vowel + n/m before consonant or word-end produces a nasal vowel
- The close front rounded vowel [y] (u, u, u) is represented as `y_vowel` (same PUA mapping as Chinese u)
- Silent letters: final consonants (d, g, h, m, n, p, s, t, x, z) are typically silent
- Liaison and elision are handled at the word boundary level

**Consonant phonemes:**

| Phoneme | Description                                | Example              |
|---------|--------------------------------------------|----------------------|
| p       | Voiceless bilabial plosive                 | papa                 |
| b       | Voiced bilabial plosive                    | bon                  |
| t       | Voiceless alveolar plosive                 | tout                 |
| d       | Voiced alveolar plosive                    | dans                 |
| k       | Voiceless velar plosive                    | quand, cas           |
| ɡ       | Voiced velar plosive                       | gare                 |
| f       | Voiceless labiodental fricative            | fin, photo           |
| v       | Voiced labiodental fricative               | vin                  |
| s       | Voiceless alveolar fricative               | sol, ce              |
| z       | Voiced alveolar fricative (intervocalic s) | maison, zero         |
| ʃ       | Voiceless postalveolar fricative (ch)      | chat, chien          |
| ʒ       | Voiced postalveolar fricative (j, ge/gi)   | je, rouge            |
| ʁ       | Uvular fricative (French r)                | rouge, mer           |
| m       | Bilabial nasal                             | moi                  |
| n       | Alveolar nasal                             | non                  |
| ɲ       | Palatal nasal (gn)                         | montagne             |
| l       | Alveolar lateral                           | lune                 |
| j       | Palatal approximant                        | yeux, fille          |
| w       | Labio-velar approximant                    | oui, oiseau          |
| ɥ       | Labio-palatal approximant (u before i)     | nuit, lui            |

**Vowel phonemes (oral):**

| Phoneme  | Description                               | Example              |
|----------|-------------------------------------------|----------------------|
| a        | Open central vowel                        | patte, la            |
| e        | Close-mid front unrounded                 | ete, parler          |
| ɛ        | Open-mid front unrounded                  | pere, lait           |
| i        | Close front unrounded                     | ici, vie             |
| o        | Close-mid back rounded                    | mot, beau            |
| ɔ        | Open-mid back rounded                     | porte, or            |
| u        | Close back rounded                        | ou, pour             |
| y_vowel  | Close front rounded [y]                   | lune, tu, vu         |
| ə        | Schwa (e muet)                            | le, de               |
| ø        | Close-mid front rounded (eu closed)       | peu, jeu             |
| œ        | Open-mid front rounded (eu open)          | peur, fleur          |

**Nasal vowels:**

| Phoneme | Description                                | Example              |
|---------|--------------------------------------------|----------------------|
| ɛ̃       | Nasal open-mid front unrounded             | vin, pain, bain      |
| ɑ̃       | Nasal open back unrounded                  | France, temps, an    |
| ɔ̃       | Nasal open-mid back rounded                | bon, nom, son        |

### Advanced Usage

#### Mixed Text and Phonemes

```text
# English with specific pronunciation hints
The word 'read' can be [[ r i ː d ]] or [[ r ɛ d ]]
```

```bash
# Japanese with furigana-like pronunciation
echo "漢字[[ k a N j i ]]の読み方" | piper-plus --model model.onnx --language ja -f kanji.wav
```

#### Multiple Phoneme Segments

```text
Say [[ h ə l o ʊ ]] and [[ g ʊ d b a ɪ ]]
```

## Implementation Details

### Rust: IPA directly to model IDs

The Rust `piper-plus-g2p` crate provides `PiperEncoder::encode_ipa` for the
current Rust runtime for applications that already have an IPA transcription. It does not require
a natural-language phonemizer or language registration. Load `phoneme_id_map`
from the target model's config, create a `PiperEncoder`, and call
`encoder.encode_ipa("ka")` to obtain IDs with BOS/EOS/PAD inserted.

Unlike the space-separated `[[ ... ]]` notation above, this API accepts a
continuous transcription: spaces are actual model word-boundary symbols, not
phoneme separators. It uses the model's supported vocabulary with longest-match
segmentation and fails on unsupported symbols. PUA aliases are used only if
the target model contains their encoded keys. Explicit token arrays remain
available via `PiperEncoder::encode` when segmentation is ambiguous.

This Rust API does not extend the CLI's `[[ ... ]]` parser or the C FFI. See the
[Rust crate README](../../src/rust/piper-plus-g2p/README.md)
for examples, Unicode/notation restrictions, and constructed-language limits.

### Text Processing Flow

1. Input text is parsed for `[[ phonemes ]]` patterns
2. Text is split into segments (regular text and phoneme sections)
3. Regular text segments are phonemized normally
4. Phoneme segments are parsed directly
5. All segments are combined for synthesis

### Japanese Multi-Character Phonemes

Japanese phonemes like `ky`, `sh`, `ts` are automatically mapped to Private Use Area (PUA) Unicode codepoints for consistency with the training data:

| Phoneme    | PUA Codepoint | Description                    |
|------------|---------------|--------------------------------|
| a:         | U+E000        | Long vowel                     |
| i:         | U+E001        | Long vowel                     |
| u:         | U+E002        | Long vowel                     |
| e:         | U+E003        | Long vowel                     |
| o:         | U+E004        | Long vowel                     |
| cl         | U+E005        | Special consonant              |
| ky         | U+E006        | Palatalized consonant          |
| kw         | U+E007        | Palatalized consonant          |
| gy         | U+E008        | Palatalized consonant          |
| gw         | U+E009        | Palatalized consonant          |
| ty         | U+E00A        | Palatalized consonant          |
| dy         | U+E00B        | Palatalized consonant          |
| py         | U+E00C        | Palatalized consonant          |
| by         | U+E00D        | Palatalized consonant          |
| ch         | U+E00E        | Affricate                      |
| ts         | U+E00F        | Affricate                      |
| sh         | U+E010        | Special sound                  |
| zy         | U+E011        | Special sound                  |
| hy         | U+E012        | Special sound                  |
| ny         | U+E013        | Palatalized nasal              |
| my         | U+E014        | Palatalized nasal              |
| ry         | U+E015        | Palatalized liquid             |
| ?!         | U+E016        | Emphatic question marker       |
| ?.         | U+E017        | Neutral/rhetorical question    |
| ?~         | U+E018        | Tag question marker            |
| N_m        | U+E019        | N before m/b/p (bilabial)      |
| N_n        | U+E01A        | N before n/t/d/ts/ch (alveolar)|
| N_ng       | U+E01B        | N before k/g (velar)           |
| N_uvular   | U+E01C        | N at end or before vowels      |

### Chinese Multi-Character Phonemes

The shared G2P encoder maps Chinese aspirated consonants, compound finals and
tone markers to the PUA codepoints below. The C++ inline parser applies the
same mapping.

| Phoneme    | PUA Codepoint | Description                    |
|------------|---------------|--------------------------------|
| pʰ         | U+E020        | Aspirated bilabial (pinyin p)  |
| tʰ         | U+E021        | Aspirated alveolar (pinyin t)  |
| kʰ         | U+E022        | Aspirated velar (pinyin k)     |
| tɕ         | U+E023        | Alveolo-palatal affricate (pinyin j) |
| tɕʰ        | U+E024        | Aspirated alveolo-palatal (pinyin q) |
| tʂ         | U+E025        | Retroflex affricate (pinyin zh)|
| tʂʰ        | U+E026        | Aspirated retroflex (pinyin ch)|
| tsʰ        | U+E027        | Aspirated alveolar affricate (pinyin c) |
| aɪ         | U+E028        | Diphthong (pinyin ai)          |
| eɪ         | U+E029        | Diphthong (pinyin ei)          |
| aʊ         | U+E02A        | Diphthong (pinyin ao)          |
| oʊ         | U+E02B        | Diphthong (pinyin ou)          |
| an         | U+E02C        | Nasal final (pinyin an)        |
| ən         | U+E02D        | Nasal final (pinyin en)        |
| aŋ         | U+E02E        | Nasal final (pinyin ang)       |
| əŋ         | U+E02F        | Nasal final (pinyin eng)       |
| uŋ         | U+E030        | Nasal final (pinyin ong)       |
| ia         | U+E031        | i-compound final               |
| iɛ         | U+E032        | i-compound final               |
| iou        | U+E033        | i-compound final               |
| iaʊ        | U+E034        | i-compound final               |
| iɛn        | U+E035        | i-compound final               |
| in         | U+E036        | i-compound final               |
| iaŋ        | U+E037        | i-compound final               |
| iŋ         | U+E038        | i-compound final               |
| iuŋ        | U+E039        | i-compound final               |
| ua         | U+E03A        | u-compound final               |
| uo         | U+E03B        | u-compound final               |
| uaɪ        | U+E03C        | u-compound final               |
| ueɪ        | U+E03D        | u-compound final               |
| uan        | U+E03E        | u-compound final               |
| uən        | U+E03F        | u-compound final               |
| uaŋ        | U+E040        | u-compound final               |
| uəŋ        | U+E041        | u-compound final               |
| yɛ         | U+E042        | u-compound final               |
| yɛn        | U+E043        | u-compound final               |
| yn         | U+E044        | u-compound final               |
| ɻ̩          | U+E045        | Syllabic retroflex             |
| tone1      | U+E046        | High level tone                |
| tone2      | U+E047        | Rising tone                    |
| tone3      | U+E048        | Dipping tone                   |
| tone4      | U+E049        | Falling tone                   |
| tone5      | U+E04A        | Neutral tone                   |

### Shared Multi-Character Phonemes (ES / PT / FR)

These multi-character phonemes are shared across Spanish, Portuguese, and French:

| Phoneme    | PUA Codepoint | Used by   | Description                    |
|------------|---------------|-----------|--------------------------------|
| rr         | U+E01D        | ES        | Spanish trill r                |
| y_vowel    | U+E01E        | ZH, FR    | Close front rounded vowel [y]  |
| tʃ         | U+E054        | ES, PT    | Voiceless postalveolar affricate |
| dʒ         | U+E055        | PT        | Voiced postalveolar affricate  |
| ɛ̃          | U+E056        | FR        | Nasal front unrounded vowel    |
| ɑ̃          | U+E057        | FR        | Nasal back unrounded vowel     |
| ɔ̃          | U+E058        | FR        | Nasal back rounded vowel       |

### Limitations

1. Phoneme notation cannot be nested
2. Invalid phonemes may produce unexpected results
3. Phonemes must match the model's training phoneme set
4. Whitespace within `[[ ]]` is used to separate phonemes

## Troubleshooting

### Common Issues

1. **No audio output for phoneme sections**
   - Ensure phonemes match the expected format for your language
   - Check that phonemes are space-separated
   - Verify the model supports the phonemes used

2. **Japanese multi-character phonemes not working**
   - Use the exact romanization expected by OpenJTalk
   - Common mistakes: using `sha` instead of `sh a` (should be separate)

3. **Unexpected pronunciation**
   - Verify phoneme symbols are correct for the language
   - Check spacing between phonemes
   - Ensure UTF-8 encoding for special characters

### Debug Mode

Enable debug logging to see phoneme processing:

```bash
echo "Test [[ t ɛ s t ]]" | piper-plus --model model.onnx --debug -f test.wav
```

## See Also

- [Phoneme Mapping](../api-reference/phoneme-mapping.md) - Technical details on phoneme mapping
- [Japanese Model Training](../guides/training/training-guide.md#japanese-model-training) - Japanese-specific data format and preprocessing
- [Training Guide](../guides/training/training-guide.md) - Training models with custom phoneme sets
