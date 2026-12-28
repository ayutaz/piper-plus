# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `new Encoder(phonemeIdMap)` refuses a map value that is not an array of integer ids in [0, 2147483647], with the line the piper-plus runtimes give for that `config.json` value (`[config_file.wrong_dtype]` in `docs/spec/inference-input-contract.toml`): `piper-plus: config: wrong-dtype (phoneme_id_map["^"] is integer, expected array)`, `... (phoneme_id_map["a"][0] is string, expected integer)` or `piper-plus: config: out-of-range (...)`. A string value such as `"12"` was read as the ids of its characters (1 and 2), `true` as 1, and an array passed as the map was taken as one.

## [0.5.1] - Unreleased

Publish this version (tag `wasm-g2p-v0.5.1`) before the next `piper-plus` (npm): `piper-plus` takes it through its `^0.5.0` range, and its EU Portuguese, language-code and phoneme ID fixes need it (0.5.0 from the registry has none of them).

### Changed

- **`DictLoader` downloads the pyopenjtalk-plus 0.4.1.post9 dictionary by default (#1075)**: the default `dictUrl` was the r9y9 `open_jtalk_dic_utf_8-1.11.tar.gz` on GitHub Releases, which GitHub serves without CORS headers and whose `sys.dic` / `unk.dic` differ from the dictionary the Python training side and the C++ / C# / Rust runtimes use. It is now the pinned `pyopenjtalk_plus-0.4.1.post9.tar.gz` sdist on PyPI (`files.pythonhosted.org` answers with `Access-Control-Allow-Origin: *`; 25 MB), checked against SHA-256 `cdcb0746…`, and the eight files are read from its `pyopenjtalk/dictionary/` directory. Dictionaries already cached in IndexedDB are used as before; call `clearCache()` to fetch the post9 files. Custom `dictUrl` archives are unchanged.

### Fixed

- **`pt-BR` / `pt-br` / `pt-pt` are language codes (#1399)**: `G2P.create({ languages })` and the `language` option take the spellings of `docs/spec/pt-dialect-contract.toml` [language_codes]: `pt-BR` / `pt-br` read as `pt` (Brazilian) and `pt-pt` as `pt-PT` (European); the result's `language` is `pt` or `pt-PT`. They were rejected (`no valid languages specified` / `not initialised`). `types/index.d.ts` adds `pt-PT` to `Language` and a `LanguageCode` type for these inputs.
- **SSML follows the cross-runtime contract (#1080)**: numbers in `<break time>` and `<prosody rate>` must be strict decimals, so `5O0ms`, `500msx`, `1e3ms`, `200 ms` and `1.5x` are unparseable (0 ms / rate 1.0) instead of read by their prefix (`5O0ms` was 5 ms). One `<break>` is clamped to 60000 ms and a rate to 5.0. Detection skips leading Unicode White_Space (U+0085 now counts, U+FEFF no longer does) and accepts any White_Space character or `>` after `<speak`; attribute values (also `<break strength>`), text and the fallback text are trimmed of that set (U+001C..U+001F stay). The size limit counts Unicode code points instead of UTF-16 units, so up to 100000 astral characters are accepted (still a `RangeError` above). A document that is not well-formed XML falls back to its tag-stripped text as in the Python parser: `<speak><oops></speak>` gave an empty segment, and a mismatched end tag, text after `</speak>`, an undefined entity, an undeclared prefix or a duplicate attribute were read as markup; comments and CDATA no longer split a text segment, and the content of `<break>…</break>` is not read. New exports: `isSsmlEnvelope` (also in `@piper-plus/g2p/ssml` with `MAX_BREAK_MS`, `MAX_RATE`, `UNICODE_WHITE_SPACE`), and SSML type declarations in `types/index.d.ts`.
- **The SSML parse-error fallback strips tags in linear time**: `replace(/<[^>]*>/g, "")` retried at every `<` with no `>` after it, so `<speak>` followed by a run of `<` took about 5 s at the 100000 code point limit. The stripped text is unchanged.
- **pt-PT: a coda `s` / `l` before a word-internal `tʃ` / `dʒ` gets the European form**: `EuropeanPortugueseG2P` holds the affricates as one PUA codepoint (U+E054 / U+E055) and did not count them as consonants, so `estilo` / `festival` kept `s` for `ʃ` and `altitude` / `soltinho` kept `w` for `ɫ`, unlike the Python G2P. `test/test-pt-dialect-parity.js` compares BR and EU with the shared fixture `tests/fixtures/g2p/pt_dialect_parity.json`.
- **`language: ""` is no language (#1399)**: `phonemize`, `phonemizeWithProsody` and `encode` detect the language of the text for an empty `language`, as when it is left out. A combined code (`en-es`, `es-pt-PT`) is not a language code and throws `not initialised`. Tests pin both; the behaviour is the one 0.5.0 had.
- **Phoneme IDs are in the training layout (#1069)**: `Encoder` and `G2P.encode` write `BOS, PAD, (id, PAD)..., EOS` as the training side does. They left out the PAD after BOS, wrote a second PAD after a pause `_`, kept a PAD for a symbol missing from the map and padded a multi-ID symbol once. The IDs, and so the audio of a model fed by them, change; see the Encoder section of the README.
- **`G2P.phonemize` reads `pt-PT`**: `EuropeanPortugueseG2P#phonemize` returned a bare token array instead of `{ tokens, prosody }`, so `G2P.phonemize(text, { language: "pt-PT" })` threw on every text. It now returns `{ tokens, prosody }` (prosody all `null`) like `PortugueseG2P#phonemize`; code that used the array must read `.tokens`. `types/index.d.ts` now declares `EuropeanPortugueseG2P`.

## [0.5.0] - 2026-11-13

### Fixed

- **Control characters are stripped before a text is read**: a NUL or other control character inside a word split it in two (`ho\u0000la` read as `ho` + `la`), and a NUL inside `och` or a NEL between two words hid Swedish from the language detection. `G2P.phonemize`, `phonemizeWithProsody`, `detectLanguage` and `segmentText`, and `phonemize` / `phonemizeWithProsody` of every language class (and `ChineseG2P#phonemizeEmbeddedEnglish*`), now apply the rule every runtime shares (`docs/spec/input-sanitize-contract.toml`): `\n`, `\t` and `\r` stay, VT, FF and NEL become a space, every other control character is removed. The rule is exported as `stripControlChars`.
- **English is read with the CMU dictionary and g2p_en's normalization (Issue #828)**: the English G2P used a small built-in dictionary and spelling rules, so 45 English golden cases differed from Python (`brown`, `reading`, digits dropped). It now follows the Rust `EnglishPhonemizer` step by step: g2p_en's normalization (numbers, years, ordinals, `$` / `£`, decimals, accents, `i.e.` / `e.g.`, Unicode spaces, TweetTokenizer-style splitting; `src/en/normalize.js`), the CMU dictionary, the suffix fallback, splitting at `-` / `.` and CamelCase, and letter names for words nothing else reads. The dictionary (`data/cmudict_data.json`, 3.7 MB, byte-equal to `src/rust/piper-plus-g2p/data/`) is loaded lazily: `G2P.create()` awaits it only when `en` is enabled, Node reads it synchronously on first use, and in a browser the synchronous API throws until `await EnglishG2P#initialize()` (or `EnglishG2P.create()`). A dictionary can be passed as the `cmuDict` option. New exports: `loadCmuDict`, `isCmuDictLoaded`, `normalizeNumbers`, `normalizeAndTokenize`. `phonemizeWithProsody` now returns Python's English values (a2 = stress, a3 = phoneme count of the word) instead of zeros. `THIRD_PARTY_LICENSES.md` carries the CMU dictionary license. The package grows by about 0.9 MB packed (3.8 MB unpacked).
- **Chinese is read with the pinyin dictionary (Issue #829)**: the Chinese G2P passed text through character by character, so every Chinese golden case differed from Python. It now follows the Rust `ChinesePhonemizer` step by step: longest phrase match (2 to 8 characters) in `pinyin_phrases.json`, then `pinyin_single.json`, tone sandhi (third-tone runs, 一, 不), pinyin to IPA, erhua, and ZH-EN loanword reading of English next to Chinese (#384). `G2P` with language `zh` splits the text by script as Rust's `phonemize_with_language` does. The two dictionaries (2.7 MB, numeric tones, byte-equal to `src/rust/piper-plus-g2p/data/`) ship in `data/` and are loaded lazily: `G2P.create()` awaits them only when `zh` is enabled, and `new ChineseG2P()` without `initialize()` keeps the old character-by-character output. New exports: `loadPinyinDictionary`, `createPinyinDictionary`, `PinyinDictionary`, `isPinyinDictionaryLoaded`, the `pinyinDict` option, and `ChineseG2P#initialize` / `setPinyinDictionary`. `phonemizeWithProsody` now returns real tone and position values for Chinese. `data/zh_en_loanword.json` is now in `files` (it was imported but not published), and `THIRD_PARTY_LICENSES.md` carries the pypinyin MIT notice. The package grows from 78 kB to 834 kB packed (0.3 MB to 3.0 MB unpacked).
- **CJK punctuation is no longer Japanese (Issue #823)**: `UnicodeLanguageDetector` classified CJK punctuation (、。，！？「」 ...) and the fullwidth forms of ASCII symbols and digits as `ja` whenever Japanese was enabled, which split a Chinese sentence at every ， and 。 and put a Japanese segment between Chinese and an English word after a Chinese comma. These characters are now neutral and join the segment around them, as `docs/spec/cjk-punctuation-contract.toml` specifies for every runtime. Halfwidth katakana stays `ja` and fullwidth Latin letters stay Latin. `G2P` now rewrites them as ASCII (`，` → `,`, `、` → `,`, `。` → `.`, `３` → `3`, others → space) before an en / es / fr / pt / pt-PT / sv G2P sees the text, so `Hola，amigo！` reads like `Hola,amigo!` instead of losing its punctuation. The rewrite is exported as `normalizeCjkPunctuationForLatin`.
- **French elision and liaison follow Python (Issue #822)**: an elision clitic (`l'` `d'` `j'` `n'` `s'` `c'` `m'` `t'` `qu'`, straight or typographic apostrophe) is read together with the rest of the word, so `c'est` is `s ɛ s` instead of a lone `c` followed by `est`; every apostrophe used to be a word break. A liaison trigger (`les`, `nous`, `un`, `est`, `sont`, ...) ends with its linking consonant before a word starting with a vowel or h + vowel (`les amis`, `quand il`), but not across punctuation. A word is now made of the letters Python keeps; other characters are dropped.

### Added

- `encode()` and `encodeWithProsody()` return `droppedSymbols`: the tokens that had no entry in the phoneme ID map and were skipped, each listed once in first-seen order.

## [0.4.2] - 2026-08-28

### Fixed

- **Default Japanese dictionary download returned HTTP 404 (Issue #634)**: `DICT_TAR_GZ_URL` in `src/dict-loader.js` pointed at `ayutaz/piper-plus` release tag `dict-v1.0.0`, which does not exist. Any consumer that did not pass an explicit `dictUrl` therefore hit a 404 and Japanese G2P failed every time. The URL now matches the canonical source the Rust / C# / C++ runtimes already use (`r9y9/open_jtalk` v1.11.1); `DICT_SHA256` was already the checksum for that archive, so only the one line was wrong.
- **Package declared MIT but shipped no license text (Issue #640)**: `package.json` set `"license": "MIT"` while the published tarball contained no `LICENSE` file of any kind, which the MIT terms do not permit — the copyright and permission notice must accompany every copy. `LICENSE.md` is now included in `files`. The same change drops `dist/openjtalk.js` and `dist/openjtalk.wasm` from `files`: the Emscripten OpenJTalk build was retired in #301 and nothing has produced those artifacts since, so npm was silently discarding both entries and the tarball never contained a `dist/` directory at all.

## [0.4.1] - 2026-06-07

### Added

- **SSML public API root exports (`isSsml` / `parseSsml` / `SsmlParser`)**: these root re-exports already exist in `src/index.js`, but the registry's 0.4.0 predates them, so consumers importing from the main entry (e.g. `openjtalk-web`'s `synthesizeSsml`) hit `does not provide an export named 'isSsml'`. This 0.4.1 release ships those existing root exports to the registry (version bump only — no source / API change).

### Fixed

- **Swedish (sv) per-word language detection (Issue #539)**: Swedish words containing `å`/`ä`/`ö` (e.g. `så`, `och`, `för`, `är`) were misdetected as English. The Swedish LID is reworked from the previous char-level approach to a word-level post-pass with a **conservative policy** (strong indicators: `å`/`Å` or an exact match in a 46-word function-word list; `ä`/`ö` alone are NOT sufficient — shared with German/Finnish/loanwords). `UnicodeLanguageDetector` now loads the bundled `data/sv_function_words.json`, byte-identical to every other runtime mirror and enforced by a new cross-runtime sync gate.

## [0.3.0] - 2026-04-11

### Breaking Changes

- **JapaneseG2P**: `voiceData` is no longer required or accepted in `jaDict`. Pass `{ dictFiles }` only (matching `DictLoader.loadJaDict()` return value). Legacy `{ dictData }` is still accepted for backward compatibility.
- **DictLoader**: `includeVoice` and `voiceUrl` options removed from `loadJaDict()`. Return value no longer includes `voiceData`.
- **TypeScript types**: `voiceData` removed from `JaDictData`, `includeVoice`/`voiceUrl` removed from `DictLoadOptions`.
- **WASM ABI**: `_openjtalk_initialize()` now takes 1 parameter (dict path only), not 2.

### Removed

- HTS voice file dependency: `.htsvoice` files are no longer downloaded, cached, or referenced.
- `DEFAULT_VOICE_URL`, `VOICE_CACHE_KEY` constants from `dict-loader.js`.
- Voice-related validation in `JapaneseG2P._loadDict()`.

### Added

- Contract tests verifying voice-free initialization (`test-g2p-contract.js`).

## [0.2.0] - 2026-04-07

### Changed

- Published to npm as `@piper-plus/g2p` under `@piper-plus` Organization
- Korean G2P and Swedish G2P added

## [0.1.0] - 2026-04-01

### Added

- Initial release of `@piper-plus/g2p`
- IPA-first G2P API: `phonemize()` returns IPA token arrays (no PUA encoding)
- Japanese G2P via OpenJTalk WASM with prosody features (A1/A2/A3)
- English G2P with CMU-style rule-based conversion
- Chinese G2P with pinyin-based phonemization
- Spanish, French, Portuguese G2P (rule-based, zero external dependencies)
- `UnicodeLanguageDetector` for automatic language detection
- `Encoder` for Piper TTS-compatible phoneme ID encoding
- `CustomDictionary` for user-defined pronunciation overrides (JSON v1.0/v2.0)
- `DictLoader` for OpenJTalk dictionary management (download + IndexedDB cache)
- Per-language subpath exports (`@piper-plus/g2p/ja`, `@piper-plus/g2p/en`, etc.)

[Unreleased]: https://github.com/ayutaz/piper-plus/compare/wasm-g2p-v0.5.0...HEAD
[0.5.0]: https://github.com/ayutaz/piper-plus/releases/tag/wasm-g2p-v0.5.0
[0.4.2]: https://github.com/ayutaz/piper-plus/releases/tag/wasm-g2p-v0.4.2
[0.4.1]: https://github.com/ayutaz/piper-plus/releases/tag/wasm-g2p-v0.4.1
[0.2.0]: https://github.com/ayutaz/piper-plus/releases/tag/wasm-g2p-v0.2.0
