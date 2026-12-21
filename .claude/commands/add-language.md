# 新言語追加ガイド

新しい言語を piper-plus に追加するためのガイドです。引数 `$ARGUMENTS` に言語コード (例: `de`, `it`, `da`) を指定してください。

## 前提条件

- Python テストは `uv run python -m pytest` で実行
- 各タスク完了ごとにコミット
- Python が参照実装、他言語は 1:1 ミラー
- eSpeak-ng 不使用 (MIT ライセンス維持)

## Phase 1: Python 音素定義 + G2P エンジン

### 1.1 音素インベントリ + PUA 割り当て

**新規作成:** `src/python/g2p/piper_plus_g2p/$ARGUMENTS.py`

```python
from .base import Phonemizer
# Implement the phonemizer class here. Register it in `registry.py`; the
# shared ID map is maintained in `encode/id_maps.py` and PUA data in
# `encode/pua.py` / `data/pua.json`.
```

**修正:** `src/python/g2p/piper_plus_g2p/encode/pua.py` と `src/python/g2p/piper_plus_g2p/data/pua.json`

- `FIXED_PUA_MAPPING` に PUA エントリ追加
- 現在の最終固定 PUA: PT = 0xE064 (`ɔɪ`=0xE062、`œ̃`=0xE063、`ɐ̃`=0xE064)、動的割り当て開始 = 0xE065
- 新言語は **0xE065 以降** に割り当て
- `_PUA_START` を新言語の最終 PUA + 3 に更新 (将来拡張用)
- 同じコードポイントを各ランタイムの PUA 表にも足す (Rust `token_map.rs` / C# / C++ / Go `src/go/phonemize/pua.go` / Swift `Sources/PiperPlusG2P/PUAMap.swift`)。`uv run python scripts/check_pua_consistency.py` が全ミラーの一致を検査する (`/check-pua`)

**衝突チェック:**

```text
JA: 0xE000-0xE01C (29), ZH: 0xE020-0xE04A (43), KO: 0xE04B-0xE052 (8)
ES/PT: 0xE054-0xE055 (2), FR: 0xE056-0xE058 (3), SV: 0xE059-0xE061 (9)
```

### 1.2 G2P エンジン作成

**新規作成:** `src/python/g2p/piper_plus_g2p/$ARGUMENTS.py`

必須クラス:

```python
class [Lang]Phonemizer(Phonemizer):
    def phonemize(self, text: str) -> list[str]: ...
    def phonemize_with_prosody(self, text: str) -> tuple[list[str], list[ProsodyInfo | None]]: ...
    def get_phoneme_id_map(self) -> dict[str, list[int]] | None:
        return None  # multilingual id_map を使用
```

G2P パイプライン (言語に応じて調整):

1. テキスト正規化 (NFC + lowercase)
2. トークン化 (単語/句読点分離)
3. 辞書ルックアップ (オプション)
4. 借用語ルール (接尾辞検出)
5. ネイティブ音素変換 (子音 + 母音)
6. 後処理 (同化、ストレスマーカー)

Prosody: `a1=0, a2=stress(0/1/2), a3=word_phoneme_count`

### 1.3 レジストリ + 多言語統合

**修正:** `src/python/g2p/piper_plus_g2p/registry.py`

```python
try:
    from .$ARGUMENTS import [Lang]Phonemizer
    register_language("$ARGUMENTS", [Lang]Phonemizer())
except ImportError:
    pass
```

- ラテン文字言語なら `latin_langs` にも追加

**修正:** `src/python/g2p/piper_plus_g2p/encode/id_maps.py`

```python
# Add the language inventory to the shared map and update
# `get_phoneme_id_map()` in encode/id_maps.py.
```

**修正 (ラテン文字言語のみ):** `src/python/g2p/piper_plus_g2p/multilingual.py`

- `_[LANG]_CHARS` 文字セット追加 (言語固有文字)
- `_[LANG]_FUNCTION_WORDS` 関数語セット追加 (~45語)
- `_refine_latin_segments_for_[lang]()` 精算関数追加
- `UnicodeLanguageDetector` に検出ロジック追加

### 1.4 推論パス対応

**修正:** `src/python/piper_train/infer_onnx.py`

- `--language` ヘルプテキストに `$ARGUMENTS` 追加
- `_DominantLanguageDetector.detect()` に新言語精算追加 (ラテン文字の場合)

**修正:** `src/python/piper_train/tools/prepare_multilingual_dataset.py`

- `LANGUAGE_ID_MAP` に `"$ARGUMENTS": N` 追加
- `ALL_LANGUAGES` に `"$ARGUMENTS"` 追加

**修正:** `src/python/piper_train/preprocess.py` (言語の許可リスト。載っていない言語は `--language` がエラー (終了コード 2) になる)

- `COMPOSITE_LANGUAGES` に `"$ARGUMENTS"` 追加 (3 言語以上の組み合わせに含めてよい言語)
- `_LANGUAGE_NAMES` に `"$ARGUMENTS": "<英語の言語名>"` 追加 (`COMPOSITE_LANGUAGES` の全言語に必要。地域変種を拒否するエラーメッセージで使う)
- `NATIVE_SINGLE_LANGUAGES` に追加するのは、推論ランタイムの多言語音素化 (`piper_plus.voice.PiperVoice._multilingual_languages`。preprocess.py 側の写しは `_RUNTIME_LANGUAGES`) が扱える言語だけ。扱えない言語を単言語で前処理すると、学習はできても推論で読めないモデルになる。`ko` はこの理由で単独を拒否している (`_KOREAN_REFUSAL`)。ランタイム側に追加したら `_RUNTIME_LANGUAGES` も合わせる (`sv` のように条件付きで足す言語は `_plan_for()` の `phonemizer_languages` を参照)
- ラテン文字の言語なら `_LATIN_LANGUAGES` に追加 (単言語のとき、ラテン文字をその言語で読む既定になる。無いと英語で読む)
- ロケール表記 (例: `xx-yy`) を受け付けるなら `src/python/g2p/piper_plus_g2p/registry.py` の `LANGUAGE_ALIASES` に `"xx-yy": "$ARGUMENTS"` 追加 (キーは小文字、`_` ではなく `-`)。preprocess.py と G2P の registry が同じ表を読む
- `--language` の help 文字列と `_MIGRATION_HINT` に並べた言語コードも更新
- テスト: `src/python/tests/test_preprocess_native_g2p.py`

**ドキュメント:** `docs/guides/training/training-guide.md` の Pre-processing の対応表 (`--language` / `phoneme_type` / Notes) に新言語を追加 (単言語で拒否するなら拒否の一覧と理由にも書く)

### 1.5 Python テスト

**新規作成:** `src/python/g2p/tests/test_$ARGUMENTS.py` (または既存テストモジュールへの追加)

- 基本母音テスト (10+)
- 子音ルールテスト (15+)
- 言語固有ルール (20+)
- ストレス/韻律テスト (10+)
- 借用語テスト (10+)
- エッジケース (5+)
- 多言語検出テスト (5+)
- 全テスト `@pytest.mark.unit`

**新規作成:** `src/python/g2p/tests/test_$ARGUMENTS_contract.py` (必要な契約テスト)

- 音素インベントリ数チェック
- PUA 割り当て検証
- `_PUA_START` 検証
- 双方向マッピングテスト
- 7lang → Nlang ID マップテスト

**入力の掃除 (制御文字) の契約:** `docs/spec/input-sanitize-contract.toml`

- 新しいクラスの `phonemize` と `phonemize_with_prosody` の先頭で `self._sanitize_input(text)` を呼ぶ (空になったら `[]` / `([], [])` を返す)。
- `tests/fixtures/g2p/input_sanitize_cases.json` の `word_cases` に、新しい言語の単語を、語中に U+0000 / U+007F / U+009F を 1 つずつ入れたもの 3 件と、同じ単語 2 つの間に U+000B / U+000C / U+0085 (空白に置き換わる) を入れたもの 3 件、合わせて 6 件足し、契約 toml の `[fixture].languages` にも足す。Rust crate の写し (`src/rust/piper-plus-g2p/tests/fixtures/`) にもコピーする。
- 足さないと、`src/python/g2p/tests/test_input_contract.py::test_every_registered_language_has_word_case` と gate `scripts/check_input_sanitize_contract.py` が落ちる。#934 では一部の言語だけが掃除を呼ばず、NUL が単語を 2 つに割っていた。

実行: `cd src/python/g2p && uv run pytest tests/ -x -q`

---

## Phase 2: Rust 実装

**新規作成:**

- `src/rust/piper-plus-g2p/src/$ARGUMENTS.rs` — G2P 本体。Python 参照実装の全ルールを移植し、`piper_plus_g2p::Phonemizer` trait を実装 (sv は `src/rust/piper-plus-g2p/src/swedish.rs`)
- `src/rust/piper-core/src/phonemize/$ARGUMENTS.rs` — piper-core の `Phonemizer` trait に合わせる薄いラッパー (G2P 本体は持たない。sv は `src/rust/piper-core/src/phonemize/swedish.rs`)

**修正:**

- `src/rust/piper-plus-g2p/src/lib.rs` — `#[cfg(feature = "<feature>")] pub mod $ARGUMENTS;` と冒頭の言語表
- `src/rust/piper-plus-g2p/Cargo.toml` — `[features]` に言語 feature を足し、`default` と `all-languages` にも入れる (Swift G2P の xcframework は `all-languages` で build する。Phase 8)
- `src/rust/piper-core/src/phonemize/mod.rs` — `pub mod $ARGUMENTS;`
- `src/rust/piper-core/src/voice.rs` — `"$ARGUMENTS"` ケース追加 + default_latin
- `src/rust/piper-plus-g2p/src/token_map.rs` — PUA エントリ追加 (core はこの module を re-export)
- `src/rust/piper-plus-g2p/src/multilingual.rs` — 言語検出追加 (ラテン文字; core は re-export)
- `src/rust/piper-cli/src/main.rs` — `SUPPORTED_LANGUAGES` に追加

テスト: `#[cfg(test)]` セクションに 30+ テスト、`cargo fmt` + `cargo clippy` 実行

**入力の掃除:** `piper-plus-g2p` の新しい `impl Phonemizer` は、`phonemize_with_prosody` の先頭で `crate::phonemizer::strip_control_chars(text)` を呼ぶ。`src/rust/piper-plus-g2p/tests/input_sanitize.rs` の `single_language()` と `COVERED` に新しい型を足す (`every_phonemizer_impl_is_covered` が `impl Phonemizer for` を数えるので、足さないと落ちる)。契約 toml の `rust-g2p` の `entry_points` にも新しいファイルを足す。

---

## Phase 3: C++ 実装

**新規作成:**

- `src/cpp/$ARGUMENTS_phonemize.hpp` — ヘッダ
- `src/cpp/$ARGUMENTS_phonemize.cpp` — 全G2Pルール実装
- `src/cpp/tests/test_$ARGUMENTS_phonemize.cpp` — GoogleTest

**修正:**

- `src/cpp/piper.cpp` — `#include` + `"$ARGUMENTS"` ディスパッチ
- `src/cpp/language_detector.cpp` / `src/cpp/language_detector.hpp` — 言語検出 (ラテン文字)
- `cmake/PiperCommon.cmake` — `PIPER_COMMON_SOURCES` にソースファイル追加 (`CMakeLists.txt` が include し、 CLI / C API 共有ライブラリが `piper_common` を共有する)
- `src/cpp/tests/CMakeLists.txt` — テストのソース一覧に `test_$ARGUMENTS_phonemize.cpp` を追加し、 `../$ARGUMENTS_phonemize.cpp` を link する分岐 (既存の `test_swedish_phonemize` 等と同じ形) と、 他の phonemizer ソースを列挙しているテストターゲットへの追加を行う

---

## Phase 4: C# 実装

**新規作成:**

- `src/csharp/PiperPlus.Core/Phonemize/[Lang]G2PEngine.cs` — フルG2Pエンジン
- `src/csharp/PiperPlus.Core/Phonemize/[Lang]Phonemizer.cs` — IPhonemizer ラッパー
- `src/csharp/PiperPlus.Core/Phonemize/I[Lang]G2PEngine.cs` — インターフェース
- `src/csharp/PiperPlus.Core.Tests/[Lang]PhonemizerTests.cs` — xUnit テスト

**修正:**

- `src/csharp/PiperPlus.Core/Mapping/OpenJTalkToPiperMapping.cs` — PUA エントリ追加
- `src/csharp/PiperPlus.Core/Phonemize/UnicodeLanguageDetector.cs` — 検出追加 (ラテン文字)
- `src/csharp/PiperPlus.Cli/Program.cs` — `case "$ARGUMENTS":` 追加

テスト: `dotnet test --filter "[Lang]"` で 40+ テスト通過確認

---

## Phase 5: JS/WASM 実装

**修正:** `src/wasm/openjtalk-web/src/index.js`

- 文字検出セット + 関数語セット追加
- `_refineLatinSegmentsFor[Lang]()` 追加 (ラテン文字)
- `_classifyChar()` 拡張 (非ラテン文字)

**新規作成:** `src/wasm/openjtalk-web/test/js/test-$ARGUMENTS.js`

- 文字検出、関数語、スコアリング、混合言語テスト (30+)

**修正:** `src/wasm/openjtalk-web/types/index.d.ts` — Language 型に追加

---

## Phase 6: Go 実装

Go の G2P は独立した module (`src/go/phonemize/go.mod`) で、推論側の module (`src/go/go.mod`) がそれを使う。2 つは `src/go/go.work` でまとめてある。

**新規作成:**

- `src/go/phonemize/$ARGUMENTS.go` — `New[Lang]Phonemizer()`。Python 参照実装の全ルールを移植 (sv は `src/go/phonemize/swedish.go`)
- `src/go/phonemize/$ARGUMENTS_test.go` — 母音・子音・言語固有ルールのテスト (30+)

**修正:**

- `src/go/phonemize/pua.go` — `fixedPUA` に Phase 1.1 と同じコードポイントを追加 (sv は 0xE059-0xE061)
- `src/go/phonemize/pua_test.go` — `allFixedPUA` の表と `TestFixedPUA_GroupCounts` のグループ別件数
- `src/go/phonemize/multilingual.go` — ラテン文字なら `NewMultilingualPhonemizer` の `latinDetectors` の `case "en", "es", "fr", "pt", "sv"` と、`DefaultLatinLanguage` の優先リストに追加
- `src/go/phonemize/unicode_detect.go` — ラテン文字なら `latinSegmentLanguages` に追加し、言語固有の検出を足す (sv は `refineLatinSegmentsForSwedish` と `svUniqueChars`)
- `src/go/phonemize/golden_test.go` — `TestGolden_<LANG>` (`casesForLang(f.TestCases, "$ARGUMENTS")`) と、fixture の言語一覧 `expected`
- `src/go/phonemize/golden_parity_test.go` — `goldenParityLanguages` と `goldenParityPhonemizer()` の phonemizer map / 言語一覧。`src/go/phonemize/input_sanitize_test.go` はこの map を使うので、ここに足すと掃除の契約テストにも入る
- `src/go/piperplus/synthesize.go` — `case "$ARGUMENTS": return phonemize.New[Lang]Phonemizer(), nil`

**入力の掃除:** 新しい phonemizer の入口で `StripControlChars(text)` を呼び、`docs/spec/input-sanitize-contract.toml` の `go` の `entry_points` に `{file = "src/go/phonemize/$ARGUMENTS.go", calls = "StripControlChars"}` を足す。

**ドキュメント:** `src/go/phonemize/README.md` の言語表と使用例の言語リスト、`src/go/phonemize/doc.go`、`src/go/piperplus/doc.go`、`src/go/README.md` の対応言語。

テスト (2 module。`src/go` で `go test ./...` だけを回しても `src/go/phonemize` は入らない):

```bash
cd src/go/phonemize && gofmt -l . && go vet ./... && go test ./...
cd src/go && go vet ./... && go test ./...
```

CI は `.github/workflows/go-ci.yml` (`src/go` で `go test -race ./... ./phonemize/...`)。

---

## Phase 7: Kotlin/Android G2P

Kotlin G2P (`android/piper-plus-g2p/`) は C++ C API (`piper_plus_g2p_*`) を JNI で包んだもの。音素化そのものは Phase 3 の C++ 実装を使うので、Phase 3 の後に行う。Kotlin 側に PUA 表や G2P ルールは無い。JNI (`android/piper-plus-g2p/src/main/cpp/piper_plus_g2p_jni.cpp`) は言語コードを文字列のまま渡すので、通常は変更不要。

**修正 (C API):**

- `src/cpp/piper_plus_c_api.cpp` — `piper_plus_g2p_create` の言語マップ `langMap` に `{"$ARGUMENTS", N}` を足し、`numLanguages` と直前のコメント (「Built-in 8-language ID map」) を更新。ここに無い言語は Kotlin から使えず、`availableLanguages()` にも出ない
- `src/cpp/tests/test_c_api_g2p.cpp` — available languages の期待一覧

**修正 (Kotlin):**

- `android/piper-plus-g2p/src/main/java/com/piperplus/g2p/PiperPlusG2p.kt` — kdoc の言語一覧と数 (「all 8 supported languages」「the other seven languages」「the eight built-in languages」)
- `android/piper-plus-g2p/build.gradle.kts` — POM の description (`Supports 8 languages: ...`)
- `android/piper-plus-g2p/README.md` — Supported languages の表
- `android/piper-plus-g2p/src/androidTest/java/com/piperplus/g2p/PhonemizeLanguageCoverageTest.kt` — `phonemize_<lang>_returns_correct_language` (言語コードが返ること、最小トークン数)
- `android/piper-plus-g2p/src/androidTest/java/com/piperplus/g2p/PiperPlusG2pInstrumentedTest.kt` — `availableLanguages()` の期待一覧

テスト:

```bash
cmake -B build -DBUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build -R test_c_api
cd android && gradle :piper-plus-g2p:testReleaseUnitTest --no-daemon   # L1 (jniLibs の配置が必要)
```

L3 (エミュレータ上の instrumented test) は `.github/workflows/kotlin-g2p-ci.yml` (`gradle :piper-plus-g2p:pixel6api34DebugAndroidTest`) で確かめる。

---

## Phase 8: Swift G2P

Swift G2P (`Sources/PiperPlusG2P/`) は Rust `piper-plus-g2p` の C FFI (`src/rust/piper-plus-g2p/src/ffi.rs`) を包んだもの。Phase 2 で crate にモジュールと Cargo feature を足した後に行う。

**修正 (Rust FFI):**

- `src/rust/piper-plus-g2p/src/ffi.rs` — `default_languages()` に `#[cfg(feature = "<feature>")] langs.push("$ARGUMENTS");`、`new_phonemizer()` に `"$ARGUMENTS" => Box::new(...)` を追加。同じファイルの FFI テスト (`test_ffi_create_with_<lang>` 等と、全言語の期待一覧) も更新

**修正 (Swift):**

- `Sources/PiperPlusG2P/Language.swift` — `case <name> = "$ARGUMENTS"` (FFI の `default_languages()` に無いコードは登録されない)
- `Sources/PiperPlusG2P/PUAMap.swift` — `fixedMap` に Phase 1.1 と同じ PUA エントリ。`tests/PiperPlusG2PTests/PUAMapTests.swift` の件数 assertion も更新
- `tests/PiperPlusG2PTests/PhonemizerTests.swift` — `test<Lang>Phonemize` と、`testAvailableLanguagesRoundTripsRequestedSet` の requested 一覧
- `tests/PiperPlusG2PTests/GoldenParityTests.swift` — `languages` (golden fixture の言語のうち Swift で比べるもの)
- `tests/PiperPlusG2PTests/GoldenPhonemeTests.swift` — `test<Lang>GoldenCases`
- `docs/spec/swift-g2p-contract.toml` — 規則ベースなら `[default_languages].rule_based`、辞書が要るなら `[default_languages.conditional]`。`all-languages` の説明の言語一覧も
- `docs/reference/swift-g2p.md` — 対応言語の一覧

テスト:

```bash
cd src/rust && cargo test -p piper-plus-g2p --features ffi
uv run python scripts/check_swift_g2p_contract.py
```

`swift test` はローカルでは回せない (release 用 `Package.swift` が未リリースの xcframework を参照して 404 になる)。`.github/workflows/swift-g2p-ci.yml` が `--features all-languages,naist-jdic,bundled-dicts,ffi` で xcframework を作り、`Package.ci.swift` に差し替えて `swift test --filter PiperPlusG2PTests` を回すので、CI で確かめる。

---

## Phase 9: CI + ドキュメント

### CI

- C++ / C# / Rust / Go / JS のテストは各 runner が自動検出する (C++ は `src/cpp/tests/CMakeLists.txt` の `add_test` → `ctest`)。 workflow 側にテスト名のリストはない
- `.github/workflows/ci.yml` — ランタイム別 job を起動する paths filter に新しいデータファイル等が含まれるか確認
- `.github/workflows/dev-build-all.yml` — `Smoke test all N languages` step の言語リストに追加
- `.github/workflows/go-ci.yml` / `.github/workflows/kotlin-g2p-ci.yml` / `.github/workflows/swift-g2p-ci.yml` — 新しいファイルが各 workflow の paths filter に入るか確認 (Go / Kotlin / Swift の job は paths filter で起動する)
- `uv run python scripts/check_input_sanitize_contract.py` が rc=0 になること。新しい入口のファイルを契約に足したら、pre-commit hook `input-sanitize-contract` の `files:` にも足す (gate が検査する)

### ドキュメント

- `CLAUDE.md` — フォネマイザーテーブル + ファイルパス追加
- `README.md` と翻訳版 7 本 (`README_EN.md` / `README_ZH.md` / `README_FR.md` / `README_ES.md` / `README_PT.md` / `README_DE.md` / `README_KO.md`) — 言語数更新
- `src/wasm/openjtalk-web/README.npm.md` — 言語テーブル追加
- `docker/cpp-dev/Dockerfile` — コメント (`self-contained G2P for all N languages`) 更新

---

## 実装順序 (依存関係)

```text
Phase 1.1 (音素定義) → Phase 1.2 (Python G2P) → Phase 1.3 (統合)
                                                    ↓
                    ┌───────────────┬───────────────┼───────────────┐
                    ↓               ↓               ↓               ↓
              Phase 2 (Rust)  Phase 3 (C++)  Phase 4 (C#)   Phase 6 (Go)
                    ↓               ↓               ↓               ↓
              Phase 8 (Swift) Phase 7 (Kotlin)      │               │
               ffi.rs の後    C API の後            │               │
                    ↓               ↓               ↓               ↓
                    └───────────────┴───────┬───────┴───────────────┘
                                            ↓
                                    Phase 5 (JS/WASM)
                                            ↓
                                    Phase 9 (CI + Docs)
```

- Phase 2 / 3 / 4 / 6 は互いに依存しないので並行に進められる
- Phase 7 (Kotlin) は Phase 3 の C++ 音素化と C API の言語マップを使う
- Phase 8 (Swift) は Phase 2 の `piper-plus-g2p` のモジュールと Cargo feature、`ffi.rs` の登録を使う
