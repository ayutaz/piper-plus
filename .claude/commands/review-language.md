# 新言語実装レビュー

piper-plus の新言語実装を徹底的にレビューするスキルです。引数 `$ARGUMENTS` に言語コード (例: `sv`, `de`) を指定してください。

## 前提条件

- Python テストは `uv run python -m pytest` で実行
- 13エージェント並列でレビュー実施
- 全ターゲット (Python / Rust / C++ / C# / JS-WASM / Go / Kotlin-Android G2P / Swift G2P) を検証する。Go・Kotlin・Swift に新しい言語が無いことも欠陥として扱う (無いと、そのランタイムの利用者は新しい言語を使えない)

---

## レビュー手順

### Step 1: 13エージェント並列レビュー

以下の13エージェントを **並列** で起動してレビューを実施:

#### Agent 1: Python G2P 品質

- `src/python/g2p/piper_plus_g2p/$ARGUMENTS.py` を読み、全G2Pルールの正確性を検証
- 代表的な10単語のスポットチェック (言語固有の音韻規則に基づく)
- 例外語リストの完全性確認
- IPA シンボルの正確性 (ɡ≠g, ɧ≠ɕ 等)

#### Agent 2: Python 前処理・推論パス

- `src/python/piper_train/preprocess.py` — `--language $ARGUMENTS` が動作するか (単言語 native 前処理で `phoneme_type: multilingual` / `language_id_map: {"$ARGUMENTS": 0}` になるか、未対応なら移行案内つきの明示エラーか。3 言語以上の組み合わせに含められるか)
- `src/python/piper_train/infer_onnx.py` — ヘルプテキスト、`_detect_dominant_language`
- `src/python/piper_train/tools/prepare_multilingual_dataset.py` — LANGUAGE_ID_MAP
- `src/python/g2p/piper_plus_g2p/registry.py` — 登録確認
- `src/python/g2p/piper_plus_g2p/encode/id_maps.py` — shared phoneme ID map
- config.json 生成パス (phoneme_id_map, language_id_map, num_languages)

#### Agent 3: PUA 整合性 (全ターゲット)

- Python `src/python/g2p/piper_plus_g2p/encode/pua.py` / `src/python/g2p/piper_plus_g2p/data/pua.json` — FIXED_PUA_MAPPING、_PUA_START (ランタイム側の写しは `src/python_run/piper_plus/phonemize/token_mapper.py`)
- Rust `token_map.rs` — FIXED_PUA_MAP、PUA カウントテスト
- C++ ソース — PUA 定数定義 (Kotlin G2P はこの表を C API 経由で使う)
- C# `OpenJTalkToPiperMapping.cs` — TokenToChar エントリ
- Go `src/go/phonemize/pua.go` — `fixedPUA` と `src/go/phonemize/pua_test.go` のグループ別件数
- Swift `Sources/PiperPlusG2P/PUAMap.swift` — `fixedMap` と `tests/PiperPlusG2PTests/PUAMapTests.swift` の件数
- `uv run python scripts/check_pua_consistency.py` が rc=0
- 全プラットフォームで同一コードポイントを使用しているか
- 既存言語との PUA 衝突がないか

#### Agent 4: Rust 実装完全性

- `src/rust/piper-plus-g2p/src/$ARGUMENTS.rs` — 全ルール実装 (G2P 本体)
- `src/rust/piper-plus-g2p/src/lib.rs` / `src/rust/piper-plus-g2p/Cargo.toml` — モジュールと言語 feature (`default` と `all-languages` に入っているか)
- `src/rust/piper-core/src/phonemize/$ARGUMENTS.rs` — `piper-plus-g2p` への薄いラッパー
- `src/rust/piper-core/src/phonemize/mod.rs` — module export
- `src/rust/piper-core/src/voice.rs` — ケース処理 + default_latin
- `src/rust/piper-plus-g2p/src/multilingual.rs` — 言語検出 (core は re-export)
- `src/rust/piper-cli/src/main.rs` — SUPPORTED_LANGUAGES
- TODO/FIXME/unimplemented! の有無

#### Agent 5: C++ 実装完全性

- `src/cpp/$ARGUMENTS_phonemize.cpp/.hpp` — 全ルール実装
- `src/cpp/piper.cpp` — ディスパッチ + #include
- `src/cpp/language_detector.cpp` / `src/cpp/language_detector.hpp` — 言語検出
- `cmake/PiperCommon.cmake` — `PIPER_COMMON_SOURCES` への登録
- `src/cpp/tests/CMakeLists.txt` — テストターゲットとソース link
- ASCII化されたダイアクリティカルマーク (ö→o 等) がないか **要注意**

#### Agent 6: C# 実装完全性

- G2P エンジン — Python の全ルールが移植されているか
- Phonemizer ラッパー — IPhonemizer 準拠
- PUA マッピング — OpenJTalkToPiperMapping
- UnicodeLanguageDetector — 言語検出
- CLI Program.cs — ケース処理
- スタブ実装でないことを確認 (TODO/character-level fallback 検出)

#### Agent 7: JS/WASM 実装確認

- `src/wasm/openjtalk-web/src/index.js` — 言語検出ロジック
  - **セグメントレベルスコアリング** を使用しているか (早期リターンではないか)
  - Python と同じ elif パターンか
  - Latin 文字範囲に × (U+00D7) と ÷ (U+00F7) が含まれていないか
- `types/index.d.ts` — Language 型に追加されているか
- テストファイルが存在するか

#### Agent 8: テスト網羅性

- Python: テスト数、カテゴリ網羅 (母音/子音/特殊ルール/ストレス/借用語/エッジケース)
- Rust: `#[cfg(test)]` テスト数
- C++: GoogleTest テスト数
- C#: xUnit テスト数
- JS: Node.js テスト数
- Go: `go test` のテスト数 (`src/go/phonemize/$ARGUMENTS_test.go` + golden)
- Kotlin: androidTest の言語別テスト (L3)
- Swift: XCTest の言語別テスト + golden
- **最低テスト数目安**: Python 100+, Rust 30+, C++ 25+, C# 40+, JS 30+, Go 30+, Kotlin / Swift は言語別の smoke 1 件 + golden fixture の比較に入っていること
- 入力の掃除: `docs/spec/input-sanitize-contract.toml` で `enforced` の全ランタイムの契約テスト (Python `src/python/g2p/tests/test_input_contract.py`、Rust `src/rust/piper-plus-g2p/tests/input_sanitize.rs`、Go `src/go/phonemize/input_sanitize_test.go`、Kotlin `android/piper-plus-g2p/src/test/java/com/piperplus/g2p/InputSanitizeContractTest.kt`、Swift `tests/PiperPlusG2PTests/InputSanitizeContractTests.swift` ほか) が新しい言語で通り、`tests/fixtures/g2p/input_sanitize_cases.json` の `word_cases` に新しい言語がある。`scripts/check_input_sanitize_contract.py` が rc=0

#### Agent 9: CI 実行確認

- C++: `src/cpp/tests/CMakeLists.txt` の `add_test` に登録され `ctest -N` に出るか (workflow にテスト名のリストはない)
- `.github/workflows/ci.yml` — paths filter が新規ファイルを拾い、 該当ランタイム job が起動するか
- `.github/workflows/dev-build-all.yml` — `Smoke test all N languages` step の言語リストに含まれるか
- C#: `dotnet test` で自動検出されるか
- Rust: `cargo test` で自動検出されるか
- Python: `pytest` マーカーが正しいか
- Go: `.github/workflows/go-ci.yml` が `src/go` で `./... ./phonemize/...` を回すか (phonemize は別 module)
- Kotlin: `.github/workflows/kotlin-g2p-ci.yml` の paths filter が新しいファイルを拾い、L1 / L3 が実際にテストを実行するか
- Swift: `.github/workflows/swift-g2p-ci.yml` の paths filter と、xcframework を作る `cargo build` の `--features` に新しい言語の feature が入るか (`all-languages` 経由)
- **フォールバック通過ロジック** がないか (テスト未発見でもパスする CI)

#### Agent 10: ドキュメント + 学習パイプライン

- CLAUDE.md — フォネマイザーテーブル、ファイルパス
- README (`README.md` + 翻訳版 7 本の計 8 本) — 言語数更新
- npm README — 言語テーブル
- 学習パイプライン制約:
  - `num_languages` ハードコード制限がないか
  - `emb_lang` 次元制限がないか
  - language-balanced-sampling が N 言語で動作するか
  - ONNX エクスポートが N 言語に対応するか

#### Agent 11: Go 実装完全性

- `src/go/phonemize/$ARGUMENTS.go` — Python の全ルールが移植されているか、入口で `StripControlChars` を呼ぶか
- `src/go/phonemize/$ARGUMENTS_test.go` — テストがあるか
- `src/go/phonemize/multilingual.go` — ラテン文字なら `latinDetectors` の case と `DefaultLatinLanguage` の優先リスト
- `src/go/phonemize/unicode_detect.go` — `latinSegmentLanguages` と言語検出 (sv の `refineLatinSegmentsForSwedish` 相当)
- `src/go/phonemize/golden_test.go` / `src/go/phonemize/golden_parity_test.go` — 言語別 golden テスト、`goldenParityLanguages` と `goldenParityPhonemizer()` の map (`src/go/phonemize/input_sanitize_test.go` もこの map を使う)
- `src/go/piperplus/synthesize.go` — `case "$ARGUMENTS":` (無いと推論 API が `unsupported language` を返す)
- `src/go/phonemize/README.md` / `src/go/phonemize/doc.go` / `src/go/piperplus/doc.go` / `src/go/README.md` — 言語一覧
- `docs/spec/input-sanitize-contract.toml` の `go` の `entry_points` に新しいファイルがあるか

#### Agent 12: Kotlin/Android G2P

- `src/cpp/piper_plus_c_api.cpp` — `piper_plus_g2p_create` の `langMap` と `numLanguages` (無いと Kotlin から使えず `availableLanguages()` にも出ない)
- `src/cpp/tests/test_c_api_g2p.cpp` — available languages の期待一覧
- `android/piper-plus-g2p/src/main/cpp/piper_plus_g2p_jni.cpp` — 言語を文字列のまま渡しているか (言語別の分岐を足していないか)
- `android/piper-plus-g2p/src/main/java/com/piperplus/g2p/PiperPlusG2p.kt` — kdoc の言語一覧と数
- `android/piper-plus-g2p/build.gradle.kts` — POM の description (`Supports N languages: ...`)
- `android/piper-plus-g2p/README.md` — Supported languages の表
- `android/piper-plus-g2p/src/androidTest/java/com/piperplus/g2p/PhonemizeLanguageCoverageTest.kt` — 言語別テスト (言語コードの echo と最小トークン数)
- `android/piper-plus-g2p/src/androidTest/java/com/piperplus/g2p/PiperPlusG2pInstrumentedTest.kt` — `availableLanguages()` の期待一覧

#### Agent 13: Swift G2P

- `src/rust/piper-plus-g2p/src/ffi.rs` — `default_languages()` と `new_phonemizer()` の両方に新しい言語があるか (片方だけだと登録はされるが作成で `UnsupportedLanguage` になる)、FFI テストの期待一覧
- `Sources/PiperPlusG2P/Language.swift` — enum の case と raw value が言語コードと一致するか
- `Sources/PiperPlusG2P/PUAMap.swift` — PUA エントリ (Agent 3 と照合)
- `tests/PiperPlusG2PTests/PhonemizerTests.swift` — 言語別テストと `testAvailableLanguagesRoundTripsRequestedSet`
- `tests/PiperPlusG2PTests/GoldenParityTests.swift` (`languages`) / `tests/PiperPlusG2PTests/GoldenPhonemeTests.swift` — golden テスト
- `docs/spec/swift-g2p-contract.toml` の `[default_languages]` と `docs/reference/swift-g2p.md` の言語一覧。`uv run python scripts/check_swift_g2p_contract.py` が rc=0

---

### Step 2: レビュー結果集約

各エージェントの結果を以下のテーブルに集約:

| # | 領域 | 状態 | 問題数 | クリティカル |
|---|------|------|--------|------------|
| 1 | Python G2P | ? | ? | ? |
| 2 | Python 推論パス | ? | ? | ? |
| 3 | PUA 整合性 | ? | ? | ? |
| 4 | Rust | ? | ? | ? |
| 5 | C++ | ? | ? | ? |
| 6 | C# | ? | ? | ? |
| 7 | JS/WASM | ? | ? | ? |
| 8 | テスト網羅性 | ? | ? | ? |
| 9 | CI | ? | ? | ? |
| 10 | ドキュメント | ? | ? | ? |
| 11 | Go | ? | ? | ? |
| 12 | Kotlin/Android G2P | ? | ? | ? |
| 13 | Swift G2P | ? | ? | ? |

---

### Step 3: 修正サイクル

クリティカル問題が見つかった場合:

1. 問題を修正
2. テスト実行 (`uv run python -m pytest`, `cargo test`, `dotnet test`, `node --test`, Go は 2 module で `go test ./...`)
3. 再レビュー (修正部分のみ)
4. コミット

---

### Step 4: 最終検証

全修正完了後:

1. `cd src/python/g2p && uv run pytest tests/ -x -q` — Python G2P テスト
2. `cargo test -p piper-plus` — Rust テスト
3. `dotnet test src/csharp/PiperPlus.sln` — C# テスト
4. `node --test src/wasm/openjtalk-web/test/js/test-$ARGUMENTS.js` — JS テスト
5. `cd src/go/phonemize && go test ./...` と `cd src/go && go test ./...` — Go テスト (別 module なので両方。`src/go` 側だけでは phonemize が入らない)
6. `cargo test -p piper-plus-g2p --features ffi` — Swift が包む Rust FFI のテスト
7. `cmake -B build -DBUILD_TESTS=ON && cmake --build build -j && ctest --test-dir build -R test_c_api` — Kotlin が包む C API のテスト
8. `uv run python scripts/check_pua_consistency.py` と `uv run python scripts/check_swift_g2p_contract.py` — PUA ミラーと Swift 契約
9. `git push` → CI 全ジョブ通過確認。Kotlin の L3 (`.github/workflows/kotlin-g2p-ci.yml`) と `swift test` (`.github/workflows/swift-g2p-ci.yml`) はローカルで回せないので CI の結果で確かめる

---

## よくある問題パターン

### PUA 関連

- **衝突**: 既存言語の PUA 範囲と重複 → `_PUA_START` 確認
- **カウント不一致**: Rust/C# テストで PUA 総数アサーション失敗 → 全プラットフォーム更新

### ラテン文字言語の検出

- **早期リターン**: JS で最初の文字/単語で即判定 → セグメントレベルに修正
- **精算漏れ**: `infer_onnx.py` の `_detect_dominant_language` 未対応 → 精算追加
- **CLI 拒否**: Rust `SUPPORTED_LANGUAGES` に未登録 → 追加
- **Go の Latin 一覧漏れ**: `src/go/phonemize/multilingual.go` / `src/go/phonemize/unicode_detect.go` の言語リストに無い → ラテン文字が英語で読まれる

### Go / Kotlin / Swift 固有

- **Go の推論で未対応**: `src/go/piperplus/synthesize.go` の switch に無い → `unsupported language`
- **Kotlin で使えない**: C API `piper_plus_g2p_create` の `langMap` に無い → `availableLanguages()` に出ず、音素化もできない
- **Swift で使えない**: `ffi.rs` の `default_languages()` か `new_phonemizer()` の片方だけに追加、または `Language.swift` の enum に無い (`availableLanguages` から黙って落ちる)

### C++ 固有

- **ASCII化ダイアクリティカル**: 例外語リストの ö→o, ä→a → UTF-8 文字列確認
- **リンカエラー**: `cmake/PiperCommon.cmake` の `PIPER_COMMON_SOURCES` にソース未追加、 または `src/cpp/tests/CMakeLists.txt` で phonemizer ソースを列挙しているテストターゲットへの追加漏れ

### CI 固有

- **テスト未実行**: ハードコードされたテストリストに未追加 → whitelist 更新
- **フォールバック通過**: テスト未発見でも CI パス → ログ確認

### C# 固有

- **スタブ実装**: `DotNet[Lang]G2PEngine` が文字レベルフォールバック → フルエンジン実装
