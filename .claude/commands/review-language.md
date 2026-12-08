# 新言語実装レビュー

piper-plus の新言語実装を徹底的にレビューするスキルです。引数 `$ARGUMENTS` に言語コード (例: `sv`, `de`) を指定してください。

## 前提条件

- Python テストは `uv run python -m pytest` で実行
- 10エージェント並列でレビュー実施
- 実装済みの全ターゲット (Python/Rust/C++/C#/JS-WASM) を検証し、Kotlin/Swift G2P の mirror が存在する場合は併せて確認

---

## レビュー手順

### Step 1: 10エージェント並列レビュー

以下の10エージェントを **並列** で起動してレビューを実施:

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

#### Agent 3: PUA 整合性 (実装済み全ターゲット + Kotlin/Swift mirror)

- Python `token_mapper.py` — FIXED_PUA_MAPPING、_PUA_START
- Rust `token_map.rs` — FIXED_PUA_MAP、PUA カウントテスト
- C++ ソース — PUA 定数定義
- C# `OpenJTalkToPiperMapping.cs` — TokenToChar エントリ
- 全プラットフォームで同一コードポイントを使用しているか
- 既存言語との PUA 衝突がないか

#### Agent 4: Rust 実装完全性

- `src/rust/piper-core/src/phonemize/$ARGUMENTS.rs` — 全ルール実装
- `src/rust/piper-core/src/phonemize/mod.rs` — module export
- `src/rust/piper-core/src/voice.rs` — ケース処理 + default_latin
- `src/rust/piper-plus-g2p/src/multilingual.rs` — 言語検出 (core は re-export)
- `src/rust/piper-cli/src/main.rs` — SUPPORTED_LANGUAGES
- TODO/FIXME/unimplemented! の有無

#### Agent 5: C++ 実装完全性

- `src/cpp/$ARGUMENTS_phonemize.cpp/.hpp` — 全ルール実装
- `src/cpp/piper.cpp` — ディスパッチ + #include
- `src/cpp/language_detector.cpp/.hpp` — 言語検出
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
- **最低テスト数目安**: Python 100+, Rust 30+, C++ 25+, C# 40+, JS 30+
- 入力の掃除: `docs/spec/input-sanitize-contract.toml` で `enforced` の全ランタイムの契約テスト (Python `test_input_contract.py`、Rust `tests/input_sanitize.rs` ほか) が新しい言語で通り、`tests/fixtures/g2p/input_sanitize_cases.json` の `word_cases` に新しい言語がある。`scripts/check_input_sanitize_contract.py` が rc=0

#### Agent 9: CI 実行確認

- C++: `src/cpp/tests/CMakeLists.txt` の `add_test` に登録され `ctest -N` に出るか (workflow にテスト名のリストはない)
- `.github/workflows/ci.yml` — paths filter が新規ファイルを拾い、 該当ランタイム job が起動するか
- `.github/workflows/dev-build-all.yml` — `Smoke test all N languages` step の言語リストに含まれるか
- C#: `dotnet test` で自動検出されるか
- Rust: `cargo test` で自動検出されるか
- Python: `pytest` マーカーが正しいか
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

---

### Step 3: 修正サイクル

クリティカル問題が見つかった場合:

1. 問題を修正
2. テスト実行 (`uv run python -m pytest`, `cargo test`, `dotnet test`, `node --test`)
3. 再レビュー (修正部分のみ)
4. コミット

---

### Step 4: 最終検証

全修正完了後:

1. `cd src/python/g2p && uv run pytest tests/ -x -q` — Python G2P テスト
2. `cargo test -p piper-plus` — Rust テスト
3. `dotnet test src/csharp/PiperPlus.sln` — C# テスト
4. `node --test src/wasm/openjtalk-web/test/js/test-$ARGUMENTS.js` — JS テスト
5. `git push` → CI 全ジョブ通過確認

---

## よくある問題パターン

### PUA 関連

- **衝突**: 既存言語の PUA 範囲と重複 → `_PUA_START` 確認
- **カウント不一致**: Rust/C# テストで PUA 総数アサーション失敗 → 全プラットフォーム更新

### ラテン文字言語の検出

- **早期リターン**: JS で最初の文字/単語で即判定 → セグメントレベルに修正
- **精算漏れ**: `infer_onnx.py` の `_detect_dominant_language` 未対応 → 精算追加
- **CLI 拒否**: Rust `SUPPORTED_LANGUAGES` に未登録 → 追加

### C++ 固有

- **ASCII化ダイアクリティカル**: 例外語リストの ö→o, ä→a → UTF-8 文字列確認
- **リンカエラー**: `cmake/PiperCommon.cmake` の `PIPER_COMMON_SOURCES` にソース未追加、 または `src/cpp/tests/CMakeLists.txt` で phonemizer ソースを列挙しているテストターゲットへの追加漏れ

### CI 固有

- **テスト未実行**: ハードコードされたテストリストに未追加 → whitelist 更新
- **フォールバック通過**: テスト未発見でも CI パス → ログ確認

### C# 固有

- **スタブ実装**: `DotNet[Lang]G2PEngine` が文字レベルフォールバック → フルエンジン実装
