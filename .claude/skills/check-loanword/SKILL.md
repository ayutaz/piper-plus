---
name: check-loanword
description: ZH-EN code-switching loanword の同期と forward-compat を 1 コマンドで検査。`docs/spec/loanword-mirrors.toml` に定義された runtime 10 mirror と fixture 8 mirror を確認する。
disable-model-invocation: false
allowed-tools: Bash(python *) Bash(uv run *) Bash(cargo test *) Bash(go test *) Bash(node *) Bash(dotnet test *) Bash(git diff *) Bash(git status *) Bash(gh pr checks *)
---

# ZH-EN Loanword Consistency Check

ZH-EN code-switching (Issue #384) で使う loanword 辞書 (`zh_en_loanword.json`) の同期チェック。Python source を **唯一の真実** とし、`docs/spec/loanword-mirrors.toml` の 10 runtime mirror + 8 fixture mirror が一致することを保証する。

## 何をチェックするか

`docs/reference/zh-en-loanword/README.md` の不変条件:

1. **10 mirror byte-for-byte sync** — Python source と以下の mirror が SHA256 一致:
   - Python runtime (`src/python_run/piper_plus/phonemize/data/zh_en_loanword.json`)
   - Rust 2 crate (`src/rust/piper-plus-g2p/data/`, `src/rust/piper-core/data/`)
   - Go (`src/go/phonemize/data/zh_en_loanword.json`)
   - C# (`src/csharp/PiperPlus.Core/Phonemize/Data/zh_en_loanword.json`)
   - WASM (`src/wasm/g2p/data/zh_en_loanword.json`)
   - C++ (`src/cpp/data/zh_en_loanword.json`)
   - Kotlin Android (`android/piper-plus-g2p/src/main/assets/zh_en_loanword.json`)
   - Swift G2P (`Sources/PiperPlusG2P/Resources/zh_en_loanword.json`)
2. **Schema validation** — Python の `_load_loanword_data` と同じ書式 (`'<section>.<key>' must be list[str]`) でエラーを出すこと
3. **8 fixture mirror sync** — `tests/fixtures/g2p/zh_en_loanword_matrix.json` と以下の mirror が一致:
   - `src/go/phonemize/testdata/`
   - `src/csharp/PiperPlus.Core.Tests/Phonemize/TestData/`
   - `src/cpp/tests/fixtures/`
   - `src/wasm/g2p/test/fixtures/`
   - `src/rust/piper-plus-g2p/tests/fixtures/`, `src/rust/piper-core/tests/fixtures/`
   - `android/piper-plus-g2p/src/androidTest/assets/g2p_fixtures/`
   - `tests/PiperPlusG2PTests/Fixtures/`
4. **Forward-compat (YELLOW-5)** — 各ランタイムの loader が `schema_version: 2` 未来の追加フィールドを silent ignore すること
5. **consumer test** — `docs/spec/loanword-mirrors.toml` の `[[consumers]]` 行が `scripts/runtime_registry.py` の全ランタイムを持ち、`covered` の行のテストが matrix をコード中のパスで開いて本番の入口 (`entry_points`) を呼ぶこと。`n/a` / `gap` は reason 必須 (`scripts/contract_consumers.py`、共通 gate `scripts/check_contract_consumers.py` でも検査)

## 実行ステップ

### 1. ローカルで sync 状態を確認

```bash
python scripts/check_loanword_consistency.py
```

期待: `OK All 17 mirror(s) in sync across 2 group(s)` で終了 (exit 0)。

### 2. drift 発見時は自動修復

Python source を canonical とした **一方向コピー** で復元:

```bash
python scripts/check_loanword_consistency.py --diff   # 差分確認 (dry-run)
python scripts/check_loanword_consistency.py --fix    # 10 mirror + 8 fixture を Python source に揃える
```

> **注意**: Mirror を直接編集しても `--fix` で上書きされる。JSON 変更を提案する場合は **必ず Python source (`src/python/g2p/piper_plus_g2p/data/zh_en_loanword.json`) を編集** すること。

### 3. Schema validation のみ確認 (CI 用)

```bash
python scripts/check_loanword_consistency.py --schema-only
```

### 4. 各ランタイムの forward-compat loader test を回す

各ランタイムに `*Loader*Schema*V2*` 系の test が存在し、未来の `schema_version: 2` を受理することを pinning している:

```bash
# Rust (両 crate)
cd src/rust && cargo test test_zh_en_loader_accepts_unknown_fields_in_schema_v2

# Go
cd src/go && go test ./phonemize/... -run TestLoaderAcceptsUnknownFieldsInSchemaV2

# C#
cd src/csharp && dotnet test --filter "FullyQualifiedName~Loader_AcceptsUnknownFieldsInSchemaV2"

# WASM
node --test src/wasm/g2p/test/test-chinese-zh-en.js  # forward-compat assertion 含む
```

### 5. CI の check が green か確認

loanword の gate は `Sync Gates` workflow (`.github/workflows/sync-gates.yml`) の step。 check の表示名は `Sync gates (<os>)` (PR では ubuntu-latest と windows-latest の 2 件、 dev の push では macos-latest も)。 workflow の定義を表示するコマンドでは run の結果は見えない:

```bash
# PR_NUM = PR 番号 (省略すると現在ブランチの PR)
gh pr checks "$PR_NUM" --json name,bucket \
  --jq '.[] | select(.name | startswith("Sync gates (")) | "\(.bucket)\t\(.name)"'
```

全行の bucket が `pass` なら OK。 1 行も出ないときは、 path filter に当たらず workflow が走っていない (sync gate のどの paths にも触れていない PR)。 `cancel` が出たら緑ではないので、 再実行する (手順は `/watch-pr` のフェーズ 4)。

同じ workflow は PUA / Swedish LID / 辞書 / timing の変更でも走り、 PR では loanword の paths に当たらないと loanword の step を skip する。 loanword の step が実際に走ったかは step の結果で見る (`skipped` なら走っていない):

```bash
# RUN_ID = Sync Gates の run id (gh pr checks の link から)
gh run view "$RUN_ID" --json jobs \
  --jq '.jobs[] | select(.name | startswith("Sync gates (")) | .name as $job | .steps[] | select(.name | startswith("loanword:")) | "\($job)\t\(.conclusion)\t\(.name)"'
```

## 確認すべき事項

- [ ] `python scripts/check_loanword_consistency.py` が `OK All 17 mirror(s) in sync across 2 group(s)` を返す
- [ ] schema validation でエラーなし
- [ ] spec に定義された各 runtime の forward-compat loader test が PASS
- [ ] CI の check `Sync gates (<os>)` (workflow `Sync Gates`) が全 OS で pass し、 `loanword:` の step が `success` (skip ではない)
- [ ] `git diff src/python/g2p/piper_plus_g2p/data/zh_en_loanword.json` が意図した変更のみ
- [ ] PR description に "loanword JSON updated, mirrors auto-synced via `--fix`" を明記

## トラブルシューティング

| 症状 | 対処 |
|------|------|
| `MISMATCH src/.../zh_en_loanword.json` | `--fix` で復元、または Python source の意図しない変更を revert |
| `MISSING src/.../zh_en_loanword.json` | `--fix` で作成、または該当ランタイム実装が未着手 (Phase 6a 想定なら `--allow-missing` を一時利用) |
| `'acronyms.GPS' must be list[str]` | Python source で値型が間違っている。`["ji4", "pi4", "ai1", "si4"]` の形式に修正 |
| `FIXTURE OUT OF SYNC` | `tests/fixtures/g2p/zh_en_loanword_matrix.json` を更新後 `--fix` で 8 fixture mirror に展開 |
| `CONSUMER ERROR: ... [[consumers]]` | 行の無いランタイムに行を足す / テストが matrix を開いて入口を呼ぶようにする / 入口を通せないなら `status = "gap"` と reason |
| Windows で `sha256` 不一致が常時出る | `.gitattributes` の `*.json text eol=lf` で CRLF 強制 LF。再正規化: `git rm --cached <file> && git add <file>` |

## 関連ドキュメント

- [ZH-EN runtime rollout 設計書](../../../docs/reference/zh-en-loanword/README.md)
- [Cross-runtime fixture matrix](../../../tests/fixtures/g2p/zh_en_loanword_matrix.json)
- [Workflow](../../../.github/workflows/sync-gates.yml)
- [PUA sync skill (template)](../check-pua/SKILL.md)
