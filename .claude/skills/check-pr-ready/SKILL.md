---
name: check-pr-ready
description: PR 作成前の最終チェックリスト (lint/test/横展開/docs/CHANGELOG/未コミット確認)。/precheck の拡張版で、複数ランタイムへの追随とドキュメント整合性も検証します。
argument-hint: "[skip-tests]"
disable-model-invocation: true
allowed-tools: Bash(uv run *) Bash(cargo *) Bash(dotnet *) Bash(go *) Bash(node *) Bash(npm *) Bash(cmake *) Bash(ctest *) Bash(git *) Bash(gh *) Read Grep Glob
---

# PR 作成前 最終チェック

PR を出す前にすべての品質チェックを実行し、問題があればレポートします。
**マージ可能な状態か判定する** ことが目的です。

## 現在の状態

- ブランチ: !`git rev-parse --abbrev-ref HEAD`
- origin/dev との差分 (前回の fetch 時点): !`git log --oneline --right-only origin/dev...HEAD 2>/dev/null | head -10`
- 未コミット: !`git status --porcelain 2>/dev/null | head -20`
- 変更ファイル数 (前回の fetch 時点): !`git diff --name-only origin/dev...HEAD 2>/dev/null | wc -l | tr -d ' '`

範囲は必ず `git fetch origin` のあと `origin/dev...HEAD` で取る。 worktree ではローカルの dev が古いままのことが多く、 ローカルの dev との差分を取ると merge 済みのコミットが混ざる。 `git log A...B` は対称差なので `--right-only` を付ける (`git diff A...B` は merge-base からの差分なのでそのままでよい)。 上の 2 つの値は前回の fetch 時点のものなので、 Phase 1 で取り直す。

## 実行手順 (順番通り、失敗したら停止して報告)

### Phase 1: ブランチと未コミット確認

1. `git fetch origin` で origin/dev を最新にし、 差分を取り直す:

   ```bash
   git fetch origin
   git log --oneline --right-only origin/dev...HEAD
   git diff --name-only origin/dev...HEAD
   ```

2. ブランチが `dev` 以外であることを確認
3. 未コミット変更があれば、ユーザーに確認して `/commit` を促す
4. origin/dev との差分が 1 コミット以上あることを確認 (空の PR を防ぐ)

### Phase 2: コードチェック

`$ARGUMENTS` に `skip-tests` が **含まれていない** 場合のみ、以下を実行:

1. **`/precheck` skill を実行** (lint + format + test)
   - 実装: precheck と同じロジックを直接実行 (lint + format + scope-detected tests)
2. 失敗があれば即停止し、修正案を提示

### Phase 2b: 横展開 (複数ランタイム) の確認

`skip-tests` でも省かない。差分が `scripts/cross_runtime_check.py` の `RUNTIME_PATHS` のどれか
(`src/python/`、`src/python_run/`、`src/rust/`、`src/go/`、`src/csharp/`、`src/cpp/`、`src/wasm/`、`android/`、`Sources/`)
を触っているときに行う。docs / CI / テストだけの PR は「該当なし」と報告する。

1. **`/check-cross-runtime` を実行**: `touched` で触ったランタイム、`features` で同じ機能を持つランタイム、
   `contract-tests --run` と `gates --run` で契約テストと gate を回す。ONNX の入出力を変えたなら
   `/check-runtime-parity` も回す。同じ規則を持つのに UNTOUCHED のランタイムがあれば失敗とする。
2. **機能×ランタイムの台帳**: `docs/spec/feature-matrix.toml` にこの機能の行があり、全ランタイムのセルが
   `implemented` / `n/a` / `gap` (`gap` と `n/a` は理由つき) で埋まっているか。台帳の gate
   (`scripts/` の `check_feature_matrix.py`、lint-gates で回る) をローカルで回す。台帳か gate がまだ dev に
   無いときは、この確認を Runtime Coverage の表で代える。
3. **Runtime Coverage の記入**: PR 本文の `## Runtime Coverage` に、1. で見つけた全ランタイムの行
   (Status `changed` / `unaffected` / `gap` / `n/a` と Test / Reason) があり、1. の `touched` と食い違っていないか。
   `changed` の行には入口を通るテストのファイルと RED / GREEN の記録、ほかの行には理由があるか。
4. follow-up issue に回したランタイムがあれば失敗とする (直せないものは台帳の `gap` に理由を書く)。

手順は `/implement-cross-runtime` の ④〜⑥ と同じ。

### Phase 3: ドキュメント整合性チェック

1. **CLAUDE.md 更新確認**:
   - `git diff --name-only origin/dev...HEAD` で大きな機能追加 (50 行以上の新規ファイル) を検出
   - 検出された場合、`CLAUDE.md` が同じ PR で更新されているか確認
   - 未更新なら警告 (機能の追加箇所と CLAUDE.md のセクション提案)

2. **README 更新確認**:
   - 同様に、README.md / src/python_run/README.md / src/wasm/openjtalk-web/README.npm.md を確認
   - 機能名や API が変わっている場合は更新を促す

3. **CHANGELOG 断片の確認**:
   - `git diff --name-only --diff-filter=A origin/dev...HEAD -- changelog.d/` で断片 (`changelog.d/<name>.<category>.md`) が足されているか確認
   - 利用者に見える変更なのに断片が無ければ警告 (書き方は `changelog.d/README.md`)
   - `CHANGELOG.md` の `[Unreleased]` に項目を足していたら、断片へ移すよう警告 (`uv run --no-sync python scripts/check_changelog_fragments.py --base auto` が落とす)

4. **docstring カバレッジ確認** (Python の場合):
   - `git diff --name-only origin/dev...HEAD -- 'src/python_run/piper_plus/*.py' 'src/python/g2p/*.py'`
   - 新規 public 関数/クラスに docstring があるかチェック (簡易)

### Phase 4: PR 本文ドラフト

1. 上記すべてが OK なら、PR 本文のドラフトを `.github/pull_request_template.md` の見出しどおりに生成:
    - タイトル: `git log --right-only --reverse origin/dev...HEAD` の最初のコミット件名 (70 文字以内、 Conventional Commits の `type(scope): ...` 形式。 `pr-metadata.yml` の `pr-title-check` が検査する)
    - `## Summary`: 各コミットの要約から 3-5 個の bullet
    - `## Affected Components` / `## Type`: 該当を `- [x]` で最低 1 個ずつ
    - `## Risk Level`: patch / minor / major のうち **ちょうど 1 個**を `- [x]`
    - `## Contract Impact` / `## Checklist` / `## Related Issues`: template の項目を埋める
    - `## Runtime Coverage`: template の 9 ランタイムの表 (Runtime / Status / Test / Reason) を Phase 2b の結果で埋める。ランタイムの振る舞いを変えない PR (CI・docs・学習・テストだけ) は `- [x] No runtime behavior change`
    - `## Test Plan` (**大文字 P**): 実行したチェックの結果 checklist。 空やコメントだけにしない
    - `pr-metadata.yml` の `pr-body-validate` step は Test Plan の中身、 Risk Level の 1 個、 Affected Components と Type の最低 1 個を検査し、 欠けると PR が red になる (詳細は `/create-pr` の「PR 本文フォーマット」)

### Phase 5: 最終判定

1. すべて緑 → 「PR 作成準備完了」と報告し、`/create-pr` の実行を提案 (`gh pr create` の直接実行は `.claude/hooks/guard-bash.sh` が block する)
2. 1 つでも警告/失敗 → 修正項目をリスト化、緑にしてから再実行を促す

CircleCI の比較 pilot は [`docs/ci/circleci-pilot.md`](../../../docs/ci/circleci-pilot.md)
に記録する任意の追加 evidence であり、PR ready 判定や GitHub Actions の required
contexts の代替ではない。起動されていない場合は未計画として扱い、警告にしない。

## 報告フォーマット

```text
## PR Ready Check 結果

### Phase 1: ブランチ
- [x] ブランチ: feat/xxx (dev ではない)
- [x] 未コミット: 0 件
- [x] origin/dev との差分: 5 コミット

### Phase 2: コードチェック
- [x] Python ruff check
- [x] Python ruff format
- [x] Python pytest (212 passed)
- [x] WASM npm test (481 passed)

### Phase 2b: 横展開
- [x] /check-cross-runtime: 同じ規則を持つランタイムはすべて TOUCHED、契約テストと gate pass
- [x] docs/spec/feature-matrix.toml: 行あり、全セル記入済み
- [x] ## Runtime Coverage: 全ランタイムの行あり (RED / GREEN の記録つき)

### Phase 3: ドキュメント
- [x] CLAUDE.md 更新済み
- [x] README 更新済み
- [ ] ⚠️ changelog.d/ に断片が無い

### Phase 4: PR 本文ドラフト
(生成された PR 本文)

### 判定: ⚠️ 1 件の警告あり (CHANGELOG)
修正してから再実行してください。
```

## 注意

- ユーザーが `skip-tests` 引数を渡した場合は Phase 2 のみスキップ (緊急修正用)
- pytest.ini の `--cov` に注意: `-o addopts=""` で上書き
- 大規模機能 (>100 行) では CLAUDE.md / `changelog.d/` の断片 / docs/features の更新を必須とする
- PR 作成自体は Phase 5 の **提案だけ** で、実行はユーザーに任せる (作成は `/create-pr` 経由)
