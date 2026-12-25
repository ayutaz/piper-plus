# `.claude/` — Claude Code Automation for piper-plus

このディレクトリには、piper-plus プロジェクトで Claude Code を使う際の自動化設定 (hooks + skills) が含まれています。

## ファイル一覧

```text
.claude/
├── README.md                       # このファイル
├── settings.json                   # プロジェクト共有 hooks 定義 (git 管理)
├── settings.local.json             # 個人設定 (gitignore 済み、permissions 等)
├── hooks/                          # シェルスクリプト hooks (LF 改行)
│   ├── ruff-format.sh              # PostToolUse: Python ファイル自動 format
│   ├── worktree-setup-reminder.sh  # PostToolUse: git worktree add の後に準備手順を案内
│   ├── guard-bash.sh               # PreToolUse: 危険コマンドブロック
│   ├── prompt-guard.sh             # UserPromptSubmit: キーワード検出 → リマインダー
│   ├── stop-warn-uncommitted.sh    # Stop: 未コミット変更を警告
│   ├── session-env.sh              # SessionStart: env 変数 + ブランチ情報注入
│   └── test-guard-bash.sh          # 手動テスト helper (settings.json の hook ではない)
├── skills/                         # ユーザー起動 skills (`/<name>` で実行)
│   ├── precheck/SKILL.md           # /precheck — lint + format + test 一括
│   ├── check-pr-ready/SKILL.md     # /check-pr-ready — PR 作成前の最終チェック
│   ├── commit/SKILL.md             # /commit — CLAUDE.md 準拠コミット
│   ├── run-tests/SKILL.md          # /run-tests — 各言語ランタイムテスト
│   ├── sync-docs/SKILL.md          # /sync-docs — エージェントチームによる全ドキュメント監査・更新
│   ├── create-pr/SKILL.md          # /create-pr — push → 構造化 PR 本文 → CI 監視 → review 対応 (一括)
│   ├── watch-pr/SKILL.md           # /watch-pr — 既存 PR の CI 集計 + 失敗分類 (create-pr フェーズ 5 の standalone 版)
│   ├── reply-review/SKILL.md       # /reply-review — レビューコメントに返信 + thread resolve
│   ├── check-review-backlog/SKILL.md # /check-review-backlog — open PR の未解決 review thread 集計 (read-only)
│   ├── release-prep/SKILL.md       # /release-prep — リリース前 version 状況確認 (read-mostly)
│   ├── prepare-release/SKILL.md    # /prepare-release — 9 manifest bump 案 + Swift checksum + tag 順序
│   ├── publish-model/SKILL.md      # /publish-model — 学習 ckpt → export + sanity + bench + HF upload
│   ├── bump-deps/SKILL.md          # /bump-deps — ORT/openjtalk/ruff の canonical sync 更新
│   ├── watch-ci-patterns/SKILL.md  # /watch-ci-patterns — CI failure を flake/drift/env/test bug 分類
│   ├── check-loanword/SKILL.md     # /check-loanword — ZH-EN loanword mirror 同期検査
│   ├── check-pua/SKILL.md          # /check-pua — PUA テーブル / fixture / config 整合性検査
│   ├── implement-cross-runtime/SKILL.md # /implement-cross-runtime — 複数ランタイムに同じ規則がある変更の実装手順
│   ├── check-runtime-parity/SKILL.md # /check-runtime-parity — 推論パス変更時の全ランタイム追従検査
│   ├── check-cross-runtime/SKILL.md  # /check-cross-runtime — ランタイム変更の他ランタイム波及検査
│   ├── check-new-runtime-asset/SKILL.md # /check-new-runtime-asset — 新データアセットの package metadata 検査
│   └── skill-health/SKILL.md       # /skill-health — skill / hook の health check (meta)
└── commands/                       # 既存の slash commands (skills と併存可)
    ├── add-language.md             # 新言語追加ガイド
    └── review-language.md          # 10 エージェント並列レビュー
```

> 設計の全体像は repo root の [CLAUDE.md](../CLAUDE.md) `Automation` セクションを参照。 同セクションは本 README から逆方向リンクされている。

## Hooks (自動実行)

`settings.json` で定義された 6 つの hook が以下のタイミングで自動実行されます:

| Hook | タイミング | 動作 |
|------|----------|------|
| **PostToolUse** (Edit/Write/MultiEdit) | ファイル編集後 | Python ファイルに `ruff format` + `ruff check --fix` を自動適用。ファイルを含む checkout (worktree を含む) の root で実行する |
| **PostToolUse** (Bash) | `git worktree add` の後 | worktree の準備手順 (`git branch --unset-upstream`、`uv sync --extra dev`、`pre-commit install`) を案内 (`worktree-setup-reminder.sh`) |
| **PreToolUse** (Bash) | bash コマンド実行前 | force push、`--no-verify`、`/data/piper/` 削除等の危険コマンドをブロック |
| **UserPromptSubmit** | ユーザー入力時 | 「PR 作成」「コミット」「学習開始」等のキーワードを検出して CLAUDE.md ルールをリマインド (PR は `/create-pr`、精度は `bf16-mixed`、テストは `uv sync --extra dev` + `--no-cov`)。「修正」「実装」「バグ」や `fix` / `feat` / `implement` (英語は単語単位) では `/implement-cross-runtime` の横展開ルールを出す |
| **Stop** | セッション終了時 | 作業中の checkout に未コミット変更があれば 1 回だけ警告 |
| **SessionStart** | セッション開始/再開時 | NCCL 環境変数 + 作業中の checkout のブランチ情報を注入 |

### worktree での動作

hook は `CLAUDE_PROJECT_DIR` (メインの checkout) ではなく、hook の入力 (stdin の JSON) の `cwd` か対象ファイルの位置から `git -C <dir>` で checkout を決めます (Issue #1027)。

- `stop-warn-uncommitted.sh` / `session-env.sh`: 入力の `cwd`。`cwd` が無いときだけ `CLAUDE_PROJECT_DIR`。
- `ruff-format.sh`: 編集したファイルを含む checkout の root。相対パスは `cwd` から解決する。
- worktree の外 (メインの checkout) の変更は、worktree で作業しているあいだは警告しません。

テスト: `tests/scripts/test_claude_hooks.py` (一時ディレクトリに git リポジトリと worktree を作って hook に JSON を渡す)。CI では `lint-gates.yml` の `claude-hooks-tests` step で実行します。ローカルでは `uv run --no-sync pytest tests/scripts/test_claude_hooks.py --no-cov`。

### 主な保護対象 (guard-bash.sh)

- 保護ブランチ (main / master / dev) への force push (`--force` / `-f` / `--force-with-lease` / `+` 付きの refspec、`HEAD:dev` や `refs/heads/dev` の形を含む)、保護ブランチを消す push (`--delete` / `:dev`)、`git push --mirror`
- 素の `git push` (refspec なし) で、upstream が `origin/<同じ名前>` でないもの。worktree のブランチは `origin/dev` を追跡していることがあるため。`git push -u origin HEAD:refs/heads/<branch>` を案内します
- `git commit --no-verify` / `-n` (CLAUDE.md 禁止)、`git push --no-verify`、`git -c core.hooksPath=…` / `git config core.hooksPath …`
- `git commit --no-gpg-sign` (CLAUDE.md 禁止)
- `git reset --hard origin/main|master`
- `rm` で `/data/piper/output-*` / `/data/piper/dataset-*` やその親を消すもの、`find … -delete` (学習データ保護)。`cd` のあとの相対パス、`sudo`、`ssh` 先、`python -c` の文字列の中の `rm` も止めます
- `epoch=*.ckpt` / `checkpoints/` の削除 (チェックポイント保護)
- `npm publish` (リリースワークフロー経由を強制)
- `gh pr create` / `gh pr new` / `gh api repos/{o}/{r}/pulls` への POST / GraphQL の `createPullRequest` (`/create-pr` skill 内からの実行のみ許可)。skill の中かどうかは transcript で判定し、teammate のメッセージ (`isSidechain=true` + `agentId`) と task-notification (`origin.kind=task-notification`) だけを利用者の新しい入力と数えません。本文のタグだけでは除外しません。subagent から呼ばれたとき (hook の入力に `agent_id` があるとき) は、 main session ではなくその subagent の transcript (`<session>/subagents/agent-<agentId>.jsonl`) に `create-pr` の起動があり、 その後に lead からの新しい指示が無いときだけ許可します。 lead の `/create-pr` は subagent には効かず、 subagent の transcript が無い・読めないときは拒否します

判定は部分文字列ではなく、コマンドを shell と同じように区切って (`;` `&&` `||` `|` `&` 改行 `(` `)` `$( )`、前に付く `VAR=value` や `env` / `command` / `sudo`) から、コマンド名と引数の位置で行います。そのため次のものは止めません。

- 引用符の中身や `-m` の引数 (`git commit -m "...--no-verify..."`)、heredoc の本文、`echo` / `grep` などの引数に出てくるだけの文字列
- 名前に main を含むだけのブランチ (`feat/maintenance-fix`、`feat/domain-x`)

逆に、`echo x && git push --force origin main` のように前に `echo` があっても、後ろのコマンドは検査します。`bash -c '…'` / `sh -c` / `eval` / `ssh host '…'` の文字列、shell や `ssh` に渡す heredoc、`echo … | bash` は、中身をもう一度同じように解析します。振る舞いのテストは `.claude/hooks/test-guard-bash.sh` で、pre-commit の `guard-bash-behaviour` (CI では `pre-commit.yml`) から実行されます。

## Skills (手動起動)

### `/precheck [scope]`

lint + format + test を一括実行。引数で対象を絞れます (`python`/`rust`/`cs`/`go`/`js`/`cpp`/`all`)。未指定時は `git diff` から自動判定。

### `/check-pr-ready [skip-tests]`

PR 作成前の最終チェック (lint/test/横展開/docs/CHANGELOG/未コミット確認)。`/precheck` の上位版で、`/check-cross-runtime`・`docs/spec/feature-matrix.toml` の台帳・PR 本文の `## Runtime Coverage` による横展開の確認と、ドキュメント整合性も検証します。

### `/implement-cross-runtime`

同じ規則が 2 つ以上のランタイムにある新機能・振る舞いの変更・バグ修正の実装手順。model からも起動します。

1. 範囲の確定: 同じ規則を持つ全ランタイム、入口 (CLI・公開 API・言語コードの分岐)、変えた出力の読み手、同じ種類の処理を grep で列挙し、`docs/spec/feature-matrix.toml` に行を足す
2. 契約 (`docs/spec/_template-contract.toml` から) と共通 fixture を先に作る。期待値は正本の学習側 Python から
3. ランタイムごとの担当 (subagent) を並列に起動。指示の型は skill 本文にある (入口を通るテストで RED → GREEN、同じ種類の箇所の grep、範囲外は Issue にせず報告)
4. PR 本文の `## Runtime Coverage` に全ランタイムの行
5. dev だけで回る CI の組み合わせに影響するなら、PR ブランチで `workflow_dispatch` して緑を確かめる
6. 最後に `/check-cross-runtime`

全ランタイムを同じ PR で直し、直せないものは台帳の `gap` に理由を書きます (follow-up issue に回さない)。

### `/commit [optional message]`

CLAUDE.md のコミットルール (`--no-verify` 禁止、HEREDOC、適切な prefix) を強制した安全なコミット。

### `/run-tests [scope]`

各言語ランタイムのテストを CI と同条件でローカル実行。

### `/sync-docs [commit-range]`

**エージェントチームで全ドキュメントを監査・更新**。コード変更に対して CLAUDE.md / README / CHANGELOG / docs/features / docstring / version drift の整合性を 7 エージェント並列で監査し、必要な更新を提案・適用します。

**推奨フロー**:

1. 実装・テスト追加
2. `/sync-docs` でドキュメント監査 → 承認後に自動更新
3. `/commit` でコミット
4. `/check-pr-ready` → `/create-pr` で PR 作成

**監査エージェント**:

- Agent 1: CLAUDE.md (実装済み機能・ファイルパス・API 表)
- Agent 2: ルート README (主要機能 / ランタイム別機能サポート。対応の正本は `docs/spec/feature-matrix.toml`)
- Agent 3: ランタイム別 README (python_run, openjtalk-web, etc.)
- Agent 4: CHANGELOG (`changelog.d/` の断片。 `CHANGELOG.md` の `[Unreleased]` には足さない)
- Agent 5: docs/features / docs/spec
- Agent 6: docstring / JSDoc 整合性
- Agent 7: version drift (`docs/spec/release-versions.toml` canonical)

PR #349 で発生した「ドキュメント更新を一括で後付けする」パターンをコミット単位で防止します。

### `/reply-review <pr-number> [commit-hash]`

**レビューコメントへの返信 + thread resolve を自動化**。修正コミット後に呼び出すと、未解決の review thread を取得し、各コメントに対応内容 (コミットハッシュ付き) を返信して thread を resolve します。

**推奨フロー**:

1. レビュー指摘を修正
2. `/commit` でコミット
3. `git push` で PR に反映
4. `/reply-review <pr-number>` で返信 + resolve

**内部で使う API**:

- GraphQL `resolveReviewThread` mutation (thread resolve)
- REST API `POST /repos/{owner}/{repo}/pulls/{pr}/comments` with `in_reply_to` (返信投稿)

GitHub CLI (`gh`) の認証が必要です。`$1` を省略した場合は引数不足エラー、`$2` を省略した場合は `git rev-parse HEAD` の短縮ハッシュを使用します。

PR #349 / #350 のレビュー対応で手動実行していたワークフローを skill 化したものです。

### `/create-pr [base-branch] [--title <title>] [--no-watch]`

push → `.github/pull_request_template.md` 準拠の PR 本文で PR 作成 → CI 監視ループ → review thread 返信 + resolve までを 1 skill の inline フェーズで行います (他 skill を chain しない)。 PR 本文は `pr-metadata.yml` の `pr-body-validate` step (`scripts/check_pr_body.py`: Test Plan とその「未確認」 / Risk Level / Affected Components / Runtime Coverage / Type) を通る形で生成し、 push 前に同じスクリプトで確かめます。 `gh pr create` の直接実行は guard hook が block するため、 PR 作成は本 skill 経由です。

### `/watch-pr [pr-number]` / `/check-review-backlog [--pr <N>]`

既存 PR の CI checks (`gh pr checks --json name,state,bucket,...`) と未解決 review thread を 1 回集計する standalone skill。 継続監視は `/loop /watch-pr <PR>`。 `/check-review-backlog` は全 open PR の未解決 thread を日数で絞って表示します (read-only)。

### CircleCI (PR offload と Linux pilot)

GitHub Actions の required gate が正本です。同じリポジトリから dev への PR では、対応表
`.circleci/offload.toml` に載った Linux の job を CircleCI で回します (PR offload)。CircleCI は
GitHub App pipeline の trigger で自動で起動し (skill は起動しない)、結果は commit status
`ci/circleci: <job>` として `gh pr checks` に出ます。`/create-pr`・`/watch-pr` はこれも check として
監視し、失敗のログは CircleCI 側 (check の link の先) で読みます。required gate は対応表の job に
ついて Actions か CircleCI のどちらかの success を求めます。旧来の手動 pilot
(`run_circleci_pilot=true` など) は別物で、ユーザーが明示した時だけ起動します。どちらも
CircleCI の結果を review/approve の根拠にはしません。手順と判定は
[`docs/ci/circleci-pilot.md`](../docs/ci/circleci-pilot.md) を参照してください。

### その他の skill

| skill | 用途 |
|-------|------|
| `/release-prep` / `/prepare-release` | リリース前の version 確認 (read-mostly) と bump 適用案 + publish 順序ガイド |
| `/publish-model` | 学習 ckpt → ONNX export + sanity + RTF bench + HF upload |
| `/bump-deps` | ORT / openjtalk / ruff の canonical → mirror 同期 bump 案 |
| `/watch-ci-patterns` | workflow 単位の最近 run を集計し failure を flake / drift / env / test bug に分類 |
| `/check-loanword` / `/check-pua` / `/check-runtime-parity` / `/check-cross-runtime` / `/check-new-runtime-asset` | cross-runtime 同期検査。`/check-cross-runtime` と `/check-runtime-parity` は `RUNTIME_PATHS` のどれか (`src/python/` `src/python_run/` `src/rust/` `src/go/` `src/csharp/` `src/cpp/` `src/wasm/` `android/` `Sources/`) を変えたときに model からも起動する |
| `/skill-health` | skill / hook 自身の health check (frontmatter / script 参照 / trigger 衝突 / hook の shebang / settings.json の hook 参照)。 pre-commit hook `skill-health` と lint-gates.yml でも実行 |

## Pre-commit / pre-push gates

git hook 側の gate は `.pre-commit-config.yaml` に集約されています (数は `python scripts/check_doc_hook_count.py --print` で表示。 hook を足す PR どうしが衝突しないよう、 文書には数を書きません)。 Claude Code の hooks (上記) とは別の仕組みで、 Claude を使わない commit / push にも効きます。

| 段階 | 有効化 | 主な内容 |
|------|--------|---------|
| commit 時 (default stage) | `pre-commit install` | ruff check + format、 PUA / loanword 等の contract gate (対象ファイル変更時のみ)、 `action-pin-gate`、 `test-threshold-relaxation`、 ruff version sync など |
| push 時 (`stages: [pre-push]`) | `pre-commit install --hook-type pre-push` (opt-in) | `pre-push-contract-gates` (loanword / PUA / language parity / CHANGELOG unreleased / changelog.d 断片の 5 script を full-repo で実行)、 mypy-g2p、 cargo-clippy、 dotnet-format、 golangci-lint、 markdownlint-cli2、 codespell、 gitleaks、 hadolint、 editorconfig-checker |

個々の hook の trigger 条件 (`files:` / `stages:`) は `.pre-commit-config.yaml` の各 entry が正です。 CI 側では `.github/workflows/pre-commit.yml` が commit 段と pre-push 段 (`--hook-stage pre-push`) の hook を PR で実行し、 `lint-gates.yml` が contract gate 等を別 step で実行します。

CircleCI の PR offload と手動 pilot の構文・実行条件・止め方は
[`docs/ci/circleci-pilot.md`](../docs/ci/circleci-pilot.md) に集約します。手動 pilot は
default-off で、Actions の coverage や required contexts を減らしません。PR offload も required
contexts は変えず、対応表の job を Actions の代わりに CircleCI で回します。

## 依存

### 必須

- **Python 3** (どのフックでも fallback として使用)
- **Git Bash** (Windows) または bash (Unix)

### オプション (高速化)

- **jq** — インストールされていれば自動的に使用 (`jq` 不在時は Python フォールバック)

Windows での jq インストール (任意):

```sh
# Scoop
scoop install jq

# Chocolatey
choco install jq

# winget
winget install jqlang.jq
```

## 改行種について

`.claude/hooks/*.sh` は **LF (Unix)** 改行で保存される必要があります。これは `.gitattributes` の `*.sh text eol=lf` ルールで自動的に保証されます。

CRLF で保存されると Git Bash で以下のエラーが出ます:

```text
bash: $'\r': command not found
```

## デバッグ

### 個別フックのテスト

```bash
# guard-bash: 危険コマンドが正しくブロックされるか
echo '{"tool_input":{"command":"git push --force origin main"}}' | bash .claude/hooks/guard-bash.sh
bash .claude/hooks/test-guard-bash.sh   # 判定の振る舞いテスト一式

# prompt-guard: キーワードがリマインダーを生成するか
echo '{"prompt":"PR を作成してください"}' | bash .claude/hooks/prompt-guard.sh

# session-env: env 変数とブランチ情報の出力 (cwd の checkout を見る)
echo "{\"cwd\":\"$PWD\"}" | bash .claude/hooks/session-env.sh

# stop-warn-uncommitted: cwd の checkout に未コミット変更があれば decision=block
echo "{\"cwd\":\"$PWD\"}" | bash .claude/hooks/stop-warn-uncommitted.sh

# worktree-setup-reminder: git worktree add の後の案内
echo '{"cwd":"/repo","tool_input":{"command":"git worktree add -b x ../wt origin/dev"}}' \
  | bash .claude/hooks/worktree-setup-reminder.sh
```

### フックを一時無効化

`.claude/settings.json` の該当 hook をコメントアウト、または `.claude/settings.local.json` に空配列で上書き:

```json
{
  "hooks": {
    "PreToolUse": []
  }
}
```

## 設計思想

このディレクトリの自動化は、**phoneme timing PR (#349) で発生した以下の問題** を再発防止するために導入されました:

1. **CI で ruff lint/format が失敗** → ローカル実行を忘れていた
2. **ドキュメント更新漏れ** → 大きな機能追加時にリマインダーがなかった
3. **危険コマンド** → human review 前にうっかり実行するリスク
4. **未コミット変更の放置** → セッション終了時に気付かない

Hooks は **自動実行で予防**、Skills は **明示的に呼び出して使う一括ツール** という棲み分けです。
**問題 2** (ドキュメント更新漏れ) は `/sync-docs` skill でエージェントチームによる並列監査として解決しています。コミット前に呼び出すことで、PR #349 のような「後付けの一括ドキュメント更新」を避けられます。

## 既存 commands との関係

`.claude/commands/` にある `add-language.md` / `review-language.md` は **slash commands** として引き続き動作します。これらは `/add-language <lang>` / `/review-language <lang>` で起動できます。

新規追加した skills (`/precheck`, `/check-pr-ready`, `/commit`, `/run-tests`) は **frontmatter 付き** で同じく slash command として動作します。

## 関連ドキュメント

- [CLAUDE.md](../CLAUDE.md) — プロジェクト全体のルール
- [Claude Code hooks 公式ドキュメント](https://code.claude.com/docs/en/hooks)
- [Claude Code skills 公式ドキュメント](https://code.claude.com/docs/en/skills)
