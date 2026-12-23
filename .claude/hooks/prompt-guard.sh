#!/usr/bin/env bash
# UserPromptSubmit hook: inject contextual reminders based on keywords.
#
# Detects high-impact keywords in the user prompt (PR creation,
# commits, training, language addition, etc.) and adds small reminders
# from CLAUDE.md to the conversation context. Never blocks.

set -uo pipefail

INPUT=$(cat)

# Extract a JSON field from $INPUT. Prefers jq for speed; falls back to Python.
extract_field() {
  local field="$1"
  if command -v jq >/dev/null 2>&1; then
    printf '%s' "$INPUT" | jq -r ".${field} // empty" 2>/dev/null
  elif command -v python >/dev/null 2>&1; then
    printf '%s' "$INPUT" | python -c '
import json, sys
try:
    d = json.load(sys.stdin)
    for k in sys.argv[1].split("."):
        if not isinstance(d, dict):
            d = None
            break
        d = d.get(k)
    print(d if d is not None else "")
except Exception:
    pass
' "$field" 2>/dev/null
  fi
}

PROMPT=$(extract_field "prompt")

if [ -z "$PROMPT" ]; then
  exit 0
fi

NOTES=""

case "$PROMPT" in
  *"PR作成"*|*"PR を作成"*|*"PRを作成"*|*"プルリク"*|*"pull request"*|*"pull-request"*)
    NOTES+=$'### PR 作成リマインダー\n'
    NOTES+=$'- PR 先は **dev** ブランチ (CLAUDE.md)\n'
    NOTES+=$'- PR は `/create-pr` skill で作る (`gh pr create` の直接実行は guard-bash.sh が拒否する)\n'
    NOTES+=$'- 事前に `/check-pr-ready` skill か手動で次を実行:\n'
    NOTES+=$'  - `uv run ruff check src/python_run/ src/python/`\n'
    NOTES+=$'  - `uv run ruff format --check src/python_run/ src/python/`\n'
    NOTES+=$'  - `uv sync --extra dev` のあと `uv run --no-sync pytest src/python_run/tests/ --no-cov`\n'
    NOTES+=$'- PR タイトルは 70 文字以内\n'
    ;;
esac

case "$PROMPT" in
  *"コミット"*|*"git commit"*|*"commit して"*)
    NOTES+=$'### コミットリマインダー\n'
    NOTES+=$'- `--no-verify` / `--no-gpg-sign` は禁止 (CLAUDE.md)\n'
    NOTES+=$'- `git add -A` / `git add .` は避けて、ファイル指定で `git add <file>`\n'
    NOTES+=$'- `.env` / credentials は誤コミット禁止\n'
    NOTES+=$'- メッセージは 1-2 文、why を強調、HEREDOC 形式\n'
    NOTES+=$'- 既存コミットの `--amend` は明示要求がない限り禁止\n'
    NOTES+=$'- **大規模変更 (>100 行 or 新規 API)** なら `/sync-docs` でドキュメント監査を先に実行\n'
    NOTES+=$'- 推奨フロー: `/sync-docs` → `/commit` → `/create-pr`\n'
    ;;
esac

case "$PROMPT" in
  *"学習開始"*|*"学習を開始"*|*"training"*|*"ファインチューニング"*|*"fine-tune"*|*"finetune"*)
    NOTES+=$'### 学習開始リマインダー\n'
    NOTES+=$'- CLAUDE.md の Template A (事前学習) / Template B (finetune) を参照\n'
    NOTES+=$'- 精度の既定は `--precision bf16-mixed` (Template A/B)。T4 など sm_75 以下は `16-mixed`、`32-true` は数値再現性を優先するときだけ\n'
    NOTES+=$'- WavLM は Ada 6000 / RTX 5090 で使える (Template の既定は有効)。`--no-wavlm` は T4 (VRAM 16GB) のように VRAM が足りないときだけ\n'
    NOTES+=$'- NCCL: `NCCL_DEBUG=WARN NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1`\n'
    NOTES+=$'- 学習時間は見送り理由にならない (必要な学習は時間がかかっても回す)\n'
    ;;
esac

case "$PROMPT" in
  *"言語追加"*|*"新言語"*|*"add language"*|*"言語を追加"*)
    NOTES+=$'### 新言語追加リマインダー\n'
    NOTES+=$'- `/add-language <lang-code>` skill を使用\n'
    NOTES+=$'- 手順は `/add-language` の本文に従う。Python G2P が正本で、ほかのランタイム (Rust / Go / C# / WASM / C++ / Kotlin / Swift) へ反映する\n'
    NOTES+=$'- 範囲の確定・契約と共通 fixture・ランタイムごとの担当は `/implement-cross-runtime` の手順に従う\n'
    NOTES+=$'- 反映漏れは `/check-cross-runtime` と `/check-runtime-parity` で確かめる\n'
    NOTES+=$'- 区切りごとにコミット推奨\n'
    NOTES+=$'- 完了後 `/review-language <lang-code>` で 10 エージェント並列レビュー\n'
    ;;
esac

# Implementation / bug-fix requests. English words are matched on word
# boundaries of the lower-cased prompt so `prefix` / `suffix` do not fire.
PROMPT_LC=" $(printf '%s' "$PROMPT" | LC_ALL=C tr '[:upper:]' '[:lower:]' | LC_ALL=C tr -c 'a-z0-9\n' ' ') "
IMPLEMENT_HIT=""
case "$PROMPT" in
  *"修正"*|*"実装"*|*"直して"*|*"直す"*|*"バグ"*|*"不具合"*|*"新機能"*|*"機能追加"*|*"機能を追加"*|*"言語追加"*|*"新言語"*|*"言語を追加"*)
    IMPLEMENT_HIT=1 ;;
esac
case "$PROMPT_LC" in
  *" fix "*|*" fixes "*|*" bugfix "*|*" feat "*|*" feature "*|*" implement "*|*" implementation "*|*" bug "*|*" add language "*)
    IMPLEMENT_HIT=1 ;;
esac
if [ -n "$IMPLEMENT_HIT" ]; then
  NOTES+=$'### 横展開リマインダー (実装・修正)\n'
  NOTES+=$'- 同じ規則が 2 つ以上のランタイムにあるなら、コードを書く前に `/implement-cross-runtime` の手順に従う\n'
  NOTES+=$'- 全ランタイムを同じ PR で直す。直せないものは `docs/spec/feature-matrix.toml` の gap に理由を書く (follow-up issue にしない)\n'
  NOTES+=$'- 契約と共通 fixture を先に作り、期待値は正本の学習側 Python から取る\n'
  NOTES+=$'- テストは本番の入口 (CLI / 公開 API / 言語コードの分岐) を通し、全ランタイムで RED → GREEN を記録する\n'
  NOTES+=$'- 変えた出力の読み手と、同じ種類の処理 (ライブラリの暗黙の処理を含む) を grep で列挙する\n'
  NOTES+=$'- 最後に `/check-cross-runtime`、PR 本文の `## Runtime Coverage` に全ランタイムの行\n'
fi

case "$PROMPT" in
  *"テスト追加"*|*"add test"*|*"テストを追加"*)
    NOTES+=$'### テスト追加リマインダー\n'
    NOTES+=$'- パッケージは `uv pip install` ではなく `uv add` (依存を pyproject.toml と uv.lock に残す)\n'
    NOTES+=$'- テストは `uv run pytest` 経由で実行 (プロジェクトの環境で動かす)\n'
    NOTES+=$'- 先に `uv sync --extra dev` (pytest-cov などの dev 依存を入れる。bare `uv sync` では pytest が exit 4 で止まる)\n'
    NOTES+=$'- 実行は `uv run --no-sync pytest <dir> --no-cov` (CLAUDE.md「ローカルテスト実行」)\n'
    ;;
esac

case "$PROMPT" in
  *"ドキュメント"*|*"docs "*|*"README"*|*"CLAUDE.md"*|*"CHANGELOG"*)
    NOTES+=$'### ドキュメント更新リマインダー\n'
    NOTES+=$'- `/sync-docs` でエージェントチームによる一括監査・更新が可能\n'
    NOTES+=$'- 監査対象: CLAUDE.md / README / CHANGELOG / docs/features / docstring\n'
    NOTES+=$'- 大規模コード変更後は `/sync-docs` → `/commit` のフローを推奨\n'
    ;;
esac

case "$PROMPT" in
  *"レビュー"*|*"review comment"*|*"レビューコメント"*|*"resolve"*|*"レビューに返信"*|*"PR のコメント"*)
    NOTES+=$'### レビュー対応リマインダー\n'
    NOTES+=$'- `/reply-review <pr-number>` skill で返信 + resolve を自動化できます\n'
    NOTES+=$'- 修正をコミットしてから skill を実行するフロー:\n'
    NOTES+=$'  1. レビュー指摘を修正\n'
    NOTES+=$'  2. `/commit` でコミット (適切な prefix 付き)\n'
    NOTES+=$'  3. `git push` で PR に反映\n'
    NOTES+=$'  4. `/reply-review <pr-number>` で返信 + resolve\n'
    NOTES+=$'- GraphQL API を使うため `gh` CLI が認証済みである必要があります\n'
    ;;
esac

if [ -n "$NOTES" ]; then
  if command -v jq >/dev/null 2>&1; then
    jq -n --arg ctx "$NOTES" '{
      hookSpecificOutput: {
        hookEventName: "UserPromptSubmit",
        additionalContext: $ctx
      }
    }'
  elif command -v python >/dev/null 2>&1; then
    python -c '
import json, sys
print(json.dumps({
    "hookSpecificOutput": {
        "hookEventName": "UserPromptSubmit",
        "additionalContext": sys.argv[1]
    }
}))
' "$NOTES"
  fi
fi

exit 0
