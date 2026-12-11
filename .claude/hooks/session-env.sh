#!/usr/bin/env bash
# SessionStart hook: inject env vars and project status into the session.
#
# - Appends piper-plus default environment variables to CLAUDE_ENV_FILE
#   when Claude provides one (used during startup/resume).
# - Reports current branch and HEAD commit + key CLAUDE.md rules so Claude
#   has consistent context regardless of when the session begins.

set -uo pipefail

# Set environment variables for the session if Claude provides an env file
if [ -n "${CLAUDE_ENV_FILE:-}" ] && [ -f "${CLAUDE_ENV_FILE}" ]; then
  {
    echo 'export NCCL_DEBUG=WARN'
    echo 'export NCCL_P2P_DISABLE=1'
    echo 'export NCCL_IB_DISABLE=1'
    echo 'export PYTHONDONTWRITEBYTECODE=1'
  } >> "$CLAUDE_ENV_FILE"
fi

INPUT=$(cat 2>/dev/null || true)

# The session's working directory from the hook input. When Claude starts in a
# git worktree outside the project (issue #1027), CLAUDE_PROJECT_DIR is still
# the main checkout, whose branch is not the one being worked on.
WORK_DIR=""
if command -v jq >/dev/null 2>&1; then
  WORK_DIR=$(printf '%s' "$INPUT" | jq -r '.cwd // empty' 2>/dev/null || true)
elif command -v python3 >/dev/null 2>&1; then
  WORK_DIR=$(printf '%s' "$INPUT" | python3 -c '
import json, sys
try:
    print(json.load(sys.stdin).get("cwd") or "")
except Exception:
    pass
' 2>/dev/null || true)
fi
if [ -z "$WORK_DIR" ] || [ ! -d "$WORK_DIR" ]; then
  WORK_DIR="${CLAUDE_PROJECT_DIR:-.}"
fi

# Gather basic git information
BRANCH="(no-git)"
HEAD=""
DIRTY=""
if git -C "$WORK_DIR" rev-parse --git-dir >/dev/null 2>&1; then
  BRANCH=$(git -C "$WORK_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "unknown")
  HEAD=$(git -C "$WORK_DIR" log -1 --oneline 2>/dev/null || echo "")
  if [ -n "$(git -C "$WORK_DIR" status --porcelain 2>/dev/null)" ]; then
    DIRTY="(未コミット変更あり)"
  fi
fi

CONTEXT="### piper-plus セッション開始
- ブランチ: ${BRANCH} ${DIRTY}
- 直近: ${HEAD}

### CLAUDE.md キールール (要約)
- PR 先は **dev** ブランチ。PR は \`/create-pr\` で作る (\`gh pr create\` の直接実行は拒否される)
- \`git commit --no-verify\` / \`--no-gpg-sign\` 禁止
- パッケージ追加は \`uv add\` (\`uv pip install\` 禁止)
- Python のテスト: \`uv sync --extra dev\` のあと \`uv run --no-sync pytest <dir> --no-cov\`
- 学習: 精度の既定は \`--precision bf16-mixed\`。WavLM は Ada 6000 / RTX 5090 で使える (\`--no-wavlm\` は T4 など VRAM が足りないときだけ)
- worktree を作ったら: \`git -C <path> branch --unset-upstream\` (\`-b\` で作ったとき)、\`uv sync --extra dev\`、\`pre-commit install\`
- ファイル編集後は ruff format/check が hook で自動実行されます
"

if command -v jq >/dev/null 2>&1; then
  jq -n --arg ctx "$CONTEXT" '{
    hookSpecificOutput: {
      hookEventName: "SessionStart",
      additionalContext: $ctx
    }
  }'
elif command -v python >/dev/null 2>&1; then
  python -c '
import json, sys
print(json.dumps({
    "hookSpecificOutput": {
        "hookEventName": "SessionStart",
        "additionalContext": sys.argv[1]
    }
}))
' "$CONTEXT"
fi

exit 0
