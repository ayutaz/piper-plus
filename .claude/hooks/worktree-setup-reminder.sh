#!/usr/bin/env bash
# PostToolUse hook (Bash): after `git worktree add`, remind Claude of the
# steps a new worktree needs before work starts (issue #1027).
#
# - `git worktree add -b <branch> <path> origin/dev` makes origin/dev the new
#   branch's upstream, so `git status` and a bare `git push` compare with and
#   target the wrong branch until `git branch --unset-upstream`.
# - A worktree has its own `.venv`. Without `uv sync --extra dev`, pytest and
#   pyyaml are missing and dozens of pre-commit hooks fail with ImportError.
# - `pre-commit install` so commits made there run the same gates.
#
# Only adds context; never blocks. Silent for every other command.

set -uo pipefail

INPUT=$(cat)

extract_field() {
  local field="$1"
  if command -v jq >/dev/null 2>&1; then
    printf '%s' "$INPUT" | jq -r ".${field} // empty" 2>/dev/null
  elif command -v python3 >/dev/null 2>&1; then
    printf '%s' "$INPUT" | python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
    for k in sys.argv[1].split("."):
        d = d.get(k) if isinstance(d, dict) else None
    print(d if d is not None else "")
except Exception:
    pass
' "$field" 2>/dev/null
  fi
}

CMD=$(extract_field "tool_input.command")
case "$CMD" in
  *worktree*add*) ;;
  *) exit 0 ;;
esac
CWD=$(extract_field "cwd")

strip_quotes() {
  local s="$1"
  s="${s#\"}"; s="${s%\"}"
  s="${s#\'}"; s="${s%\'}"
  printf '%s' "$s"
}

# Find `git [-C <dir>] [-c k=v] worktree add [options] <path>`.
# Splitting on whitespace is enough for the commands Claude writes; a path
# with spaces only loses the path in the message, not the reminder.
read -r -a WORDS <<< "$CMD"
FOUND=0
WT_PATH=""
GIT_C=""
HAS_BRANCH=0
n=${#WORDS[@]}
i=0
while [ "$i" -lt "$n" ]; do
  w="${WORDS[$i]}"
  if [ "$w" != "git" ] && [ "${w##*/}" != "git" ]; then
    i=$((i + 1))
    continue
  fi
  i=$((i + 1))
  c_dir=""
  # global options before the subcommand
  while [ "$i" -lt "$n" ]; do
    case "${WORDS[$i]}" in
      -C) c_dir=$(strip_quotes "${WORDS[$((i + 1))]:-}"); i=$((i + 2)) ;;
      -c) i=$((i + 2)) ;;
      -*) i=$((i + 1)) ;;
      *) break ;;
    esac
  done
  if [ "${WORDS[$i]:-}" != "worktree" ] || [ "${WORDS[$((i + 1))]:-}" != "add" ]; then
    continue
  fi
  i=$((i + 2))
  FOUND=1
  GIT_C="$c_dir"
  while [ "$i" -lt "$n" ]; do
    a="${WORDS[$i]}"
    case "$a" in
      '&&'|'||'|';'|'|'|'&') break ;;
      -b|-B) HAS_BRANCH=1; i=$((i + 2)) ;;
      -b*|-B*) HAS_BRANCH=1; i=$((i + 1)) ;;
      --reason) i=$((i + 2)) ;;
      -*) i=$((i + 1)) ;;
      *)
        if [ -z "$WT_PATH" ]; then
          WT_PATH=$(strip_quotes "${a%;}")
        fi
        i=$((i + 1))
        ;;
    esac
  done
  break
done

[ "$FOUND" = 1 ] || exit 0

if [ -n "$WT_PATH" ]; then
  case "$WT_PATH" in
    /*|~*) ;;
    *)
      base="${GIT_C:-$CWD}"
      if [ -n "$GIT_C" ] && [ "${GIT_C#/}" = "$GIT_C" ] && [ -n "$CWD" ]; then
        base="${CWD%/}/${GIT_C}"
      fi
      [ -n "$base" ] && WT_PATH="${base%/}/${WT_PATH}"
      ;;
  esac
else
  WT_PATH="<worktree>"
fi

MSG="### worktree の準備 (${WT_PATH})"$'\n'
MSG+="作った worktree で作業を始める前に、次を実行してください (Issue #1027):"$'\n'
if [ "$HAS_BRANCH" = 1 ]; then
  MSG+="- \`git -C ${WT_PATH} branch --unset-upstream\` — \`-b\` / \`-B\` で origin/dev から作ったブランチは upstream が origin/dev になり、\`git status\` の比較と bare \`git push\` の先を取り違える"$'\n'
fi
MSG+="- \`cd ${WT_PATH} && uv sync --extra dev\` — worktree の \`.venv\` に pytest / pyyaml が無いと pre-commit の hook が ImportError で落ちる (bare \`uv sync\` では dev 依存が入らない)"$'\n'
MSG+="- \`cd ${WT_PATH} && pre-commit install\` (または \`uvx pre-commit install\`) — commit 時の gate を有効にする"$'\n'

if command -v jq >/dev/null 2>&1; then
  jq -n --arg ctx "$MSG" '{
    hookSpecificOutput: {
      hookEventName: "PostToolUse",
      additionalContext: $ctx
    }
  }'
elif command -v python3 >/dev/null 2>&1; then
  python3 -c '
import json, sys
print(json.dumps({
    "hookSpecificOutput": {
        "hookEventName": "PostToolUse",
        "additionalContext": sys.argv[1]
    }
}))
' "$MSG"
fi

exit 0
