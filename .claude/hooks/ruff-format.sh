#!/usr/bin/env bash
# PostToolUse hook: auto-format Python files after Claude edits them.
#
# Reads the tool input from stdin (JSON via Claude Code hooks contract),
# extracts the edited file path, and runs ruff format + check --fix on it.
#
# Only Python files under recognized piper-plus source directories are
# processed. All errors are silenced because PostToolUse cannot block
# the original tool result anyway, and we don't want the hook itself
# to fail the workflow.

set -uo pipefail

# Read JSON payload from stdin (Claude Code hooks contract)
INPUT=$(cat)

# Extract a JSON field from $INPUT. Prefers jq for speed; falls back to Python
# (which is always available in piper-plus dev environments).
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

# Claude Code on Windows supplies native paths (for example ``C:\repo\file.py``),
# while this hook runs under Git Bash, whose tools use ``/c/repo/file.py``.
# Normalize only Windows-looking paths so the source-tree and git-root checks
# below see the same path representation on both platforms.
to_shell_path() {
  local path="$1"
  if command -v cygpath >/dev/null 2>&1; then
    case "$path" in
      [A-Za-z]:*|*\\*)
        path=$(cygpath -u "$path" 2>/dev/null || printf '%s' "$path")
        ;;
    esac
  fi
  printf '%s' "$path"
}

# Extract the edited file path
FILE=$(to_shell_path "$(extract_field "tool_input.file_path")")

# Bail out early if no file path or not a Python file
case "$FILE" in
  "") exit 0 ;;
  *.py) ;;
  *) exit 0 ;;
esac

# Only process files inside known piper-plus Python source trees.
# Match both repository-relative paths (e.g. src/python_run/foo.py)
# and absolute or parent-prefixed paths (e.g. /repo/src/python_run/foo.py).
case "$FILE" in
  src/python/*|*/src/python/*|src/python_run/*|*/src/python_run/*|tools/benchmark/*|*/tools/benchmark/*|docker/*|*/docker/*) ;;
  *) exit 0 ;;
esac

# Run from the root of the checkout that holds the file, so uv finds that
# checkout's pyproject.toml and .venv. A git worktree outside the project
# (issue #1027) is its own checkout: running from CLAUDE_PROJECT_DIR (the main
# checkout) used the main checkout's environment, and resolved a relative
# path to the main checkout's copy of the file. A relative path is relative
# to the session's `cwd` from the hook input.
WORK_DIR=$(to_shell_path "$(extract_field "cwd")")
if [ -z "$WORK_DIR" ] || [ ! -d "$WORK_DIR" ]; then
  WORK_DIR=$(to_shell_path "${CLAUDE_PROJECT_DIR:-.}")
fi
case "$FILE" in
  /*) ;;
  *) FILE="${WORK_DIR%/}/${FILE}" ;;
esac

FILE_DIR=$(dirname "$FILE")
ROOT=""
if [ -d "$FILE_DIR" ]; then
  ROOT=$(git -C "$FILE_DIR" rev-parse --show-toplevel 2>/dev/null || true)
fi
# Outside any git repository: keep the old behaviour (project root).
cd "${ROOT:-${CLAUDE_PROJECT_DIR:-.}}" || exit 0

# Run ruff format and ruff check --fix.
# All errors are silenced; we never want the hook to surface noise.
if command -v uv >/dev/null 2>&1; then
  uv run ruff format "$FILE" >/dev/null 2>&1 || true
  uv run ruff check --fix "$FILE" >/dev/null 2>&1 || true
elif command -v ruff >/dev/null 2>&1; then
  ruff format "$FILE" >/dev/null 2>&1 || true
  ruff check --fix "$FILE" >/dev/null 2>&1 || true
fi

exit 0
