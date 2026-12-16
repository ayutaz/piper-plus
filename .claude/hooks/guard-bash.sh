#!/usr/bin/env bash
# PreToolUse(Bash) hook: block dangerous commands before execution.
#
# Reads the tool input from stdin and inspects the bash command.
# If the command matches a dangerous pattern, emits a JSON deny
# decision so Claude Code refuses to run it and surfaces the reason.
#
# Patterns are derived from CLAUDE.md rules and piper-plus operational
# safety policy.
#
# 判定の仕組み (#1026):
#   コマンド文字列を部分文字列で見ると、 `feat/maintenance-fix` の "main" や
#   `-m "...--no-verify..."` のような引数の中身で誤検知し、 逆に `gh  pr create`
#   や `echo x && git push --force origin main` を見逃す。 そこで awk で
#   shell の字句解析を近似し、 「1 つの単純コマンド = コマンド名 + 引数の並び」
#   に分けてから、 コマンド名と引数の位置で判定する。
#     - 区切り: `;` `&&` `||` `|` `&` 改行 `(` `)`、 `$( )` と `` ` ` ``
#     - 引用符を外した 1 語を 1 引数として扱う (引用符の中の区切りは区切らない)
#     - 前に付く `VAR=value`、 `env` / `command` / `sudo` / `nohup` などの前置き、
#       `if` / `then` / `do` などの予約語は外す
#     - heredoc の本文と `>` の書き込み先は引数に入れない
#     - `bash -c` / `sh -c` / `eval` / `ssh host '…'` の文字列、 shell や ssh に
#       渡す heredoc、 `echo … | bash` は、 中身をもう一度解析する
#   本番データの削除だけは、 中身を解析できない文字列 (`python -c` や python の
#   heredoc) にも `rm … /data/piper/output-` のような形があれば止める。 ただし
#   echo / cat / grep / git / gh などの「文字列を扱うだけ」のコマンドの引数と
#   heredoc の本文は見ない。
#
# macOS の /bin/bash 3.2 で動くこと (連想配列などの bash 4 の機能を使わない)。
# awk は BWK awk (macOS) / mawk / gawk のどれでも動く書き方にする。
# 振る舞いのテスト: .claude/hooks/test-guard-bash.sh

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

CMD=$(extract_field "tool_input.command")

if [ -z "$CMD" ]; then
  exit 0
fi

deny() {
  local reason="$1"
  if command -v jq >/dev/null 2>&1; then
    jq -n --arg reason "$reason" '{
      hookSpecificOutput: {
        hookEventName: "PreToolUse",
        permissionDecision: "deny",
        permissionDecisionReason: $reason
      }
    }'
  elif command -v python >/dev/null 2>&1; then
    python -c '
import json, sys
print(json.dumps({
    "hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": sys.argv[1]
    }
}))
' "$reason"
  fi
  exit 0
}

# --- 拒否の理由 -------------------------------------------------------------
MSG_PROD="本番の学習出力/データセットを削除しようとしています。誤操作防止のため、手動で実行してください。"
MSG_CKPT="チェックポイントファイル/ディレクトリの削除はユーザー確認が必要です。"
MSG_FORCE="保護ブランチ (main / master / dev) への force push は禁止されています (--force / -f / --force-with-lease / + 付きの refspec)。手動で実行してください。"
MSG_FORCE_UNKNOWN="push 先のブランチを判定できない force push は止めています。git push --force-with-lease origin HEAD:refs/heads/<branch> のように push 先を明示してください。"
MSG_DELETE="保護ブランチ (main / master / dev) を削除する push は禁止されています。"
MSG_MIRROR="git push --mirror はリモートのブランチを上書き・削除するため禁止されています。"
MSG_RESET="main/master からの hard reset はユーザー承認が必要です。"
MSG_NOVERIFY="git commit --no-verify (-n) は CLAUDE.md のルールで禁止されています。pre-commit hook の失敗は原因を修正してください。"
MSG_PUSH_NOVERIFY="git push --no-verify は禁止されています。"
MSG_NOGPG="--no-gpg-sign は禁止されています (CLAUDE.md)。"
MSG_HOOKSPATH="core.hooksPath を変えて hook を飛ばす操作 (git -c core.hooksPath=… / git config core.hooksPath …) は禁止されています。pre-commit hook の失敗は原因を修正してください。"
MSG_NPM="npm publish は手動で行わず、release ワークフロー経由で実行してください。"
MSG_PR="gh pr create の直接実行は禁止です (gh pr new と gh api での PR 作成を含む)。/create-pr skill を使うと、 構造化 PR 本文での作成から CI 監視・review thread 対応までを同じ skill 内で行います。このコマンドは丸ごと実行されていません。git push などをつないでいた場合は、push は別のコマンドに分けて実行してください。"
MSG_PR_SUBAGENT="subagent からの gh pr create は、 その subagent 自身の transcript に /create-pr skill の起動 (Skill tool で create-pr) があり、 その後に lead からの新しい指示が無いときだけ許可します。 見つからないか、 transcript を読めませんでした (lead の /create-pr は subagent には効きません)。 subagent の中で Skill tool から create-pr を呼び直すか、 PR の作成を lead に任せてください。このコマンドは丸ごと実行されていません。git push などをつないでいた場合は、push は別のコマンドに分けて実行してください。"
MSG_DEEP="bash -c / eval / ssh の入れ子が深すぎて判定できません。コマンドを分けて実行してください。"
MSG_PARSE="guard-bash.sh がコマンドを解析できませんでした (awk の失敗)。.claude/hooks/test-guard-bash.sh で原因を確かめてください。"

msg_upstream() {
  local cur=$1 up_remote=$2 up_merge=$3 up="なし"
  [ -n "$up_remote$up_merge" ] && up="${up_remote:-?}/${up_merge#refs/heads/}"
  printf '%s' "素の git push は、upstream が origin/${cur} のときだけ許可しています (現在のブランチ: ${cur}、upstream: ${up})。worktree のブランチは origin/dev を追跡していることがあり、push.default によっては dev に push されます。push 先を明示して git push -u origin HEAD:refs/heads/${cur} を実行してください。"
}

# --- 字句解析 (awk) ---------------------------------------------------------
# 出力は 1 行 1 レコードで、 フィールドを \037 で区切る。
#   C <depth> <remote>                  入れ子の文字列の解析を始めた
#   S <depth> <remote> <piped> <assigns> <cmd> <arg>...
#                                       単純コマンド 1 つ (cmd は basename)
#   T prod|ckpt                         解析できない文字列の中の削除
#   X                                   入れ子が深すぎる
#   E                                   最後まで解析できた
# remote=1 は ssh の先で動くコマンド (パスはリモートのもの)。
# shellcheck disable=SC2016  # awk のプログラムなので $ は展開しない
TOKENIZER_AWK='
function new_seg() { NSEG++; WN[NSEG] = 0; HB[NSEG] = ""; PIPE[NSEG] = 0; CMDB[NSEG] = ""; return NSEG }

function finish(seg, word, redir, htab) {
  if (redir == 1) return
  if (redir == 2) { HQN++; HQSEG[HQN] = seg; HQDELIM[HQN] = word; HQTAB[HQN] = htab; return }
  if (redir == 3) { HB[seg] = HB[seg] word "\n"; return }
  WN[seg]++; W[seg, WN[seg]] = word
}

function read_heredocs(   k, nl, line, cmp, body) {
  for (k = 1; k <= HQN; k++) {
    body = ""
    while (P <= L) {
      nl = index(substr(S, P), "\n")
      if (nl == 0) { line = substr(S, P); P = L + 1 } else { line = substr(S, P, nl - 1); P += nl }
      cmp = line
      if (HQTAB[k]) sub(/^\t+/, "", cmp)
      if (cmp == HQDELIM[k]) break
      body = body line "\n"
    }
    HB[HQSEG[k]] = HB[HQSEG[k]] body
  }
  HQN = 0
}

function parse_sq(   out, c) {
  out = ""
  while (P <= L) {
    c = substr(S, P, 1); P++
    if (c == "\047") return out
    out = out c
  }
  return out
}

function parse_ansi(   out, c, c2) {
  out = ""
  while (P <= L) {
    c = substr(S, P, 1)
    if (c == "\047") { P++; return out }
    if (c == "\\") {
      c2 = substr(S, P + 1, 1); P += 2
      if (c2 == "n") out = out "\n"; else if (c2 == "t") out = out "\t"; else out = out c2
      continue
    }
    out = out c; P++
  }
  return out
}

function parse_dq(   out, c, c2) {
  out = ""
  while (P <= L) {
    c = substr(S, P, 1)
    if (c == "\"") { P++; return out }
    if (c == "\\") {
      c2 = substr(S, P + 1, 1)
      if (c2 == "\"" || c2 == "\\" || c2 == "$" || c2 == "`") { out = out c2; P += 2 }
      else if (c2 == "\n") P += 2
      else { out = out c; P++ }
      continue
    }
    if (c == "$" && substr(S, P + 1, 1) == "(") { P += 2; parse_cmd(")"); out = out "$(...)"; continue }
    if (c == "`") { P++; parse_cmd("`"); out = out "`...`"; continue }
    out = out c; P++
  }
  return out
}

# endch: "" (文字列の終わりまで) / ")" ($( ) の終わり) / "`"
function parse_cmd(endch,   seg, word, inword, redir, htab, pd, c, c2, old, j) {
  seg = new_seg(); word = ""; inword = 0; redir = 0; htab = 0; pd = 0
  while (P <= L) {
    c = substr(S, P, 1)
    if (c == "`" && endch == "`") { P++; break }
    if (c == "\\") {
      c2 = substr(S, P + 1, 1); P += 2
      if (c2 != "\n" && c2 != "") { word = word c2; inword = 1 }
      continue
    }
    if (c == "\047") { P++; word = word parse_sq(); inword = 1; continue }
    if (c == "$" && substr(S, P + 1, 1) == "\047") { P += 2; word = word parse_ansi(); inword = 1; continue }
    if (c == "\"") { P++; word = word parse_dq(); inword = 1; continue }
    if (c == "$" && substr(S, P + 1, 1) == "(") { P += 2; parse_cmd(")"); word = word "$(...)"; inword = 1; continue }
    if (c == "`") { P++; parse_cmd("`"); word = word "`...`"; inword = 1; continue }
    if (c == " " || c == "\t") {
      if (inword) { finish(seg, word, redir, htab); redir = 0 }
      word = ""; inword = 0; P++; continue
    }
    if (c == "#" && !inword) {
      j = index(substr(S, P), "\n")
      if (j == 0) P = L + 1; else P += j - 1
      continue
    }
    if (c == "&" && substr(S, P + 1, 1) == ">") {
      if (inword) finish(seg, word, redir, htab)
      word = ""; inword = 0; P += 2
      if (substr(S, P, 1) == ">") P++
      redir = 1; continue
    }
    if (c == "<" || c == ">") {
      if (inword && word !~ /^[0-9]+$/) finish(seg, word, redir, htab)
      word = ""; inword = 0
      if (substr(S, P, 3) == "<<<") { P += 3; redir = 3; continue }
      if (substr(S, P, 2) == "<<") {
        P += 2; htab = 0
        if (substr(S, P, 1) == "-") { P++; htab = 1 }
        redir = 2; continue
      }
      if (substr(S, P, 2) == "<(" || substr(S, P, 2) == ">(") { P += 2; parse_cmd(")"); redir = 0; continue }
      c2 = substr(S, P + 1, 1)
      if (c2 == ">" || c2 == "&" || c2 == "|" || (c == "<" && c2 == ">")) P += 2; else P++
      redir = 1; continue
    }
    if (c == "\n" || c == ";" || c == "&" || c == "|" || c == "(" || c == ")") {
      if (inword) finish(seg, word, redir, htab)
      word = ""; inword = 0; redir = 0
      c2 = substr(S, P + 1, 1)
      if (c == "\n") { P++; if (HQN > 0) read_heredocs(); seg = new_seg(); continue }
      if (c == ")") {
        P++
        if (pd > 0) { pd--; seg = new_seg(); continue }
        if (endch == ")") break
        seg = new_seg(); continue
      }
      if (c == "(") { P++; pd++; seg = new_seg(); continue }
      if (c == "|") {
        if (c2 == "|") { P += 2; seg = new_seg(); continue }
        P += (c2 == "&") ? 2 : 1
        old = seg; seg = new_seg(); PIPE[seg] = old; continue
      }
      if (c == "&") { P += (c2 == "&") ? 2 : 1; seg = new_seg(); continue }
      P++; seg = new_seg(); continue
    }
    word = word c; inword = 1; P++
  }
  if (inword) finish(seg, word, redir, htab)
}

function join(s, from, to,   k, out) {
  out = ""
  for (k = from; k <= to; k++) out = out (k > from ? " " : "") W[s, k]
  return out
}

function ssh_takes_arg(w,   k, ch) {
  for (k = 2; k <= length(w); k++) {
    ch = substr(w, k, 1)
    if (index("BbcDEeFIiJLlmOopQRSWw", ch)) return (k == length(w))
  }
  return 0
}

# 1: 本番データの削除 / 2: チェックポイントの削除 / 0: なし
function danger_text(t) {
  if (t ~ PROD_RM) return 1
  if (t ~ CKPT_RM1 || t ~ CKPT_RM2) return 2
  return 0
}

function text_check(s, i, n,   k, r) {
  for (k = i + 1; k <= n; k++) {
    r = danger_text(W[s, k])
    if (r) { print "T" US (r == 1 ? "prod" : "ckpt"); return }
  }
  if (HB[s] != "") {
    r = danger_text(HB[s])
    if (r) print "T" US (r == 1 ? "prod" : "ckpt")
  }
}

# shell や ssh の標準入力に渡る文字列 (heredoc / here-string / echo … |) を解析する
function feed_stdin(s, depth, remote,   p, k, t) {
  if (HB[s] != "") { run_string(HB[s], depth + 1, remote); return }
  p = PIPE[s]
  if (!p) return
  if (CMDB[p] == "echo" || CMDB[p] == "printf") {
    k = CMDI[p] + 1
    while (k <= WN[p] && W[p, k] ~ /^-[neE]+$/) k++
    t = join(p, k, WN[p])
    gsub(/\\n/, "\n", t)
    run_string(t, depth + 1, remote)
  } else if (CMDB[p] == "cat" && HB[p] != "") {
    run_string(HB[p], depth + 1, remote)
  }
}

function handle(s, depth, remote,   n, i, w, base, assigns, j, k, hasc, rec) {
  n = WN[s]; i = 1; assigns = ""
  while (i <= n) {
    w = W[s, i]
    if (w ~ /^[A-Za-z_][A-Za-z0-9_]*\+?=/) { assigns = assigns (assigns == "" ? "" : " ") w; i++; continue }
    if (index(RESERVED, " " w " ")) {
      i++
      if (w == "time") while (i <= n && W[s, i] ~ /^-/) i++
      continue
    }
    base = w; sub(/.*\//, "", base)
    if (base == "env") {
      i++
      while (i <= n) {
        w = W[s, i]
        if (w == "-S" || w == "--split-string") { run_string(join(s, i + 1, n), depth + 1, remote); return }
        if (w ~ /^-/) { if (w == "-u" || w == "-C" || w == "--unset" || w == "--chdir") i++; i++; continue }
        if (w ~ /^[A-Za-z_][A-Za-z0-9_]*=/) { assigns = assigns " " w; i++; continue }
        break
      }
      continue
    }
    if (base == "command" || base == "builtin") {
      i++
      while (i <= n && W[s, i] ~ /^-/) { if (W[s, i] ~ /[vV]/) return; i++ }
      continue
    }
    if (base == "exec") { i++; while (i <= n && W[s, i] ~ /^-/) { if (W[s, i] == "-a") i++; i++ }; continue }
    if (base == "nohup") { i++; continue }
    if (base == "nice") { i++; while (i <= n && W[s, i] ~ /^-/) { if (W[s, i] == "-n") i++; i++ }; continue }
    if (base == "timeout") { i++; while (i <= n && W[s, i] ~ /^-/) { if (W[s, i] == "-s" || W[s, i] == "-k") i++; i++ }; i++; continue }
    if (base == "sudo" || base == "doas") {
      i++
      while (i <= n && W[s, i] ~ /^-/) {
        if (W[s, i] == "--") { i++; break }
        if (W[s, i] ~ /^-[ugpChDrtUTR]$/) i++
        i++
      }
      continue
    }
    if (base == "xargs") { i++; while (i <= n && W[s, i] ~ /^-/) { if (W[s, i] ~ /^-[InLPdEsa]$/) i++; i++ }; continue }
    if (base == "stdbuf") { i++; while (i <= n && W[s, i] ~ /^-/) { if (W[s, i] ~ /^-[ioe]$/) i++; i++ }; continue }
    break
  }
  if (i > n) return
  base = W[s, i]; sub(/.*\//, "", base)
  CMDB[s] = base; CMDI[s] = i

  rec = "S" US depth US remote US (PIPE[s] ? 1 : 0) US assigns US base
  for (k = i + 1; k <= n; k++) { w = W[s, k]; gsub(/\n/, " ", w); gsub(US, " ", w); rec = rec US w }
  print rec

  if (index(SHELLS, " " base " ")) {
    hasc = 0
    for (j = i + 1; j <= n; j++) {
      w = W[s, j]
      if (w == "--") { j++; break }
      if (w ~ /^-[A-Za-z]+$/) { if (index(w, "c")) hasc = 1; if (w ~ /[oO]$/) j++; continue }
      if (w ~ /^\+[oO]$/) { j++; continue }
      if (w ~ /^--/) { if (w == "--rcfile" || w == "--init-file") j++; continue }
      break
    }
    if (hasc) { if (j <= n) run_string(W[s, j], depth + 1, remote); return }
    if (j <= n) return
    feed_stdin(s, depth, remote)
    return
  }
  if (base == "eval") { run_string(join(s, i + 1, n), depth + 1, remote); return }
  if (base == "ssh") {
    for (j = i + 1; j <= n; j++) {
      w = W[s, j]
      if (w == "--") { j++; break }
      if (w ~ /^-/) { if (ssh_takes_arg(w)) j++; continue }
      break
    }
    if (j + 1 <= n) { run_string(join(s, j + 1, n), depth + 1, 1); return }
    feed_stdin(s, depth, 1)
    return
  }
  if (!index(SINK, " " base " ") && base != "rm") text_check(s, i, n)
}

function run_string(str, depth, remote,   a, b, s) {
  if (depth > 6) { print "X"; return }
  S = str; L = length(S); P = 1; HQN = 0
  a = NSEG + 1
  parse_cmd("")
  b = NSEG
  print "C" US depth US remote
  for (s = a; s <= b; s++) handle(s, depth, remote)
}

BEGIN {
  US = "\037"
  NSEG = 0; HQN = 0
  # 文字列を出力・比較・保存するだけで、 中身を実行しないコマンド
  SINK = " echo printf cat tee grep egrep fgrep rg ag git gh head tail wc less more sort uniq diff jq column true false test [ : cd ls "
  SHELLS = " sh bash zsh dash ksh "
  RESERVED = " ! { } then else elif do if while until done fi esac time "
  PROD_RM = "(^|[^A-Za-z0-9_./-])rm[ \t][^;&|\n]*/data/piper/(output|dataset)-"
  CKPT_RM1 = "(^|[^A-Za-z0-9_./-])rm[ \t][^;&|\n]*epoch=[^;&|\n]*[.]ckpt"
  CKPT_RM2 = "(^|[^A-Za-z0-9_./-])rm[ \t][^;&|\n]*checkpoints/"
  run_string(ENVIRON["GUARD_BASH_CMD"], 0, 0)
  print "E"
  exit
}
'

split_commands() {
  GUARD_BASH_CMD="$1" LC_ALL=C awk "$TOKENIZER_AWK" </dev/null
}

# --- パスの扱い ---------------------------------------------------------------
CUR_REMOTE=0

normalize_path() {
  local p="$1/" out="" seg
  p=${p#/}
  while [ -n "$p" ]; do
    seg=${p%%/*}
    p=${p#*/}
    case "$seg" in
      ""|.) ;;
      ..) out=${out%/*} ;;
      *) out="$out/$seg" ;;
    esac
  done
  printf '%s' "${out:-/}"
}

# resolve_path <dir> <path>: 絶対パスにする。 解決できなければ空を返す。
resolve_path() {
  local dir=$1 p=$2
  case "$p" in
    *'$'*|*'`'*) return 0 ;;
    "~"|"~/"*) [ "$CUR_REMOTE" = 0 ] || return 0; p="$HOME${p#\~}" ;;
    "~"*) return 0 ;;
    /*) ;;
    *) [ -n "$dir" ] || return 0; p="$dir/$p" ;;
  esac
  normalize_path "$p"
}

# 本番の学習出力 / データセットか (glob を含むときは、 本番のパスに当たりうるか)
is_prod() {
  case "$1" in
    /data/piper/output-*|/data/piper/dataset-*) return 0 ;;
  esac
  case "$1" in
    *[\*\?\[]*)
      local sample
      for sample in /data/piper/output-zz /data/piper/dataset-zz /data/piper/output-zz/f; do
        # shellcheck disable=SC2254  # $1 を glob の pattern として使う
        case "$sample" in $1) return 0 ;; esac
      done ;;
  esac
  return 1
}

# 本番の学習出力を中に含むディレクトリか (再帰の削除で丸ごと消える)
is_prod_ancestor() {
  case "$1" in /|/data|/data/piper) return 0 ;; esac
  return 1
}

is_protected() {
  case "$1" in main|master|dev) return 0 ;; esac
  return 1
}

# is_abbrev <word> <long-option> <min-length>: git の parse-options が受け付ける
# 長いオプションの省略形 (例: --no-veri) か
is_abbrev() {
  [ "${#1}" -ge "$3" ] || return 1
  case "$2" in "$1"*) return 0 ;; esac
  return 1
}

lc() { printf '%s' "$1" | tr '[:upper:]' '[:lower:]'; }

# --- コマンドごとの検査 -------------------------------------------------------
check_rm() {
  local dir=$1; shift
  local a p recursive=0 endopt=0
  for a in "$@"; do
    [ "$a" = "--" ] && break
    case "$a" in
      --r*) recursive=1 ;;
      --*) ;;
      -?*) case "$a" in *[rR]*) recursive=1 ;; esac ;;
    esac
  done
  for a in "$@"; do
    if [ $endopt = 0 ]; then
      case "$a" in
        --) endopt=1; continue ;;
        -?*) continue ;;
      esac
    fi
    p=$(resolve_path "$dir" "$a")
    [ -n "$p" ] || p=$a
    if is_prod "$p" || { [ $recursive = 1 ] && is_prod_ancestor "$p"; }; then
      deny "$MSG_PROD"
    fi
    case "$a" in *epoch=*.ckpt*) deny "$MSG_CKPT" ;; esac
    if [ $recursive = 1 ]; then
      case "$a" in *checkpoints/*|*checkpoints) deny "$MSG_CKPT" ;; esac
    fi
  done
}

check_find() {
  local dir=$1; shift
  local a p prod=0 del=0 inpaths=1 prev=""
  for a in "$@"; do
    if [ $inpaths = 1 ]; then
      case "$a" in
        -H|-L|-P|-E|-X|-d|-s|-x) continue ;;
        -*|'('|'!') inpaths=0 ;;
        *)
          p=$(resolve_path "$dir" "$a")
          [ -n "$p" ] || p=$a
          if is_prod "$p" || is_prod_ancestor "$p"; then prod=1; fi
          continue ;;
      esac
    fi
    [ "$a" = "-delete" ] && del=1
    case "$prev" in
      -exec|-execdir|-ok|-okdir) case "${a##*/}" in rm|unlink|shred) del=1 ;; esac ;;
    esac
    prev=$a
  done
  if [ $prod = 1 ] && [ $del = 1 ]; then deny "$MSG_PROD"; fi
}

check_hookspath_kv() {
  case "$(lc "$1")" in core.hookspath|core.hookspath=*) deny "$MSG_HOOKSPATH" ;; esac
}

check_git_commit() {
  local a rest ch skip=0
  for a in "$@"; do
    if [ $skip = 1 ]; then skip=0; continue; fi
    case "$a" in
      --) return 0 ;;
      --*=*) ;;
      --*)
        if is_abbrev "$a" --no-verify 9; then deny "$MSG_NOVERIFY"; fi
        if is_abbrev "$a" --no-gpg-sign 6; then deny "$MSG_NOGPG"; fi
        case "$a" in
          --message|--file|--author|--date|--reuse-message|--reedit-message|--fixup|--squash|--template|--cleanup|--trailer|--pathspec-from-file) skip=1 ;;
        esac ;;
      -?*)
        # 短いオプションのまとまり (-anm)。 引数を取る文字のあとは引数。
        rest=${a#-}
        while [ -n "$rest" ]; do
          ch=${rest:0:1}
          rest=${rest:1}
          case "$ch" in
            n) deny "$MSG_NOVERIFY" ;;
            m|F|C|c|t) [ -z "$rest" ] && skip=1; break ;;
            S|u) break ;;
          esac
        done ;;
    esac
  done
}

check_git_push() {
  local dir=$1 remote=$2; shift 2
  local a rest ch skip=0 endopt=0 npos=0 refspecs=""
  local force=0 del=0 mirror=0 all=0 tags=0
  for a in "$@"; do
    if [ $skip = 1 ]; then skip=0; continue; fi
    if [ $endopt = 0 ]; then
      case "$a" in
        --) endopt=1; continue ;;
        --forc*) force=1; continue ;;
        --all|--branches) all=1; continue ;;
        --tags) tags=1; continue ;;
        --push-option|--repo|--receive-pack|--exec) skip=1; continue ;;
        --*)
          if is_abbrev "$a" --no-verify 9; then deny "$MSG_PUSH_NOVERIFY"; fi
          if is_abbrev "$a" --delete 5; then del=1; fi
          if is_abbrev "$a" --mirror 4; then mirror=1; fi
          continue ;;
        -?*)
          rest=${a#-}
          while [ -n "$rest" ]; do
            ch=${rest:0:1}
            rest=${rest:1}
            case "$ch" in
              f) force=1 ;;
              d) del=1 ;;
              o) [ -z "$rest" ] && skip=1; break ;;
            esac
          done
          continue ;;
      esac
    fi
    npos=$((npos + 1))
    # 最初の位置引数は remote、 2 つ目からが refspec
    [ $npos = 1 ] && continue
    refspecs="$refspecs$a"$'\n'
  done

  if [ $mirror = 1 ]; then deny "$MSG_MIRROR"; fi

  local cur=""
  if [ -n "$dir" ] && [ "$remote" = 0 ]; then
    cur=$(git -C "$dir" symbolic-ref --short -q HEAD 2>/dev/null)
  fi

  if [ -z "$refspecs" ]; then
    if [ $all = 1 ]; then
      if [ $force = 1 ] || [ $del = 1 ]; then deny "$MSG_FORCE"; fi
      return 0
    fi
    [ $tags = 1 ] && return 0
    if [ -z "$cur" ]; then
      # ssh の先・展開が要る cd の先・detached HEAD など、 ブランチが分からない
      if [ $force = 1 ]; then deny "$MSG_FORCE_UNKNOWN"; fi
      return 0
    fi
    local up_remote up_merge
    up_remote=$(git -C "$dir" config --get "branch.$cur.remote" 2>/dev/null)
    up_merge=$(git -C "$dir" config --get "branch.$cur.merge" 2>/dev/null)
    if [ $force = 1 ] && { is_protected "$cur" || is_protected "${up_merge#refs/heads/}"; }; then
      deny "$MSG_FORCE"
    fi
    if [ "$up_remote" != "origin" ] || [ "$up_merge" != "refs/heads/$cur" ]; then
      deny "$(msg_upstream "$cur" "$up_remote" "$up_merge")"
    fi
    return 0
  fi

  local r src dst plus
  while IFS= read -r r; do
    [ -n "$r" ] || continue
    plus=0
    case "$r" in +*) plus=1; r=${r#+} ;; esac
    case "$r" in
      *:*) src=${r%%:*}; dst=${r#*:} ;;
      *) src=$r; dst=$r ;;
    esac
    case "$dst" in HEAD|@) dst=$cur ;; esac
    dst=${dst#refs/heads/}
    if [ -z "$dst" ]; then
      if [ $force = 1 ] || [ $plus = 1 ]; then deny "$MSG_FORCE_UNKNOWN"; fi
      continue
    fi
    if is_protected "$dst"; then
      if [ -z "$src" ] || [ $del = 1 ]; then deny "$MSG_DELETE"; fi
      if [ $force = 1 ] || [ $plus = 1 ]; then deny "$MSG_FORCE"; fi
    fi
  done <<EOF
$refspecs
EOF
}

check_git_reset() {
  local a t hard=0
  for a in "$@"; do [ "$a" = "--hard" ] && hard=1; done
  [ $hard = 1 ] || return 0
  for a in "$@"; do
    case "$a" in -*) continue ;; esac
    t=${a%%[~^@]*}
    t=${t#refs/remotes/}
    case "$t" in origin/main|origin/master) deny "$MSG_RESET" ;; esac
  done
}

check_git_config() {
  local a skip=0 get=0 npos=0 first="" second="" key
  for a in "$@"; do
    if [ $skip = 1 ]; then skip=0; continue; fi
    case "$a" in
      --get|--get-all|--get-regexp|--get-urlmatch|--list|-l|--unset|--unset-all|--remove-section|--rename-section|-e|--edit|--get-color|--get-colorbool) get=1 ;;
      -f|--file|--blob|--type|--default|--comment|--value) skip=1 ;;
      -*) ;;
      *)
        npos=$((npos + 1))
        [ $npos = 1 ] && first=$a
        [ $npos = 2 ] && second=$a ;;
    esac
  done
  [ $get = 1 ] && return 0
  case "$first" in
    set) key=$second; [ $npos -ge 3 ] || return 0 ;;
    get|list|unset|rename-section|remove-section|edit|get-color|get-colorbool) return 0 ;;
    *) key=$first; [ $npos -ge 2 ] || return 0 ;;
  esac
  check_hookspath_kv "$key"
}

check_git() {
  local dir=$1 remote=$2 assigns=$3; shift 3
  case "$(lc "$assigns")" in *core.hookspath*) deny "$MSG_HOOKSPATH" ;; esac
  # git の前置きオプション (-C / -c / --git-dir など) を外して subcommand を探す
  while [ $# -gt 0 ]; do
    case "$1" in
      -C) shift; dir=$(resolve_path "$dir" "${1:-}") ;;
      -c) shift; check_hookspath_kv "${1:-}" ;;
      -c?*) check_hookspath_kv "${1#-c}" ;;
      --config-env) shift; check_hookspath_kv "${1:-}" ;;
      --config-env=*) check_hookspath_kv "${1#--config-env=}" ;;
      --git-dir|--work-tree|--namespace|--super-prefix) shift; dir="" ;;
      --git-dir=*|--work-tree=*) dir="" ;;
      -*) ;;
      *) break ;;
    esac
    [ $# -gt 0 ] && shift
  done
  [ $# -gt 0 ] || return 0
  local sub=$1; shift
  case "$sub" in
    commit) check_git_commit "$@" ;;
    push) check_git_push "$dir" "$remote" "$@" ;;
    reset) check_git_reset "$@" ;;
    config) check_git_config "$@" ;;
  esac
}

check_gh_api() {
  local a skip="" method="" field=0 endpoint="" gql=0
  local re='^repos/[^/]+/[^/]+/pulls$'
  for a in "$@"; do
    case "$a" in *createPullRequest*) gql=1 ;; esac
    if [ -n "$skip" ]; then
      [ "$skip" = "method" ] && method=$a
      skip=""
      continue
    fi
    case "$a" in
      -X|--method) skip=method ;;
      -X?*) method=${a#-X} ;;
      --method=*) method=${a#--method=} ;;
      -f|-F|--field|--raw-field|--input) field=1; skip=value ;;
      -f?*|-F?*|--field=*|--raw-field=*|--input=*) field=1 ;;
      -H|--header|-q|--jq|-t|--template|--hostname|--cache|-p|--preview) skip=value ;;
      -*) ;;
      *) [ -z "$endpoint" ] && endpoint=$a ;;
    esac
  done
  method=$(lc "$method")
  if [ -z "$method" ]; then
    if [ $field = 1 ]; then method=post; else method=get; fi
  fi
  endpoint=${endpoint#/}
  endpoint=${endpoint%%\?*}
  endpoint=${endpoint%/}
  if [ "$method" = "post" ] && [[ $endpoint =~ $re ]]; then PR_CREATE=1; fi
  if [ "$endpoint" = "graphql" ] && [ $gql = 1 ]; then PR_CREATE=1; fi
}

check_gh() {
  while [ $# -gt 0 ]; do
    case "$1" in
      -R|--repo|--hostname) shift ;;
      -*) ;;
      *) break ;;
    esac
    [ $# -gt 0 ] && shift
  done
  [ $# -gt 0 ] || return 0
  local sub=$1; shift
  case "$sub" in
    pr)
      while [ $# -gt 0 ]; do
        case "$1" in
          -R|--repo) shift ;;
          -*) ;;
          *) break ;;
        esac
        [ $# -gt 0 ] && shift
      done
      case "${1:-}" in create|new) PR_CREATE=1 ;; esac ;;
    api) check_gh_api "$@" ;;
  esac
}

check_npm() {
  local a
  for a in "$@"; do
    case "$a" in
      -*) continue ;;
      publish) deny "$MSG_NPM" ;;
      *) return 0 ;;
    esac
  done
}

# check_simple <depth> <remote> <piped> <assigns> <cmd> <arg>...
check_simple() {
  local depth=$1 remote=$2 assigns=${4:-} cmd=${5:-}
  [ $# -ge 5 ] && shift 5 || set --
  CUR_REMOTE=$remote
  local dir=${DIRS[depth]:-} a t=""
  case "$cmd" in
    cd|pushd)
      for a in "$@"; do
        case "$a" in
          -) t="-"; break ;;
          -*) ;;
          *) t=$a; break ;;
        esac
      done
      if [ "$t" = "-" ]; then
        DIRS[depth]=""
      elif [ -z "$t" ]; then
        if [ "$remote" = 0 ]; then DIRS[depth]=$HOME; else DIRS[depth]=""; fi
      else
        DIRS[depth]=$(resolve_path "$dir" "$t")
      fi ;;
    popd) DIRS[depth]="" ;;
    rm|unlink) check_rm "$dir" "$@" ;;
    find) check_find "$dir" "$@" ;;
    git) check_git "$dir" "$remote" "$assigns" "$@" ;;
    gh) check_gh "$@" ;;
    npm) check_npm "$@" ;;
  esac
}

# --- PR 作成は /create-pr skill 経由を強制 -------------------------------
# `gh pr create` を直接実行すると /create-pr skill の構造化 PR 本文と、 同 skill
# 内で続けて行う CI 監視 (フェーズ 5) / review thread 返信 + resolve (フェーズ 6)
# が行われない (PR #498 で発覚)。
# PR は /create-pr skill の中でだけ作る (.claude/README.md と CLAUDE.md の Automation 節)。
# `gh pr new` (create の別名) と、 `gh api repos/{o}/{r}/pulls` への POST /
# GraphQL の createPullRequest も同じ扱い (#1026)。
#
# Skill 経由の判定: transcript_path から「最新の skill activation marker」を取得し、
# **その marker 以降に user の new prompt がなく**、 marker が指定 skill 名と
# 一致すれば許可。 marker 後に新 prompt があれば skill flow を抜けたとみなし deny。
#
# 検出する 2 種類のマーカー:
#   1. <command-name>/<name></command-name> — ユーザーが slash command を入力
#   2. "name":"Skill","input":{"skill":"<name>" — Claude が Skill tool を呼び出し
# close tag を含めて bash コマンド内の `<command-name>` リテラル文字列を排除する。
#
# User new prompt の検出: transcript の `"type":"user"` line から、 tool_result
# (= `"tool_use_id"` field を持つ) を除外したもの。 marker line 以降にこの種類の
# line があれば「skill flow から抜けた」と判定して deny。
#
# これにより historical match (過去の /create-pr 起動から user が新 prompt を
# 入れて遷移したケース) を弾けるため、 Copilot review (#502) の「reliable
# active-skill/recency signal」 要求を満たす。
#
# subagent からの呼び出し (#1227): Claude Code の hooks の仕様では、 subagent が
# tool を呼ぶと PreToolUse の入力に `agent_id` / `agent_type` が入る
# (https://code.claude.com/docs/en/hooks の Configuration 節と Common input
# fields)。 transcript_path は main session の transcript のままで、 subagent の
# Skill 呼び出しは `<session>/subagents/agent-<agentId>.jsonl` に書かれる
# (https://code.claude.com/docs/en/sub-agents)。 PreToolUse の入力には
# agent_transcript_path が無い (SubagentStop だけ) ので、 transcript_path から
# このパスを導いて判定に使う。 main session の transcript の印では許可しない
# (lead の /create-pr の途中に、 skill を呼んでいない subagent が PR を作れて
# しまうため)。 導いたファイルが無い・読めなければ拒否する。
# subagent の transcript では全行が isSidechain=true + agentId を持つので、
# teammate のメッセージの除外は使わない。 marker の後に lead からの新しい指示
# (teammate のメッセージ) があれば skill の流れから抜けたとみなして拒否する。
SUBAGENT_ID=$(extract_field "agent_id")

# subagent の transcript のパスを出力する。 導けなければ何も出さない。
subagent_transcript() {
  local tpath="$1" id="$SUBAGENT_ID" bare
  # パスの区切りや先頭の `.` を含む値は使わない。
  case "$id" in
    ""|.*|*[!A-Za-z0-9._-]*) return 0 ;;
  esac
  [ -n "$tpath" ] || return 0
  # 文書の例 (`agent-abc123`) と transcript の agentId (接頭辞なし) の両方を受ける。
  bare=${id#agent-}
  case "$tpath" in
    */subagents/agent-"$bare".jsonl) printf '%s' "$tpath"; return 0 ;;
  esac
  printf '%s' "${tpath%.jsonl}/subagents/agent-$bare.jsonl"
}

is_in_skill() {
  local skill_name="$1"
  local tpath
  tpath=$(extract_field "transcript_path")
  if [ -n "$SUBAGENT_ID" ]; then
    tpath=$(subagent_transcript "$tpath")
  fi
  [ -n "$tpath" ] && [ -r "$tpath" ] || return 1
  # 最後の skill activation marker の line 番号
  local marker_re='<command-name>/[A-Za-z0-9._/:-]+</command-name>|"name":"Skill","input":\{"skill":"[^"]+"'
  local marker_line
  marker_line=$(grep -nE "$marker_re" "$tpath" 2>/dev/null \
    | tail -n 1 \
    | cut -d: -f1)
  [ -n "$marker_line" ] || return 1
  # marker line の中身から skill 名を抽出
  local marker_skill
  marker_skill=$(awk -v ln="$marker_line" 'NR == ln' "$tpath" \
    | grep -oE "$marker_re" \
    | tail -n 1 \
    | sed -nE 's|.*<command-name>/([^<]+)</command-name>.*|\1|p; s|.*"skill":"([^"]+)".*|\1|p')
  # git worktree 内では project skill が directory-scoped 名
  # (`.worktrees/feat-x:create-pr`) で呼ばれるため path 接頭辞を外して比較する。
  # `/` を含まない接頭辞 (`some-plugin:create-pr`) は plugin の同名 skill なので
  # 外さない (= 不一致で deny)。
  case "$marker_skill" in
    */*:*) marker_skill="${marker_skill##*:}" ;;
  esac
  [ "$marker_skill" = "$skill_name" ] || return 1
  # marker 以降に user の new prompt があれば skill flow から抜けた → deny。
  # ただし harness が生成する user-type メッセージは user 入力ではないので除外する:
  #   - skill body 本文 (`Base directory for this skill` を含む)
  #   - `"isMeta":true` が付く合成メッセージ。 同一セッションで skill を
  #     再呼び出しすると `(Re-invocation of /<name> — ...)` という meta 行が
  #     挿入され、 これを user prompt と誤判定すると 2 回目以降の
  #     `/create-pr` が常に deny される
  #   - teammate のメッセージは JSON transcript の isSidechain=true + agentId、
  #     バックグラウンドの完了通知は top-level origin.kind=task-notification
  #     という構造化 metadata がある場合だけ除外する。本文の
  #     `<teammate-message` / `<task-notification>` だけでは除外しないので、
  #     利用者がタグ風の文を入力した場合は安全側に user prompt として扱う。
  local new_prompt_after sub=0
  [ -n "$SUBAGENT_ID" ] && sub=1
  new_prompt_after=$(awk -v start="$marker_line" -v insub="$sub" '
    NR > start && /"type":"user"/ && !/"tool_use_id"/ && !/"isMeta":true/ \
      && !/Base directory for this skill/ \
      && !( insub == 0 && /"isSidechain":true/ && /"agentId":"[^"]+"/ ) \
      && !/"origin":[{]"kind":"task-notification"/' "$tpath" \
    | wc -l)
  [ "$new_prompt_after" -eq 0 ]
}

# --- 本体 -------------------------------------------------------------------
CWD=$(extract_field "cwd")
[ -n "$CWD" ] || CWD=$PWD
DIRS=("$CWD")
REMS=(0)
PR_CREATE=0
PARSED=0

while IFS= read -r line; do
  IFS=$'\037' read -r -a F <<< "$line"
  case "${F[0]:-}" in
    C)
      d=${F[1]}
      if [ "$d" -gt 0 ]; then
        # ssh の先に入ったら、 手元の cd は引き継がない
        if [ "${F[2]}" = 1 ] && [ "${REMS[d-1]:-0}" = 0 ]; then
          DIRS[d]=""
        else
          DIRS[d]=${DIRS[d-1]:-}
        fi
        REMS[d]=${F[2]}
      fi ;;
    S) check_simple "${F[@]:1}" ;;
    T)
      if [ "${F[1]:-}" = "ckpt" ]; then deny "$MSG_CKPT"; fi
      deny "$MSG_PROD" ;;
    X) deny "$MSG_DEEP" ;;
    E) PARSED=1 ;;
  esac
done < <(split_commands "$CMD")

if [ "$PARSED" != 1 ]; then
  deny "$MSG_PARSE"
fi

if [ "$PR_CREATE" = 1 ] && ! is_in_skill create-pr; then
  if [ -n "$SUBAGENT_ID" ]; then
    deny "$MSG_PR_SUBAGENT"
  fi
  deny "$MSG_PR"
fi

exit 0
