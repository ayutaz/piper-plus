#!/usr/bin/env bash
# guard-bash.sh の動作テスト。 hook を変更したらこの script を走らせる:
#   bash .claude/hooks/test-guard-bash.sh
# pre-commit の `guard-bash-behaviour` hook (CI では pre-commit.yml) からも走る。
#
# Skill 内 / Skill 外で gh pr create の挙動が変わるため、 transcript_path に
# attributionSkill / Skill tool record を含む mock JSONL を作って入力する。
# 素の `git push` の検査は upstream を見るため、 一時ディレクトリに git repo を
# 作って cwd として渡す。
#
# macOS の /bin/bash 3.2 でも動くこと (連想配列などの bash 4 の機能を使わない)。

set -u

HOOK="${GUARD_BASH_HOOK:-.claude/hooks/guard-bash.sh}"
MOCK_TX=$(mktemp -t guard-bash-test-XXXXXX)
REPOS=$(mktemp -d -t guard-bash-repos-XXXXXX)
FAIL=0

cleanup() { rm -rf "$MOCK_TX" "$REPOS"; }
trap cleanup EXIT

# JSON の文字列リテラルとして埋め込めるようにエスケープする。
json_str() {
  local s="$1"
  s=${s//\\/\\\\}
  s=${s//\"/\\\"}
  s=${s//$'\n'/\\n}
  s=${s//$'\t'/\\t}
  printf '%s' "$s"
}

run() {
  local label="$1" tx_content="$2" hook_input="$3" want_exit="$4" want_output_grep="$5"
  printf '%s\n' "$tx_content" > "$MOCK_TX"
  local out
  out=$(printf '%s' "$hook_input" | bash "$HOOK")
  local got=$?
  local ok=1
  if [ "$got" != "$want_exit" ]; then
    ok=0
  fi
  if [ -n "$want_output_grep" ]; then
    if ! printf '%s' "$out" | grep -q "permissionDecision.*deny" \
      || ! printf '%s' "$out" | grep -q -e "$want_output_grep"; then
      ok=0
    fi
  # want_output_grep が空 = 「許可」 を期待するケース。 hook は deny する時だけ
  # JSON を stdout に書き、 許可時は何も出力せずに exit 0 する。 exit code は
  # deny でも 0 なので、 出力が空であることまで検査しないと許可ケースの
  # assertion が全て空振りする (実際そうなっており、 /create-pr 再呼び出しの
  # deny バグをこのハーネスが検出できなかった)。
  elif [ -n "$out" ]; then
    ok=0
  fi
  if [ "$ok" = 1 ]; then
    printf '  PASS  %s\n' "$label"
  else
    printf '  FAIL  %s (exit=%s want=%s out=%s)\n' "$label" "$got" "$want_exit" "$out"
    FAIL=$((FAIL+1))
  fi
}

# input_for <command> [cwd]
input_for() {
  local cwd_field=""
  if [ $# -ge 2 ]; then
    cwd_field=",\"cwd\":\"$(json_str "$2")\""
  fi
  printf '{"transcript_path":"%s"%s,"tool_input":{"command":"%s"}}' \
    "$MOCK_TX" "$cwd_field" "$(json_str "$1")"
}

input_no_tx() {
  printf '{"tool_input":{"command":"%s"}}' "$(json_str "$1")"
}

# 許可 / 拒否を transcript なしで確かめる短縮形。
allow() { run "$1" '' "$(input_no_tx "$2")" 0 ""; }
deny_with() { run "$1" '' "$(input_no_tx "$2")" 0 "$3"; }

# make_repo <dir> <branch> [upstream-remote upstream-branch]
make_repo() {
  local dir="$REPOS/$1" br="$2"
  git init -q "$dir" 2>/dev/null
  git -C "$dir" symbolic-ref HEAD "refs/heads/$br"
  if [ $# -ge 4 ]; then
    git -C "$dir" config "branch.$br.remote" "$3"
    git -C "$dir" config "branch.$br.merge" "refs/heads/$4"
  fi
}

SKILL_TX='{"name":"Skill","input":{"skill":"create-pr","args":""}}'
# 実際の transcript での teammate のメッセージと task-notification の形
# (2026-12 時点の Claude Code の JSONL から、 判定に関わるキーだけ残した)。
TEAMMATE_TX='{"parentUuid":"p1","isSidechain":true,"agentId":"a1","type":"user","message":{"role":"user","content":"<teammate-message teammate_id=\"team-lead\" summary=\"s\">\n追加の指示\n</teammate-message>"},"uuid":"u1","userType":"external","entrypoint":"cli","promptId":"x"}'
NOTIFY_TX='{"parentUuid":"p2","isSidechain":false,"promptSource":"queued","origin":{"kind":"task-notification","producer":"session-task","runId":"r1"},"type":"user","message":{"role":"user","content":"<task-notification>\n<task-id>a1</task-id>\n<status>completed</status>\n</task-notification>"},"uuid":"u2","userType":"external"}'
HUMAN_TX='{"parentUuid":"p3","origin":{"kind":"human"},"type":"user","message":{"role":"user","content":"別の作業をして"},"uuid":"u3","userType":"external"}'
TAGGED_HUMAN_TX='{"parentUuid":"p4","type":"user","message":{"role":"user","content":"<teammate-message>これは利用者の入力"},"uuid":"u4","userType":"external"}'
TAGGED_NOTIFY_HUMAN_TX='{"parentUuid":"p5","type":"user","message":{"role":"user","content":"<task-notification>これは利用者の入力"},"uuid":"u5","userType":"external"}'

echo "== gh pr create skill-aware guard =="
run "skill 内 (slash command marker)" \
  'random<command-name>/create-pr</command-name>more' \
  "$(input_for 'gh pr create --base dev')" \
  0 ""

run "skill 内 (Skill tool record)" \
  "$SKILL_TX" \
  "$(input_for 'gh pr create --base dev')" \
  0 ""

# git worktree 内では project skill が `<worktree path>:<name>` という
# directory-scoped 名で呼ばれる (例: `.worktrees/feat-x:create-pr`)。
run "skill 内 (worktree の directory-scoped 名、 許可)" \
  '{"name":"Skill","input":{"skill":".worktrees/feat-790-zero-shot-demo:create-pr","args":""}}' \
  "$(input_for 'gh pr create --base dev')" \
  0 ""

run "skill 内 (directory-scoped な slash command marker、 許可)" \
  '<command-name>/.worktrees/feat-x:create-pr</command-name>' \
  "$(input_for 'gh pr create --base dev')" \
  0 ""

run "plugin の同名 skill (拒否)" \
  '{"name":"Skill","input":{"skill":"some-plugin:create-pr","args":""}}' \
  "$(input_for 'gh pr create --base dev')" \
  0 "create-pr"

run "directory-scoped 名でも別 skill (拒否)" \
  '{"name":"Skill","input":{"skill":".worktrees/feat-x:watch-pr","args":""}}' \
  "$(input_for 'gh pr create --base dev')" \
  0 "create-pr"

run "別 skill が最新 (拒否)" \
  '<command-name>/create-pr</command-name>{"name":"Skill","input":{"skill":"watch-pr"}}' \
  "$(input_for 'gh pr create --base dev')" \
  0 "create-pr"

run "bash command 内の <command-name> リテラルは無視 (拒否)" \
  'echo "<command-name>/create-pr"' \
  "$(input_for 'gh pr create --base dev')" \
  0 "create-pr"

run "transcript なし (拒否)" \
  '' \
  "$(input_no_tx 'gh pr create --base dev')" \
  0 "create-pr"

run "marker 後に tool_result のみ (許可)" \
  $'<command-name>/create-pr</command-name>\n{"type":"user","content":[{"tool_use_id":"toolu_01","type":"tool_result"}]}' \
  "$(input_for 'gh pr create --base dev')" \
  0 ""

run "marker 後に user new prompt (拒否、 historical match 防止)" \
  $'<command-name>/create-pr</command-name>\n{"type":"user","content":"new question after skill done"}' \
  "$(input_for 'gh pr create --base dev')" \
  0 "create-pr"

run "marker 後に tool_result + user prompt 両方 (拒否)" \
  $'<command-name>/create-pr</command-name>\n{"type":"user","content":[{"tool_use_id":"toolu_01","type":"tool_result"}]}\n{"type":"user","content":"another task"}' \
  "$(input_for 'gh pr create --base dev')" \
  0 "create-pr"

# 同一セッションで skill を再呼び出しすると harness が
#   {"type":"user","message":{...},"isMeta":true}
#   content = "(Re-invocation of /create-pr — ...)"
# という合成行を挿入する。 これを user の new prompt と誤判定すると
# 2 回目以降の /create-pr が常に deny される (セッション内で複数 PR を
# 出すケースを丸ごと塞ぐ)。
run "marker 後に skill 再呼び出しの isMeta 行 (許可)" \
  $'{"name":"Skill","input":{"skill":"create-pr","args":""}}\n{"type":"user","message":{"role":"user","content":"(Re-invocation of /create-pr — the skill instructions were previously loaded; the arguments or dynamic output below are new.)"},"isMeta":true,"turnCompanion":true}' \
  "$(input_for 'gh pr create --base dev')" \
  0 ""

run "marker 後に isMeta 行 + 実 user prompt (拒否は維持)" \
  $'{"name":"Skill","input":{"skill":"create-pr","args":""}}\n{"type":"user","message":{"role":"user","content":"(Re-invocation of /create-pr — ...)"},"isMeta":true}\n{"type":"user","content":"another task"}' \
  "$(input_for 'gh pr create --base dev')" \
  0 "create-pr"

echo ""
echo "== #1026 誤検知: skill 判定で teammate / task-notification を数えない =="
run "marker 後に teammate のメッセージ (許可)" \
  "$SKILL_TX"$'\n'"$TEAMMATE_TX" \
  "$(input_for 'gh pr create --base dev')" \
  0 ""

run "marker 後に task-notification (許可)" \
  "$SKILL_TX"$'\n'"$NOTIFY_TX" \
  "$(input_for 'gh pr create --base dev')" \
  0 ""

run "marker 後に通知 + 利用者の新しい入力 (拒否は維持)" \
  "$SKILL_TX"$'\n'"$NOTIFY_TX"$'\n'"$HUMAN_TX" \
  "$(input_for 'gh pr create --base dev')" \
  0 "create-pr"

run "本文だけ teammate-message の利用者入力 (拒否)" \
  "$SKILL_TX"$'\n'"$TAGGED_HUMAN_TX" \
  "$(input_for 'gh pr create --base dev')" \
  0 "create-pr"

run "本文だけ task-notification の利用者入力 (拒否)" \
  "$SKILL_TX"$'\n'"$TAGGED_NOTIFY_HUMAN_TX" \
  "$(input_for 'gh pr create --base dev')" \
  0 "create-pr"

echo ""
echo "== #1227 subagent の /create-pr は subagent 自身の transcript で判定する =="
# Claude Code の hooks の仕様 (https://code.claude.com/docs/en/hooks):
#   "When a subagent calls a tool, tool events such as `PreToolUse` and
#   `PostToolUse` fire the same configured hooks as in the main conversation,
#   and the input carries the `agent_id` and `agent_type` common input fields
#   that identify the subagent."
# subagent の transcript は `<session>/subagents/agent-<agentId>.jsonl`
# (https://code.claude.com/docs/en/sub-agents)。 PreToolUse の入力には
# agent_transcript_path が無い (SubagentStop だけ) ので、 transcript_path から導く。
SUB_ID="aissue1227-0123456789abcdef"
SUB_SESSION="$REPOS/sess-1227"
SUB_MAIN="$SUB_SESSION.jsonl"
SUB_TX="$SUB_SESSION/subagents/agent-$SUB_ID.jsonl"
mkdir -p "$SUB_SESSION/subagents"
# 実際の subagent の transcript の形 (2026-12 時点の JSONL から、 判定に関わる
# キーだけ残した)。 subagent の transcript では全行が isSidechain=true + agentId。
SUB_SKILL_TX='{"isSidechain":true,"agentId":"'"$SUB_ID"'","type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"toolu_1","name":"Skill","input":{"skill":"create-pr","args":"dev"}}]}}'
SUB_RESULT_TX='{"isSidechain":true,"agentId":"'"$SUB_ID"'","type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"Launching skill: create-pr"}]}}'
SUB_BODY_TX='{"isSidechain":true,"agentId":"'"$SUB_ID"'","type":"user","message":{"role":"user","content":[{"type":"text","text":"Base directory for this skill: /x/.claude/skills/create-pr"}]}}'
SUB_NOTIFY_TX='{"isSidechain":true,"agentId":"'"$SUB_ID"'","origin":{"kind":"task-notification"},"type":"user","message":{"role":"user","content":"<task-notification>done</task-notification>"}}'
SUB_LEAD_TX='{"isSidechain":true,"agentId":"'"$SUB_ID"'","type":"user","message":{"role":"user","content":"<teammate-message teammate_id=\"team-lead\" summary=\"s\">\n別の作業をして\n</teammate-message>"}}'

# sub_input <command> [agent_id]
sub_input() {
  printf '{"transcript_path":"%s","agent_id":"%s","agent_type":"general-purpose","tool_input":{"command":"%s"}}' \
    "$SUB_MAIN" "${2:-$SUB_ID}" "$(json_str "$1")"
}

# sub_run <label> <main transcript> <subagent transcript | __none__> <want_grep> [agent_id]
sub_run() {
  printf '%s\n' "$2" > "$SUB_MAIN"
  rm -f "$SUB_TX"
  if [ "$3" != "__none__" ]; then printf '%s\n' "$3" > "$SUB_TX"; fi
  run "$1" '' "$(sub_input 'gh pr create --base dev' "${5:-$SUB_ID}")" 0 "$4"
}

sub_run "subagent が Skill tool で create-pr (許可)" \
  '' "$SUB_SKILL_TX"$'\n'"$SUB_RESULT_TX"$'\n'"$SUB_BODY_TX" ""

sub_run "subagent: marker 後に task-notification (許可)" \
  '' "$SUB_SKILL_TX"$'\n'"$SUB_RESULT_TX"$'\n'"$SUB_BODY_TX"$'\n'"$SUB_NOTIFY_TX" ""

sub_run "subagent: agent_id が agent- 接頭辞つき (許可)" \
  '' "$SUB_SKILL_TX" "" "agent-$SUB_ID"

sub_run "subagent に印なし・main に create-pr (拒否)" \
  "$SKILL_TX" '{"isSidechain":true,"agentId":"'"$SUB_ID"'","type":"assistant"}' "subagent"

sub_run "subagent の transcript が無い (拒否)" \
  "$SKILL_TX" "__none__" "subagent"

sub_run "subagent: marker 後に lead の新しい指示 (拒否)" \
  '' "$SUB_SKILL_TX"$'\n'"$SUB_RESULT_TX"$'\n'"$SUB_LEAD_TX" "subagent"

sub_run "subagent: 別 skill が最新 (拒否)" \
  '' "$SUB_SKILL_TX"$'\n''{"isSidechain":true,"type":"assistant","message":{"content":[{"name":"Skill","input":{"skill":"watch-pr"}}]}}' "subagent"

sub_run "subagent: agent_id にパスの区切り (拒否)" \
  '' "$SUB_SKILL_TX" "subagent" "../$SUB_ID"

echo ""
echo "== #1026 誤検知: push と PR 作成をつないだコマンド =="
run "skill 内で git push -u origin HEAD:refs/heads/x && gh pr create (許可)" \
  "$SKILL_TX" \
  "$(input_for 'git push -u origin HEAD:refs/heads/feat-x && gh pr create --base dev')" \
  0 ""

run "skill 外で git push && gh pr create (拒否、 push を分けるよう案内)" \
  '' \
  "$(input_no_tx 'git push -u origin HEAD:refs/heads/feat-x && gh pr create --base dev')" \
  0 "分けて"

echo ""
echo "== #1026 誤検知: 単語の境界を見る =="
allow "名前に main を含むブランチへの force push" 'git push --force origin feat/maintenance-fix'
allow "名前に main を含むブランチへの force-with-lease" 'git push --force-with-lease origin feat/domain-x'
allow "-f で名前に main を含むブランチ" 'git push -f origin HEAD:refs/heads/feat/maintenance-fix'
allow "-m の中の --no-verify" 'git commit -m "docs: explain why --no-verify is banned"'
allow "-m の中の -n" 'git commit -m "-n is the short form"'
allow "-m の中の本番パスの削除の例" 'git commit -m "block rm -rf /data/piper/dataset-x"'
allow "grep のパターンの本番パス" 'grep -n "rm -rf /data/piper/output-" .claude/hooks/guard-bash.sh'
allow "heredoc の本文の本番パス (cat)" $'cat > /tmp/issue.md <<\'EOF\'\n例: rm -rf /data/piper/output-foo を実行すると消える\nEOF'
allow "heredoc の本文の本番パス (gh issue create)" $'gh issue create --title t --body-file - <<\'EOF\'\nrm -rf /data/piper/dataset-multilingual を止める\nEOF'
allow "commit の \$(cat <<EOF) の本文の --no-verify" $'git commit -m "$(cat <<\'EOF\'\nfix(claude): stop --no-verify (#1)\n\n1) foo\nEOF\n)"'
allow "名前に main を含むブランチへの hard reset" 'git reset --hard origin/feat/domain-x'
allow "echo の引数の危険な文字列" "echo 'git push --force origin main'"
allow "echo gh pr create" 'echo gh pr create'
allow "gh api の PR コメントへの返信" 'gh api repos/ayutaz/piper-plus/pulls/12/comments --method POST -f body=x'
allow "gh api の PR 一覧の取得" 'gh api repos/ayutaz/piper-plus/pulls'
allow "core.hooksPath の読み取り" 'git config --get core.hooksPath'
allow "commit の -am" 'git commit -am "msg"'

echo ""
echo "== #1026 抜け道: 区切りと前置きを見る =="
deny_with "echo x && git push --force origin main" 'echo x && git push --force origin main' "force push"
deny_with "改行でつないだ gh pr create" $'git status\ngh pr create --base dev' "create-pr"
deny_with "gh  pr create (空白 2 つ)" 'gh  pr create --base dev' "create-pr"
deny_with "GH_DEBUG=1 gh pr create" 'GH_DEBUG=1 gh pr create --base dev' "create-pr"
deny_with "bash -c \"gh pr create\"" 'bash -c "gh pr create --base dev"' "create-pr"
deny_with "gh api …/pulls -X POST" 'gh api repos/ayutaz/piper-plus/pulls -X POST -f title=t -f head=x -f base=dev' "create-pr"
deny_with "gh api …/pulls に -f (暗黙の POST)" 'gh api repos/{owner}/{repo}/pulls -f title=t -f head=x -f base=dev' "create-pr"
deny_with "gh pr new (create の別名)" 'gh pr new --base dev' "create-pr"
deny_with "command gh pr create" 'command gh pr create' "create-pr"
deny_with "eval \"gh pr create\"" 'eval "gh pr create"' "create-pr"
deny_with "echo … | bash" 'echo "gh pr create --base dev" | bash' "create-pr"
deny_with "bash の heredoc" $'bash <<\'EOF\'\ngh pr create --base dev\nEOF' "create-pr"
deny_with "\$( ) の中の gh pr create" 'echo "$(gh pr create --base dev)"' "create-pr"
deny_with "git commit -n" 'git commit -n -m msg' "no-verify"
deny_with "git commit -anm" 'git commit -anm msg' "no-verify"
deny_with "git commit -m msg -n" 'git commit -m "msg" -n' "no-verify"
deny_with "git commit --no-verify" 'git commit --no-verify -m msg' "no-verify"
deny_with "git -c core.hooksPath= commit" 'git -c core.hooksPath=/dev/null commit -m x' "hooksPath"
deny_with "git -c core.hookspath= push (大文字小文字)" 'git -c core.hookspath= push origin HEAD:refs/heads/x' "hooksPath"
deny_with "git config core.hooksPath <値>" 'git config core.hooksPath /dev/null' "hooksPath"
deny_with "main -f の語順" 'git push origin main -f' "force push"
deny_with "main --force の語順" 'git push origin main --force' "force push"
deny_with "dev への force push" 'git push --force origin dev' "force push"
deny_with "HEAD:dev への -f" 'git push -f origin HEAD:dev' "force push"
deny_with "+HEAD:refs/heads/dev" 'git push origin +HEAD:refs/heads/dev' "force push"
deny_with "+feat:dev" 'git push origin +feat:dev' "force push"
deny_with "-C つきの force push" 'git -C /tmp/x push --force origin main' "force push"
deny_with "sh -c の force push" "sh -c 'git push --force origin master'" "force push"
deny_with "dev の削除 (--delete)" 'git push --delete origin dev' "削除"
deny_with "dev の削除 (:dev)" 'git push origin :dev' "削除"
deny_with "--mirror" 'git push --mirror origin' "mirror"
deny_with "git push --no-verify" 'git push --no-verify origin HEAD:refs/heads/x' "no-verify"

echo ""
echo "== #1026 素の git push は upstream が origin/<同じ名前> のときだけ =="
make_repo wt feat-x origin dev
make_repo same feat-y origin feat-y
make_repo none feat-z
make_repo devrepo dev origin dev
run "upstream が origin/dev のブランチで素の git push (拒否、 案内)" \
  '' "$(input_for 'git push' "$REPOS/wt")" 0 "HEAD:refs/heads/feat-x"
run "upstream が origin/dev のブランチで git push origin (拒否)" \
  '' "$(input_for 'git push origin' "$REPOS/wt")" 0 "HEAD:refs/heads/feat-x"
run "cd してから素の git push (拒否)" \
  '' "$(input_for "cd $REPOS/wt && git push" "/")" 0 "HEAD:refs/heads/feat-x"
run "git -C で素の git push (拒否)" \
  '' "$(input_for "git -C $REPOS/wt push" "/")" 0 "HEAD:refs/heads/feat-x"
run "upstream が無いブランチで素の git push (拒否)" \
  '' "$(input_for 'git push' "$REPOS/none")" 0 "HEAD:refs/heads/feat-z"
run "upstream が origin/<同じ名前> なら素の git push (許可)" \
  '' "$(input_for 'git push' "$REPOS/same")" 0 ""
run "refspec を書いた push (許可)" \
  '' "$(input_for 'git push -u origin HEAD:refs/heads/feat-x' "$REPOS/wt")" 0 ""
run "dev ブランチで素の git push -f (拒否)" \
  '' "$(input_for 'git push -f' "$REPOS/devrepo")" 0 "force push"
run "dev ブランチで git push origin HEAD --force (拒否)" \
  '' "$(input_for 'git push origin HEAD --force' "$REPOS/devrepo")" 0 "force push"
run "upstream が origin/dev のブランチで git push --force-with-lease (拒否)" \
  '' "$(input_for 'git push --force-with-lease' "$REPOS/wt")" 0 "force push"

echo ""
echo "== 本番データとチェックポイントの削除 (弱めない) =="
deny_with "rm -rf /data/piper/output-*" 'rm -rf /data/piper/output-tsukuyomi-finetune' "本番"
deny_with "rm -rf /data/piper/dataset-*" 'rm -rf /data/piper/dataset-multilingual-6lang-filtered' "本番"
deny_with "rm -r -f (フラグを分ける)" 'rm -r -f /data/piper/output-x' "本番"
deny_with "rm -fr" 'rm -fr /data/piper/dataset-x' "本番"
deny_with "本番の出力の中のファイル" 'rm /data/piper/output-x/model.onnx' "本番"
deny_with "glob で本番を含む" 'rm -rf /data/piper/*' "本番"
deny_with "cd してから相対パスで削除" 'cd /data/piper && rm -rf output-x' "本番"
deny_with "sudo rm" 'sudo rm -rf /data/piper/output-x' "本番"
deny_with "ssh 先での削除" "ssh gpu 'rm -rf /data/piper/output-x'" "本番"
deny_with "ssh 先で cd してから削除" "ssh gpu 'cd /data/piper && rm -rf dataset-x'" "本番"
deny_with "ssh の heredoc での削除" $'ssh gpu <<\'EOF\'\nrm -rf /data/piper/output-x\nEOF' "本番"
deny_with "echo x && rm -rf (前に echo)" 'echo x && rm -rf /data/piper/output-x' "本番"
deny_with "python -c の文字列の中の削除" "python3 -c \"import os; os.system('rm -rf /data/piper/output-x')\"" "本番"
deny_with "python の heredoc の中の削除" $'python3 - <<\'EOF\'\nimport os\nos.system("rm -rf /data/piper/dataset-x")\nEOF' "本番"
deny_with "find -delete" 'find /data/piper/output-x -name "*.wav" -delete' "本番"
deny_with "epoch=*.ckpt の削除" 'rm lightning_logs/version_0/checkpoints/epoch=10-step=100.ckpt' "チェックポイント"
deny_with "checkpoints/ の再帰削除" 'rm -rf lightning_logs/version_0/checkpoints/' "チェックポイント"
allow "本番以外の削除" 'rm -rf /tmp/piper-test-output'
allow "本番パスの一覧" 'ls /data/piper/output-x'

echo ""
echo "== shell の構文の組み合わせ =="
deny_with "if … then gh pr create" 'if true; then gh pr create --base dev; fi' "create-pr"
deny_with "{ gh pr create; }" '{ gh pr create --base dev; }' "create-pr"
deny_with "time gh pr create" 'time gh pr create --base dev' "create-pr"
deny_with "x=\$(gh pr create)" 'url=$(gh pr create --base dev)' "create-pr"
deny_with "env -S 'gh pr create'" "env -S 'gh pr create --base dev'" "create-pr"
deny_with "gh api graphql の createPullRequest" "gh api graphql -f query='mutation { createPullRequest(input:{}) { pullRequest { url } } }'" "create-pr"
deny_with "ssh 先の dev への force push" 'ssh -i key -p 22 gpu "git push --force origin dev"' "force push"
deny_with "refs/heads/main への force push" 'git push --force origin refs/heads/main' "force push"
deny_with "for … do rm 本番 done" 'for x in a b; do rm -rf /data/piper/output-$x; done' "本番"
deny_with "/data/piper ごとの削除" 'rm -rf /data/piper' "本番"
deny_with "subshell の cd のあとの削除" 'cd /tmp && (cd /data/piper; rm -rf output-x)' "本番"
deny_with "./checkpoints の削除" 'rm -rf ./checkpoints' "チェックポイント"
allow "コメントの中の危険な文字列" $'# git push --force origin main\ngit status'
allow "main から作った別名ブランチへの force push" 'git push --force origin main:feat-x'
allow "--force-with-lease=<ref> つきの feature ブランチ" 'git push --force-with-lease=feat-x:abc123 origin feat-x'
allow "本番でない /data/piper 配下の削除" 'rm -rf /data/piper/.cache/tmp'
allow "閉じていない引用符" 'echo "unterminated'
allow "gh pr edit" 'gh pr edit 12 --body-file /tmp/body.md'
allow "command -v gh" 'command -v gh'
allow "長いオプションつきの gh pr view" 'gh pr view 12 --json state -q .state'

echo ""
echo "== 既存挙動の維持 =="
deny_with "git push --force main (拒否維持)" 'git push --force origin main' "force push"
deny_with "git push -f origin master" 'git push -f origin master' "force push"
deny_with "--force-with-lease main" 'git push --force-with-lease origin main' "force"
deny_with "git reset --hard origin/main" 'git reset --hard origin/main' "hard reset"
deny_with "git commit --no-gpg-sign" 'git commit --no-gpg-sign -m x' "no-gpg-sign"
deny_with "npm publish" 'npm publish' "npm publish"
deny_with "cd x && npm publish" 'cd src/wasm/g2p && npm publish --access public' "npm publish"
allow "通常の git push (refspec つき)" 'git push origin HEAD:refs/heads/feat-x'
allow "通常の commit" 'git commit -m "fix: x"'
allow "dev からの hard reset" 'git reset --hard origin/dev'

echo ""
if [ "$FAIL" -eq 0 ]; then
  echo "all green"
  exit 0
else
  echo "$FAIL test(s) failed"
  exit 1
fi
