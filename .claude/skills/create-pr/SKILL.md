---
name: create-pr
description: 「PR を作って」「pull request を出して」要求で発動。 push → 構造化 PR 本文 (pull_request_template.md 準拠) で PR 作成 → CI 監視ループ → review thread 返信+resolve まで 1 skill で完結。 skill 間 handoff を排除し工程の取りこぼしを防ぐ。 マイルストーン非付与、 auto-merge 非使用。
argument-hint: "[base-branch] [--title <title>] [--no-watch]"
disable-model-invocation: false
allowed-tools: Bash(git *) Bash(gh *) Bash(sleep *) Bash(python *) Bash(cat *) Read Write ScheduleWakeup TaskList TaskStop
---

# PR 作成 + CI 監視 + レビュー対応 (end-to-end)

`/create-pr` 1 コマンドで PR ライフサイクル全体を完結する skill:

**push → PR 作成 → CI 監視ループ → review thread 返信 + resolve → 報告**

過去 `/create-pr` → `/watch-pr` → `/reply-review` を別々の skill 呼び出しで連鎖していたが、 「次の skill を Skill ツールで呼べ」 という散文 handoff は LLM が実行を飛ばすと工程が抜ける (PR #496 / #505 で発生)。 本 skill は全工程を **inline フェーズ** として持ち、 skill 間 handoff をゼロにする。

> 単体利用: CI 監視のみ → `/watch-pr <PR#>`、 review 対応のみ → `/reply-review <PR#>`、 backlog 集計 → `/check-review-backlog`。 これらは本 skill のフェーズ 5 / 6 と同一手順の standalone 版。

## 自動発動条件

- 「PR を作って / 出して」「pull request を作って」「この変更で PR にして」「branch を push して PR にして」

明示呼び出し: `/create-pr` / `/create-pr <base-branch>` / `/create-pr --no-watch` (PR 作成のみ、 監視ループに入らない)

## 引数

- `$ARGUMENTS` 空: base = `dev` (このリポジトリの基準ブランチ)
- `<base-branch>`: 明示指定 (例: `main`)
- `--title <title>`: title 上書き (デフォルトは最新コミット message から抽出)
- `--no-watch`: フェーズ 5/6 (CI 監視・review 対応) を skip し PR 作成で終了

## 制約

- **マイルストーン非付与**: `--milestone` を付けない。 本文に「M1」等も書かない
- **auto-merge 禁止**: `gh pr merge --auto` 等を使わない。 merge するかどうかはユーザーが決める。 review thread の resolve は merge ではないので、 この制約には当たらない
- **本文書き換えは body-file**: 既存 PR の本文を変えるときは `gh pr edit --body-file` で本文を書き換え、 補足を新しいコメントとして足さない。 review thread への reply はこの制約の対象外
- **--no-verify 禁止** (CLAUDE.md): hook bypass 系を使わない
- **review thread の自動 reply は Copilot の style 指摘だけ**: SAFE-stale / SAFE-copilot-style (どちらも Copilot bot の style noise) だけ自動 reply+resolve。 人間 reviewer の指摘と Copilot の logic/security 指摘は、 ファイルが更新済 (stale) でも user 判断 (フェーズ 6)

## PR 本文フォーマット (重要 — テンプレート準拠必須)

**PR 本文は `.github/pull_request_template.md` の必須セクションをすべて含むこと。** `PR metadata` workflow (`.github/workflows/pr-metadata.yml`) の `pr-body-validate` step が以下を検査し、 欠けると PR が必ず red になる (PR #505 で発生した既知バグ — 旧フォーマットはこのゲートを通らなかった):

- 本文が空でない
- `## Test Plan` セクションが存在し非空 (**大文字 P**。 `## Test plan` は grep `^## Test Plan` に不一致で fail。 `<!-- -->` コメントだけも fail)
- `## Risk Level` セクションでチェックボックスがちょうど **1 個** `- [x]`
- `## Affected Components` セクションでチェックボックス最低 1 個 `- [x]`
- `## Type` セクションでチェックボックス最低 1 個 `- [x]`
- `## Runtime Coverage` セクションに全ランタイム (Python G2P / Python runtime / Rust / Go / C# / C++ / WASM-npm / Kotlin / Swift) の行があり、 各行の Status が `changed` / `n/a` / `unaffected` / `gap` のどれか。 `changed` は Test / Reason 欄にテストファイル、 それ以外は理由が必須。 ランタイムの振る舞いを変えない PR (CI / docs / 学習 / テストだけ) は表の代わりに `- [x] No runtime behavior change` でよいが、 差分がランタイムの製品コード (`src/python/g2p` `src/python_run` `src/rust` `src/go` `src/csharp` `src/cpp` `src/wasm` `android` `Sources` の、 テスト・fixture・examples・Markdown 以外) に触れていると fail。 製品コードを変えたランタイムの行が `n/a` / `unaffected` でも fail
- `## Test Plan` の行に「未確認」「未検証」「not verified」「not yet verified」「unverified」があると fail (大文字小文字無視。 「未確認の項目はない」のような否定、 インラインコード、 コードブロック、 `<!-- -->` は見ない)。 手元で動かせない手順は、 この PR の CI のどの job で確かめるかを書く。 merge 後の dev でしか回らない job は確認にならない (PR #1345 / #1340 が「未確認」のまま merge され、 dev で落ち続けた)

検査の本体は `scripts/check_pr_body.py` (テスト: `tests/scripts/test_check_pr_body.py`)。 push 前にフェーズ 2.5 で同じスクリプトを回せる。

PR title は **70 文字以内**、 `type(scope):` prefix (例 `fix(g2p):` `ci:` `feat(workflow):`)。 同じ workflow の `pr-title-check` step が Conventional Commits 形式 (type: `feat` / `fix` / `chore` / `docs` / `test` / `ci` / `refactor` / `perf` / `build` / `style` / `revert`) を、 `commitlint` step が PR で追加した各 commit message (現在の base との merge-base から head まで、 merge commit を除く。 `scripts/commitlint_pr_range.py`) を検査する。 dev を merge で取り込んでも dev 側の commit は検査対象にならない。

PR 本文は以下を **この順** で含める (1-8 と 2 の直後の Runtime Coverage は template 準拠の必須セクション、 9-10 は create-pr 独自の value-add):

1. `## Summary` — 解決する問題 / 動機 (1-3 文)。 時系列表現 (Phase 1/2) は使わない
2. `## Affected Components` — 該当を `- [x]` (最低 1 個): Python / Rust / C# / C++ / Go / WASM-npm / Kotlin-Android / Swift-iOS / Docker / CI-CD / Documentation
   - `## Runtime Coverage` — Affected Components の直後。 template の表の全行 (Python G2P / Python runtime / Rust / Go / C# / C++ / WASM-npm / Kotlin / Swift) に Status (`changed` + テストファイル / `n/a` / `unaffected` / `gap` + 理由) を書く。 ランタイムの振る舞いを変えない PR は `- [x] No runtime behavior change` だけでよい
3. `## Type` — 該当を `- [x]` (最低 1 個): Bug fix / New feature / Refactoring / Documentation / CI/CD / Dependencies
4. `## Risk Level` — patch / minor / major の **ちょうど 1 個**を `- [x]` (patch=bugfix/内部, minor=新機能/非破壊, major=破壊的変更)
5. `## Contract Impact` — `docs/spec/*.toml` 影響。 無ければ `- [x] None`
6. `## 変更内容` — 機能カテゴリ別の表 `機能名 / 動作 / これがないと起こること` の 3 列
7. `## 設計判断` — 意思決定の根拠 bullet (conservative/aggressive 判断・誤検出回避・bypass 経路・既存整合)
8. `## Test Plan` — `- [ ]` で reviewer がそのまま使える具体的手順 (抽象表現禁止)。 「未確認」「not verified」等を残さない (手元で動かせないものは、 この PR の CI のどの job で確かめるかを書く)
9. `## Checklist` — Tests pass locally / No GPL-LGPL deps / Documentation updated
10. `## Related Issues` — `Closes #N` 等、 無ければ「なし」

禁止: 時系列 (Phase/開発過程)、 マイルストーン番号、 「LLM が生成」 等の co-authored note。

## 実行手順

### フェーズ 1: ブランチ状態確認

範囲は必ず `git fetch origin` のあと `origin/<base>...HEAD` で取る。 worktree ではローカルの `<base>` ブランチが古いままのことが多く、 ローカルの base との差分を取ると、 既に merge 済みのコミットが PR 本文や監査に混ざる。 `git log A...B` は両側の差 (対称差) なので、 `--right-only` を付けて HEAD 側だけにする。 `git diff A...B` は merge-base からの差分なのでそのままでよい。

```bash
git fetch origin
BASE=dev   # 引数で base を指定したときはその名前
BRANCH=$(git rev-parse --abbrev-ref HEAD)
git status --short
git log --oneline --right-only "origin/$BASE...HEAD"
git diff --stat "origin/$BASE...HEAD"
UPSTREAM=$(git rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || echo "no-upstream")
if [ "$UPSTREAM" != "origin/$BRANCH" ]; then
  echo "upstream が origin/$BRANCH ではない ($UPSTREAM)。 フェーズ 3 の push で付け直す"
fi
```

確認: working tree、 commit が 1 つ以上 ahead か、 `@{u}` が `origin/<branch>` か。 `git worktree add -b <branch> <path> origin/dev` で作ったブランチは upstream が `origin/dev` になるので、 ここで不一致になる (フェーズ 3 の push で直る)。 ブランチが `dev`/`main` なら停止 (feature ブランチ必須)。

### フェーズ 2: PR 本文 draft 作成

`git log --right-only "origin/$BASE...HEAD" --pretty=format:"%h %s%n%b"` で全 commit を読み、 機能カテゴリ・規模・トレードオフを抽出。 上記 10 セクションを埋めて `/tmp/pr-body-<branch-slug>.md` に書き出す。

### フェーズ 2.5: PR 本文 self-check (pr-body-validate 先取り)

push 前に必須セクションを検証する。 1 つでも欠けたら修正してからフェーズ 3 へ:

```bash
B=/tmp/pr-body-<branch-slug>.md
for s in "## Summary" "## Affected Components" "## Runtime Coverage" "## Type" "## Risk Level" "## Contract Impact" "## Test Plan" "## Checklist" "## Related Issues"; do
  grep -qF "$s" "$B" || echo "MISSING: $s"
done
# Risk Level は [x] ちょうど 1 個であること (出力が 1 でなければ fail)
awk '/^## Risk Level/{f=1;next}/^## /{f=0}f' "$B" | grep -cE '^- \[x\] '
# Affected Components は [x] 1 個以上
awk '/^## Affected Components/{f=1;next}/^## /{f=0}f' "$B" | grep -cE '^- \[x\] '
# Type は [x] 1 個以上
awk '/^## Type/{f=1;next}/^## /{f=0}f' "$B" | grep -cE '^- \[x\] '
```

Runtime Coverage の表 (行の欠け・Status・テストファイル / 理由)、 `No runtime behavior change` と差分の食い違い、 Test Plan の「未確認」は、 CI と同じスクリプトで確かめる (差分は `origin/$BASE...HEAD`):

```bash
python3 scripts/check_pr_body.py --body-file "$B" --base "origin/$BASE" --head HEAD
```

ランタイムのコードを変えた PR は、 `/check-cross-runtime` を回し、 出力 (touched / 機能 → ランタイム → 実装ファイルの表) を Runtime Coverage の各行と照らす。 同じ規則を持つのに表で `n/a` にしたランタイム、 触っていないのに `changed` にしたランタイム、 理由のない `gap` が無いかを見て、 食い違いは本文を直すか、 同じ PR で横展開する。

### フェーズ 3: push

upstream の有無や名前にかかわらず、 常に同じ名前の remote branch に push し、 upstream を付け直す。 素の `git push` は、 upstream が `origin/dev` のブランチ (worktree で作ったもの) では名前が違うため拒否される:

```bash
git push -u origin "HEAD:refs/heads/$BRANCH"
```

### フェーズ 4: PR 作成 / 既存 PR 更新

`gh pr list --head <branch> --json number` で既存 PR を判定:

```bash
# 新規
gh pr create --base <base> --title "<title>" --body-file /tmp/pr-body-<branch-slug>.md
# 既存 (本ブランチに PR があれば本文置換)
gh pr edit <PR#> --body-file /tmp/pr-body-<branch-slug>.md
```

`--milestone` は付けない。 PR URL / 番号を控える。

`--no-watch` 指定時はここで終了 (PR URL を報告)。 それ以外はフェーズ 5 へ自動継続 (確認を挟まない)。

### フェーズ 5: CI 監視ループ (inline — skill handoff なし)

PR 作成後、 CI を完了まで監視する。 **`/watch-pr` skill は呼ばず以下を本 skill 内で実行する。**

**5.1 ポーリング** — `gh pr checks <PR> --json name,bucket` を取得し bucket (pass/fail/pending/skipping/cancel) を集計。

同じリポジトリから dev への PR では、対応表 `.circleci/offload.toml` に載った Linux の job が
CircleCI で回る (PR offload、[`docs/ci/circleci-pilot.md`](../../../docs/ci/circleci-pilot.md))。
CircleCI は GitHub App pipeline の trigger で自動で起動するので、本 skill は起動しない。結果は
commit status `ci/circleci: <job>` として `gh pr checks` に出る (`workflow` は空、`link` は
CircleCI の job) ので、ほかの check と同じく bucket で集計する。失敗のログは GitHub Actions では
なく CircleCI 側 (`link` の先) にある。`required-gate/all-workflows` は、対応表の job について
Actions か CircleCI のどちらかの success を待つので、CircleCI の結果が届くまで pending になる。
fork の PR では CircleCI は起動せず、対応表の job も Actions で回る。
手動 pilot (`circleci-linux-script-pilot` などの manual parameter) は PR offload と別物で、
ユーザーが明示したときだけ同文書の手順で起動し、別集計する。CircleCI の status を review や
approve の根拠には使わない。

> 既存のフォーク PR (`gh pr view <PR> --json isCrossRepository` が `true`) のブランチに push してこの skill を使った場合、 checks が 0 件なのは承認待ち (`action_required`) のため。 承認の手順と、 push 先・コメントが来ない点は `watch-pr/SKILL.md` のフェーズ 1.5 に従う。 承認はユーザーの了承を得てから行う。

**5.2 判定** (上から順に当てはめる):

- **pending ≥ 1** → 5.3 (継続監視)
- **fail ≥ 1** → 5.4 (失敗分析) を実行後、 フェーズ 6 → フェーズ 7
- **cancel ≥ 1** (fail = 0 かつ pending = 0) → **cancelled**。 緑ではない (macOS runner 不足などで job が走らなかった可能性がある)。 5.4 で cancel の job を調べ、 5.5 の手順で再実行を提案する。 報告に「all green」と書かない
- **fail = 0 かつ pending = 0 かつ cancel = 0** → all green。 フェーズ 6 を実行し all-resolved ならフェーズ 7 で完了報告

**5.3 継続監視 (self-pace)**:

- background watcher が未 arm なら arm する (`Bash` を `run_in_background: true` で):
  `gh pr checks <PR> --json name,bucket` を ~120s 間隔でポーリングし、 pending=0 になったら集計行を出力して exit するループ。 完了通知でループに再入する。
- fallback として `ScheduleWakeup(delaySeconds=1800, prompt="/create-pr ...<元の引数>")` を設定。
- watcher 完了通知 か wakeup で 5.1 に再入。 各再入でフェーズ 6 (review) も実行する。
- 4 時間以上 pending が続く場合はループを終了し user に報告。

**5.4 失敗分析** — 失敗 / cancel の check の `link` (`.../actions/runs/<run-id>/job/<job-id>`) から run id を取り、 失敗 step のログと annotation をまとめて取って分類する。 `The job was not acquired by Runner` はログではなく annotation (`gh run view <run-id>` の ANNOTATIONS) にだけ出る。 名前が `ci/circleci: <job>` の形の check (PR offload) は `link` が CircleCI の job で run id を持たないので、 下の block と 5.5 の `gh run rerun` は使えない。 `link` を示して CircleCI の画面でログを読んで分類し、 一時的な失敗ならユーザーの了承を得て CircleCI の画面の「Rerun workflow from failed」か、 新しい commit の push で再実行する:

```bash
RUN_ID=$(printf '%s\n' "$LINK" | sed -E 's#.*/actions/runs/([0-9]+).*#\1#')
# 一時的な失敗 (再実行で直る) の signature。 watch-pr / watch-ci-patterns と同じ文字列を使う
FLAKE_RE='could not resolve plugin artifact|Could not resolve|plugins\.gradle\.org|The job was not acquired by Runner|timed out|timeout|connection reset|connection refused|rate limit|TLS handshake|ECONNRESET|ETIMEDOUT|502 Bad Gateway|503 Service Unavailable'
# テストの失敗の signature (大文字小文字を区別する)。 素の `FAILED` は使わない:
# Gradle は取得失敗でも必ず `BUILD FAILED` を出すので、 一時的な失敗まで TEST になる
TEST_FAIL_RE='FAILED .*::|FAILED.*test_|--- FAIL:|panicked at|test result: FAILED| > .+ FAILED|There were failing tests|AssertionError|Failed!  - Failed:'
LOG="${TMPDIR:-/tmp}/run_$RUN_ID.log"
{ gh run view "$RUN_ID" --log-failed 2>&1 | tail -n 200; gh run view "$RUN_ID" 2>&1; } > "$LOG"
# テストの失敗が 1 つでもあれば TEST (再実行で流さない)。 なければ FLAKE_RE を見る
if grep -Eq "$TEST_FAIL_RE" "$LOG"; then
  grep -E "$TEST_FAIL_RE" "$LOG" | head -n 5 | sed 's/^/TEST: /'
elif grep -Eiq "$FLAKE_RE" "$LOG"; then
  echo "FLAKE: $(grep -Eio "$FLAKE_RE" "$LOG" | head -n 1)"
fi
# cancel の job: runner_name が null なら runner が割り当てられないまま cancel された (flake)
gh api --paginate "repos/ayutaz/piper-plus/actions/runs/$RUN_ID/jobs?per_page=100" \
  --jq '.jobs[] | select(.conclusion == "cancelled") | "\(.name)\trunner=\(.runner_name // "null")"'
```

| 分類 | signature | 推奨アクション |
|------|-----------|---------------|
| format drift | `ruff` `cargo fmt` `gofmt` `clippy` 系 | `pre-commit run --all-files` で修復 |
| test fail | `TEST_FAIL_RE` に当たる (pytest `FAILED <path>::`、 Go `--- FAIL:`、 Rust `panicked at` / `test result: FAILED`、 Gradle `<Class> > <test> FAILED` / `There were failing tests`、 `AssertionError`、 dotnet `Failed!  - Failed:`)。 Gradle の `BUILD FAILED` / `FAILURE: Build failed` は取得失敗でも出るので test fail の signature ではない | テスト名を抽出して提示 |
| build error | `error[E` `cannot find` | ログ提示、 user 方針確認 |
| flake (一時的な失敗) | `FLAKE_RE` に当たる (Gradle の plugin / 依存の取得失敗 `could not resolve plugin artifact` `Could not resolve` `plugins.gradle.org`、 `The job was not acquired by Runner`、 timeout / network / rate limit)、 または runner=null の cancel | 5.5 の手順で再実行を提案 |
| cancel (runner あり) | `runner=<name>` の cancel (手動 cancel・concurrency・timeout) | ログで原因を確かめ、 一時的なら 5.5 で再実行を提案 |
| contract drift | `MISMATCH` `OUT OF SYNC` | 該当 `/check-*` skill 案内 |
| PR 本文 (`pr-body-validate`) | `Missing required section` `section is empty` `must have exactly 1 box` `must have at least 1 box` | フェーズ 2 に戻り本文修正 → `gh pr edit --body-file` |
| PR title (`pr-title-check`) | `PR title does NOT match Conventional Commits` | `gh pr edit <PR> --title "<type>(<scope>): ..."` |

上の block は、 `TEST_FAIL_RE` に当たれば `TEST:`、 当たらずに `FLAKE_RE` に当たれば `FLAKE:` を出す。 `FLAKE:` でも build error の signature が出ていたら flake にしない (本物の失敗を再実行で流さない)。 再実行しても同じ signature で落ちたら flake ではない (Gradle の `Could not resolve` は、 存在しない version を指定したときにも出る)。

分類結果と推奨アクションを user に提示。 format drift / PR 本文 / PR title は本 skill で修正→push (本文・title は `gh pr edit`) まで実施してよい。 test/build error は user 判断。

**5.5 再実行 (flake / cancel)** — ユーザーの了承を得てから実行する。 run が実行中 (`status` が `completed` でない) のあいだは `gh run rerun --failed` が拒否されるので、 completed になるまで待つ (待つあいだは 5.3 の background watcher と同じく `run_in_background: true` で回す):

```bash
until [ "$(gh run view "$RUN_ID" --json status --jq .status)" = "completed" ]; do sleep 60; done
gh run rerun "$RUN_ID" --failed   # 失敗・cancel の job だけ再実行する
# HTTP 500 で失敗したら REST API を直接呼ぶ
gh api -X POST "repos/ayutaz/piper-plus/actions/runs/$RUN_ID/rerun-failed-jobs"
```

再実行したら 5.1 に戻って監視を続ける。

### フェーズ 6: review thread 返信 + resolve (inline — skill handoff なし)

CI 監視の各 iteration および all-green 時に **必ず実行する。** `/reply-review` skill は呼ばず以下を実行:

**6.1 未解決 thread 取得**:

```bash
gh api graphql -f query='
query($pr: Int!) {
  repository(owner: "ayutaz", name: "piper-plus") {
    pullRequest(number: $pr) {
      reviewThreads(first: 50) { nodes {
        id isResolved
        comments(first: 1) { nodes {
          databaseId path body author { login } originalCommit { oid }
        } }
      } }
    }
  }
}' -F pr=<PR> --jq '.data.repository.pullRequest.reviewThreads.nodes[] | select(.isResolved==false)'
```

**6.2 各 thread を分類**:

stale = コメント以降に該当ファイルが更新済 (`git log <originalCommit.oid>..HEAD -- <path>` が非空)。 ファイルが変わっただけで、 指摘された箇所が直ったとは限らない。

- **SAFE-stale**: Copilot bot (`author.login` = `copilot-pull-request-reviewer` or `*[bot]`) の style noise (`^Consider (using|renaming)\b` `^Optional:` `\bnit:` 等) で、 かつ stale
- **SAFE-copilot-style**: Copilot bot の style noise で、 stale でない
- **REVIEW-stale**: stale だが Copilot の style noise ではない (人間 reviewer の指摘、 Copilot/CodeQL の logic / security / API 指摘)。 自動 reply / resolve せず、 `🔶 stale` の印を付けて REVIEW 表に出す
- **REVIEW-human**: author が人間 reviewer (stale でない)
- **REVIEW-blocker**: Copilot/CodeQL の logic / security / API 指摘 (style noise でない、 stale でない)

**6.3 SAFE 系の自動対応** — 各 SAFE thread に REST API で reply → GraphQL で resolve:

```bash
# PR_NUM = PR 番号、 DATABASE_ID = comment の databaseId、 THREAD_ID = thread の id、
# REPLY_BODY = 「対応しました (commit <hash>)。<要約>」 などの返信本文
# reply (in_reply_to は REST の comment databaseId)
gh api "repos/ayutaz/piper-plus/pulls/$PR_NUM/comments" --method POST \
  -F in_reply_to="$DATABASE_ID" -f body="$REPLY_BODY"
# resolve (threadId は GraphQL node ID)
gh api graphql -f query='mutation($id:ID!){resolveReviewThread(input:{threadId:$id}){thread{isResolved}}}' -f id="$THREAD_ID"
```

**6.4 REVIEW 系** (REVIEW-stale を含む) — 自動 reply / resolve せず、 表形式で user に提示し判断を促す。 user が修正を指示したら: 修正 → commit → push → 該当 thread に reply (commit hash 付き) → resolve。 修正コミット後の reply+resolve を忘れないこと (PR #505 で抜けた工程)。

> 詳細な分類 regex と API の注意点 (node ID と databaseId の取り違え等) は `reply-review/SKILL.md` を参照。 手順自体は上記で完結している。

### フェーズ 7: 最終報告

```text
PR #<N>: https://github.com/ayutaz/piper-plus/pull/<N>

CI: <all green / red N 件 / cancelled N 件 / pending N 件>
Review: <resolved N 件 / 自動対応 N 件 / user 判断待ち N 件>

次のアクション:
- <red なら> 失敗分類と推奨アクション
- <cancelled なら> cancel の job と runner の有無、 再実行の提案 (緑とは書かない)
- <REVIEW 残あれば> user 判断が必要な thread
- <all green + resolved 全部> merge 判断は user に委ねる (auto-merge 禁止)
```

## guard hook 回避

PR body 内に `--no-verify` 等の禁止文字列があると pre-commit / GitHub hook が誤検出することがある:

- 実行コマンドは抽象表記にする (「auto-merge」「hook bypass フラグ」等)
- 禁止文字列を含めたい場合は `--body-file` 経由で渡す (引数で渡さない)

## 使用例

```text
/create-pr                          # dev base に PR 作成 → CI 監視 → review 対応まで自動
/create-pr main                     # main base
/create-pr --title "fix(g2p): ..."  # title 上書き
/create-pr --no-watch               # PR 作成のみ (監視ループに入らない)
```

## 関連 skill

- `/watch-pr <PR#>`: 本 skill フェーズ 5 の standalone 版 (既存 PR の CI 監視のみ)
- `/reply-review <PR#>`: 本 skill フェーズ 6 の standalone 版 (既存 PR の review 対応のみ)
- `/check-review-backlog`: 全 open PR の未解決 review 集計
- `/loop /watch-pr <PR#>`: CI を長時間継続監視 (本 skill フェーズ 5 を loop 化)
- `/sync-docs`: PR 作成前のドキュメント整合性監査 (推奨フロー: `/sync-docs` → `/create-pr`)

## 期待効果

- **skill 間 handoff ゼロ** — push / PR 作成 / CI 監視 / review 対応が 1 skill の連続フェーズ。 「次の skill を呼び忘れて工程が抜ける」 (PR #496 / #505) を構造的に防止
- PR 本文が `pull_request_template.md` 準拠で `pr-metadata.yml` の `pr-body-validate` を必ず通る
- PR body の構造標準化、 フェーズ/マイルストーン表記の排除
- review thread の reply+resolve 漏れ防止
