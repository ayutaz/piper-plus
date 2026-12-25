---
name: watch-pr
description: PR push 直後 / 既存 PR の CI 監視 (`/create-pr` はフェーズ 5 で同等の監視を inline 実行し本 skill を chain しない。 本 skill はその standalone 版) / レビュー対応 / merge 前確認 の文脈で発動。`gh pr checks` を一度 polling し green / red / pending を集計、 red なら失敗 job のログを fetch して「format drift / test fail / build error / flake / contract drift」に分類。 同時に unresolved review thread (人間 / Copilot) も集計し、 安全カテゴリ (Copilot の style 指摘。 stale のものを含む) は `/reply-review --auto-safe` を auto chain で起動して reply + resolve まで自動完了。 人間 reviewer / blocker 候補は stale でも user 判断のため提示のみ。 `/loop /watch-pr <PR>` で継続監視に使える。
argument-hint: "[pr-number]"
disable-model-invocation: false
allowed-tools: Bash(gh pr checks *) Bash(gh pr view *) Bash(gh run view *) Bash(gh api *) Bash(git rev-parse *) Bash(git branch *) Read Grep Skill
---

# PR CI Status Watcher

PR の CI checks を 1 回ポーリングして状態を集計する skill。継続監視は `/loop` と組み合わせる:

```text
/loop /watch-pr 489       # 5 分間隔で polling、red/green/timeout で通知
/watch-pr                 # 引数省略時は現在ブランチに紐づく PR を自動検出
```

## 引数

- `$1` (任意): PR 番号 (例: `489`)。省略時は `gh pr view --json number` で現在ブランチから自動取得

## 実行前の確認

- ブランチ: !`git rev-parse --abbrev-ref HEAD`
- 引数: $ARGUMENTS

## 手順

### フェーズ 1: PR 番号の確定

引数 `$1` がない場合、現在ブランチに紐づく PR を取得:

```bash
PR_NUM=$(gh pr view --json number --jq '.number' 2>/dev/null)
```

該当 PR がない場合 (= まだ push していない / PR 未作成) は、その旨をユーザーに報告して停止。

### フェーズ 1.5: フォーク PR の確認

```bash
gh pr view "$PR_NUM" --json isCrossRepository,headRepositoryOwner,headRefName,headRefOid \
  --jq '{fork: .isCrossRepository, owner: .headRepositoryOwner.login, branch: .headRefName, head: .headRefOid}'
```

`fork` が `true` (フォークからの PR) なら、 次の 4 点がこのリポジトリのブランチの PR と違う (#934, 2026-11):

- **checks が 0 件 / 一部しか出ないのは承認待ち**。 maintainer がフォークのブランチに push すると (`gh pr update-branch` を含む)、 その head の workflow 実行は `action_required` (承認待ち) になり PR の checks に出ない (リポジトリの承認設定と、 投稿者が初めての貢献者かどうかで変わる)。 「CI が動いていない」と報告する前に数える (pull_request で動く workflow は 70 本以上あり、 既定の 1 ページ 30 件では足りない):

  ```bash
  gh api --paginate "repos/ayutaz/piper-plus/actions/runs?head_sha=<head>&status=action_required&per_page=100" \
    --jq '.workflow_runs[] | "\(.id) \(.name)"'
  ```

  承認は差分を確認してからユーザーに聞き、 了承を得て 1 件ずつ `gh api -X POST repos/ayutaz/piper-plus/actions/runs/<id>/approve`。 外部の人のコードを CI で走らせる操作なので、 自分で判断して承認しない。
- **`gh pr update-branch` や push のあとは、 新しい head でまた承認が要る**。 push を重ねる予定なら最後の head で一度だけ承認する。
- **フォークへの push 先**は `git push https://github.com/<owner>/<repo>.git HEAD:<branch>`。 `gh pr checkout` のローカル名が PR のブランチ名と違うと素の `git push` は拒否される。 dev の取り込みは投稿者のコミットを書き換えない merge (`gh pr update-branch` の既定) にし、 rebase しない。
- **PR へのコメントは来ない**。 フォーク PR の `GITHUB_TOKEN` は読み取り専用なので、 bundle-size / memory / RTF などのコメントのステップは飛ばされ、 本文は各 run の Summary ページ (`gh run view <run-id> --web`、 または `https://github.com/ayutaz/piper-plus/actions/runs/<run-id>`) にだけ出る。 `gh run view` の端末出力には job summary は出ない。 コメントのステップが `Resource not accessible by integration` で落ちていたら、 フォーク判定の付け忘れ (pre-commit hook `fork-pr-comment-guard` が見逃した書き方) として報告する。

### フェーズ 2: CI checks の一括取得

```bash
gh pr checks "$PR_NUM" --json name,state,bucket,link,workflow --jq '.[]'
```

`gh pr checks --json` に `conclusion` フィールドはない (指定すると `Unknown JSON field` エラー)。 使えるフィールドは `bucket` / `completedAt` / `description` / `event` / `link` / `name` / `startedAt` / `state` / `workflow` (`gh pr checks --help` の JSON FIELDS)。 集計は `bucket` で行う:

- **bucket**: `pass` / `fail` / `pending` / `skipping` / `cancel` (`state` を gh が 5 分類したもの)
- **state** (詳細表示用): `SUCCESS` / `FAILURE` / `PENDING` / `SKIPPED` / `NEUTRAL` / `CANCELLED` 等。 例: `NEUTRAL` と `SKIPPED` はどちらも bucket `skipping`

pending があると `gh pr checks` は exit code 8 で終わる (失敗ではない)。

同じリポジトリから dev への PR では、対応表 `.circleci/offload.toml` に載った Linux の job が
CircleCI で回る (PR offload、[`docs/ci/circleci-pilot.md`](../../../docs/ci/circleci-pilot.md))。
CircleCI は GitHub App pipeline の trigger で自動で起動し、結果は commit status
`ci/circleci: <job>` として `gh pr checks` に出る (`workflow` は空、`link` は CircleCI の job)。
これもほかの check と同じく bucket で集計する。

- 失敗の分類に使うログは GitHub Actions ではなく CircleCI 側 (`link` の先) にある。`gh run view` では
  取れないので、`link` を示して CircleCI の画面で確かめる。
- `required-gate/all-workflows` は、対応表の job について Actions か CircleCI のどちらかの success を
  待つ。CircleCI の status がいつまでも来ないときは pending のまま止まる (緑にはならない)。原因
  (trigger の設定・credit・CircleCI の障害) と戻し方は同文書の「止める」を参照する。
- fork の PR では CircleCI は起動せず、対応表の job も Actions で回る。

手動 pilot (manual parameter の pipeline) は PR offload と別物で、`gh pr checks` に必ず現れる
status ではない。起動済みと明示された場合だけ同文書の runbook に沿って別集計する。CircleCI の
status から review reply、approve、required context の変更を自動実行しない。

### フェーズ 3: 集計とサマリ

以下のテーブルでサマリを表示 (件数は実際の集計値):

```text
## PR #<N> CI Status (<HH:MM:SS>)

| State        | Count |
|--------------|-------|
| ✅ Success   | <n>   |
| ❌ Failure   | <n>   |
| 🔁 Pending   | <n>   |
| ⏭️ Skipped   | <n>   |
| ⚠️ Cancelled | <n>   |

Total: <total> checks
```

判定ルール:

- **All green** (failure=0, pending=0, cancelled=0): 「全 N checks green、merge 可能状態」
- **Red** (failure ≥ 1): フェーズ 4 へ
- **Cancelled** (cancelled ≥ 1、 failure=0、 pending=0): 緑ではない。 macOS runner 不足などで job が走らなかった可能性がある。 フェーズ 4 で cancel の job を調べ、 再実行を提案する。 「all green」とは報告しない
- **Pending** (bucket `pending` ≥ 1): 「N checks がまだ走行中、再度 polling を推奨」
- **Suspicious skip** (cancelled+skipped が 3 件以上連続): silent skip の可能性を警告 (PR #419 事例)

### フェーズ 4: 失敗 / cancel の job の分析 (failure ≥ 1 または cancelled ≥ 1 のとき)

各失敗 / cancel の job について:

1. job 名と link を表示。 link (`.../actions/runs/<run-id>/job/<job-id>`) から run id を取る。 名前が `ci/circleci: <job>` の形の check (PR offload) は link が CircleCI の job で run id を持たないので、 2〜3 と下の `gh run rerun` は使わない。 link の先 (CircleCI の画面) でログを読んで 4 の pattern で分類し、 一時的な失敗ならユーザーの了承を得て CircleCI の画面の「Rerun workflow from failed」か、 新しい commit の push で再実行する
2. 失敗 step のログ (最大 200 行) と annotation をまとめて fetch する。 `The job was not acquired by Runner` はログではなく annotation (`gh run view <run-id>` の ANNOTATIONS) にだけ出る
3. cancel の job は、 runner が付いたかを確かめる。 `runner_name` が null なら runner が割り当てられないまま cancel された (Flake)

   ```bash
   RUN_ID=$(printf '%s\n' "$LINK" | sed -E 's#.*/actions/runs/([0-9]+).*#\1#')
   # 一時的な失敗 (再実行で直る) の signature。 create-pr / watch-ci-patterns と同じ文字列を使う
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
   gh api --paginate "repos/ayutaz/piper-plus/actions/runs/$RUN_ID/jobs?per_page=100" \
     --jq '.jobs[] | select(.conclusion == "cancelled") | "\(.name)\trunner=\(.runner_name // "null")"'
   ```

4. ログを以下の pattern で分類:
   - **Format drift**: `ruff` `cargo fmt` `gofmt` `dotnet format` `clippy` 系のエラー → ローカル `pre-commit run --all-files` で修復可能
   - **Test fail**: `TEST_FAIL_RE` に当たる (pytest `FAILED <path>::`、 Go `--- FAIL:`、 Rust `panicked at` / `test result: FAILED`、 Gradle `<Class> > <test> FAILED` / `There were failing tests`、 `AssertionError`、 dotnet `Failed!  - Failed:`) → どのテストかを抽出。 Gradle の `BUILD FAILED` / `FAILURE: Build failed` は取得失敗でも出るので Test fail の signature ではない
   - **Build error**: `error[E0` `cannot find` `undefined reference` 系 → コンパイルエラー
   - **Flake** (一時的な失敗): `FLAKE_RE` に当たる (Gradle の plugin / 依存の取得失敗 `could not resolve plugin artifact` `Could not resolve` `plugins.gradle.org`、 `The job was not acquired by Runner`、 timeout / network / rate limit)、 または runner=null の cancel → 下の手順で再実行を提案
   - **Cancel (runner あり)**: 手動 cancel・concurrency・timeout のどれか → ログで原因を確かめる
   - **Contract drift**: `MISMATCH` `OUT OF SYNC` `byte-for-byte` 系 → 該当 `check-*` skill を案内

   上の block は、 `TEST_FAIL_RE` に当たれば `TEST:`、 当たらずに `FLAKE_RE` に当たれば `FLAKE:` を出す。 `FLAKE:` でも Build error の signature が出ていたら Flake にしない。 再実行しても同じ signature で落ちたら Flake ではない (Gradle の `Could not resolve` は、 存在しない version を指定したときにも出る)。
5. 分類別に推奨アクションを提示

**再実行の手順 (Flake / Cancel)** — ユーザーの了承を得てから実行する。 run が実行中 (`status` が `completed` でない) のあいだは `gh run rerun --failed` が拒否されるので、 completed になるまで待つ:

```bash
until [ "$(gh run view "$RUN_ID" --json status --jq .status)" = "completed" ]; do sleep 60; done
gh run rerun "$RUN_ID" --failed   # 失敗・cancel の job だけ再実行する
# HTTP 500 で失敗したら REST API を直接呼ぶ
gh api -X POST "repos/ayutaz/piper-plus/actions/runs/$RUN_ID/rerun-failed-jobs"
```

### フェーズ 5: Unresolved review thread の集計

CI status とは独立で、 review コメント / Copilot 指摘が未解決のまま残っていないか
を毎回チェック。 `/check-review-backlog --pr <PR>` 相当の GraphQL を呼ぶ:

```bash
gh api graphql -f query='
query($owner: String!, $name: String!, $number: Int!) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: 50) {
        nodes {
          isResolved
          isOutdated
          comments(first: 1) {
            nodes {
              author { login }
              path
              body
              createdAt
            }
          }
        }
      }
    }
  }
}' -F owner=ayutaz -F name=piper-plus -F number="$PR_NUM" --jq \
'.data.repository.pullRequest.reviewThreads.nodes
 | map(select(.isResolved == false))
 | length, map(select(.isResolved == false))[]'
```

集計:

- **Unresolved 0 件**: review 障害なし、 next phase へ
- **Unresolved ≥ 1 件**:
  - reviewer 別 (human / Copilot bot) に分類
  - **stale check**: 該当 file がそのコメント以降に修正済みか (Copilot は修正前の commit を指したまま指摘を残すことがある)。 ファイルが変わっただけで指摘の箇所が直ったとは限らないので、 自動で閉じてよいのは Copilot の style 指摘だけ
  - 提案テーブル形式で表示:

    ```text
    ## Unresolved Review Threads (#<PR>)

    | # | Reviewer | Path | Stale? | 提案 |
    |---|----------|------|--------|------|
    | 1 | Copilot  | src/foo.py:42 | ✓ stale (b7e71c8 以降に更新済) | style 指摘なら自動 reply、 それ以外は確認 |
    | 2 | yousan   | src/bar.rs:88 | new | 修正 → `/reply-review <PR>` |
    | 3 | yousan   | src/baz.go:12 | 🔶 stale (人間の指摘なので印のみ) | 直ったか確認 → `/reply-review <PR>` |
    ```

### フェーズ 5.5: 安全カテゴリの自動 reply + resolve (auto-chain)

Unresolved review thread が 1 件以上ある場合、 **必ず**`/reply-review <PR> --auto-safe`
を Skill tool で chain 起動する。 これにより以下が自動処理される (`reply-review` の
フェーズ 1.9 参照。 どちらも Copilot bot の style noise に限る):

- **SAFE-stale**: Copilot bot の style noise (`^Consider (using|renaming)\b` 等) で、 コメント以降に該当 file が更新済 → 「修正済 (commit `<hash>`)」 reply + resolve
- **SAFE-copilot-style**: Copilot bot の style noise で stale でない → 「style 提案は本 PR の scope 外」 reply + resolve

`--auto-safe` は SAFE 系のみ実行、 **REVIEW-stale / REVIEW-human / REVIEW-copilot-blocker** は
内部で dry-run 扱いとなり提示のみ。 REVIEW-stale (stale だが人間の指摘や Copilot の logic / security 指摘) は
`🔶 stale` の印を付けて出すだけで、 閉じない。 これにより:

- ユーザの介入なく Copilot の style ノイズを片付ける
- 人間 reviewer の指摘と Copilot の logic / security 指摘は、 ファイルが更新済でも user 判断に残す (本物のバグの報告を誰も見ないまま閉じない)
- review thread への reply は PR 本文の書き換えではなく、 resolve は merge ではない。 「PR 本文は `gh pr edit --body-file` で書き換え、 コメントを足さない」「merge はユーザーが決める」の 2 つの規則には当たらない

skill 呼び出し:

```text
Skill({skill: "reply-review", args: "<PR_NUM> --auto-safe"})
```

戻り値の reply / resolve カウントを次フェーズの判定材料にする。

### フェーズ 6: 次のアクション提案

| 状態 | 推奨アクション |
|------|-------------|
| All green + Unresolved 0 (自動 resolve 後含む) | `/check-pr-ready` で最終確認、 user 確認後に merge (`gh pr merge --auto` 禁止) |
| All green + REVIEW 残 ≥ 1 (自動処理外) | user に judge を促し、 修正コミット後再度 `/loop /watch-pr <PR>` |
| Red (format drift) | `pre-commit run --all-files` をローカル実行、修正後 `/commit` |
| Red (test fail) | 該当テストファイル名を提示、`/run-tests <scope>` で再現 |
| Red (build error) | エラーログを示してユーザーに方針確認 |
| Red (flake) / Cancelled | フェーズ 4 の再実行の手順を提示 (run が completed になってから `gh run rerun <run-id> --failed`、 HTTP 500 なら REST API。 ユーザー確認後実行) |
| Red (contract drift) | `/check-pua` `/check-loanword` 等の該当 skill を提示 |
| Pending | `/loop /watch-pr <PR>` で継続監視 (auto-safe は次回 iteration でも走る) |

## 継続監視モード

ユーザーが「green になるまで監視して」と希望する場合:

```text
/loop /watch-pr <PR>
```

`/loop` skill が `/watch-pr <PR>` を再帰的に呼び出す。 各 iteration で本 skill が
CI + review thread を両方確認。 終了条件:

| iteration の結果 | アクション |
|------------------|-----------|
| All green + Unresolved 0 | ユーザーに完了通知して `/loop` を終了 |
| All green + Unresolved ≥ 1 | フェーズ 5.5 で `/reply-review --auto-safe` を chain 起動。 SAFE 系は自動 reply + resolve、 残った REVIEW 系を user に提示して `/loop` を終了 |
| Red (本物) | 失敗分析を表示して `/loop` を終了 (人間判断が必要) |
| Red (flake のみ) / Cancelled | フェーズ 4 の再実行の手順を提案 (確認後実行)、 ループは継続。 cancel が残るあいだは完了通知しない |
| Pending | 次の polling 間隔まで sleep (自動 pace は CI 状況で 4-20 分、 cache TTL の都合で IN_PROGRESS 多い時は `delaySeconds=270`、 落ち着いた状態なら `1200`+)。 各 iteration でも review thread の auto-safe chain は走る |

SAFE 系 review thread の自動 reply + resolve は本 skill のフェーズ 5.5 で行う。
REVIEW-stale / REVIEW-human / REVIEW-copilot-blocker は、 指摘が本当に直ったかを人が見る必要があるため
user 判断に委ね、 修正後にユーザが明示的に `/reply-review <PR>` を起動する形。

## 注意事項

- **無限ループ防止**: 4 時間以上 pending が続くケースは `/loop` を終了して人間に確認を促す
- **rate limit**: GitHub API は 5000 req/hour、 ポーリング間隔を 1 分未満にしない
- **silent skip**: cancelled+skipped が連続 3 以上は path filter による意図的 skip かもしれないが、 PR #419 事例のように baseline が silent に skip されることがあるので警告
- **失敗ログ取得失敗時**: `gh run view` が 404 を返す場合 (job がまだ完了していない等) はスキップ
- **cancel は緑ではない**: cancelled ≥ 1 なら all green と報告しない。 runner=null の cancel は Flake として再実行を提案する
- **merge は user-only**: 本 skill から `gh pr merge` を実行することは禁止。 merge するかどうかはユーザーが決める (auto-merge も使わない)
- **review reply は SAFE 系のみ自動**: フェーズ 5.5 で `/reply-review --auto-safe` を chain 起動。 SAFE-stale / SAFE-copilot-style (どちらも Copilot の style 指摘) だけ自動 reply + resolve。 REVIEW-stale / REVIEW-human / REVIEW-copilot-blocker は user 判断のため `/reply-review <PR>` 明示起動を待つ
- **自動コード修正は行わない**: review 指摘で「コードを直す」 必要があるものは user 判断。 Copilot の style 指摘 (stale のものを含む) のみ自動 reply で完結
- **stale 検出**: review コメント以降に同 file が更新済なら `stale` フラグ付きで提示する (Copilot は修正前の commit を指したまま指摘を残すことがある)。 stale を理由に自動で閉じるのは Copilot の style 指摘だけ

## 使用例

```text
# 現在ブランチの PR を 1 回チェック
/watch-pr

# PR #489 を 1 回チェック
/watch-pr 489

# 5 分間隔で継続監視 (loop skill が pace 決定)
/loop /watch-pr 489

# 固定 5 分間隔
/loop 5m /watch-pr 489
```

## 期待効果

- ユーザーが 7 ランタイム分の CI (PR あたり数十 checks。 例: PR #906 で 37 件) を手動で `gh pr checks` ポーリングする手間を削減
- red 時に「どの分類の失敗か」即座に分類することで対応時間を短縮
- silent skip (PR #419 type) の早期検出
