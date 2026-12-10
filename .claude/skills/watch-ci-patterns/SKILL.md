---
name: watch-ci-patterns
description: CI workflow の最近 run を集計し、 failure を「flake / drift / env / test bug」に自動分類する skill。 既存 `/watch-pr <PR>` の workflow-level 拡張。 引数なしで全 workflow の health check、 `--workflow <name>` で個別 workflow の最近失敗パターンを抽出。 docker-build のような chronic flake (2026-05 の監査時点で failure rate 45%) を可視化する。
argument-hint: "[--workflow <name>] [--limit 30] [--since 7d]"
disable-model-invocation: false
allowed-tools: Bash(gh run list *) Bash(gh run view *) Bash(gh api repos/ayutaz/piper-plus/actions/runs/*) Bash(gh workflow list *) Bash(ls .github/workflows/*) Bash(rg *) Bash(grep *) Bash(awk *) Bash(sort *) Bash(uniq *) Read Grep
---

# CI Failure Pattern Watcher

15 エージェント workflow 監査 (2026-05、 PR #498) の調査結果に基づく skill。 当時の主要 failing workflow と、 CI 統合 (#883〜#906) 後の再測定値:

| Workflow | 2026-05 監査時 | 2026-10-26 再測定 (直近 50 run) | 主要 failure 種別 (監査時) |
|----------|---------------|-------------------------------|-----------------|
| docker-build.yml | 45% | 1/39 (~3%) | flake (arm64 QEMU / disk space / network) |
| docker-test.yml | 16% | 0/37 (0%) | feature-branch test env (disk / arm64) |
| go-ci.yml | 14% | 3/46 (~7%) | dep drift (go.mod resolver) |
| csharp-ci.yml | 13% | 2/45 (~4%) | feature-branch issue-426 (docker mount) |
| multi-runtime-rtf.yml | 5% | 1/31 (~3%) | timing variance / RTF baseline |

再測定値は failure / (success + failure)。 数値は時間とともに変わるため、 判断には本 skill で集計した最新値を使う。

## 分類カテゴリ

1. **flake** (一時的な失敗): 再 run で pass する。 判定は次のどちらか。 `create-pr` / `watch-pr` と同じ基準。
   - ログか annotation が `FLAKE_RE` (フェーズ 4) に当たる: Gradle の plugin / 依存の取得失敗 (`could not resolve plugin artifact` / `Could not resolve` / `plugins.gradle.org`)、 `The job was not acquired by Runner`、 timeout / network / rate limit。
   - conclusion が `cancelled` で、 job の `runner_name` が null (runner が割り当てられないまま cancel された。 macOS runner 不足など)。
   - 再 run しても同じ signature で落ちたら flake ではない (Gradle の `Could not resolve` は、 存在しない version を指定したときにも出る)。 drift / test bug として扱う。
2. **drift**: lockfile / version pin / contract 不整合。 pre-commit で先回り可能。
3. **env**: runner OS specific / QEMU emulation / disk space / Docker daemon。
4. **test bug**: 同じ branch で再 run しても再現。 実装変更を要する。

## 引数

- `--workflow <name>`: 個別 workflow に絞る (省略時は全 workflow)
- `--limit N`: 取得する run 数 (default 30)
- `--since DUR`: 期間絞り込み (`7d` / `24h`)
- `--branch <name>`: 特定 branch に絞る (default 全 branch)

## 現在の状態

- ブランチ: !`git rev-parse --abbrev-ref HEAD`
- 引数: $ARGUMENTS

## フェーズ 1: workflow 一覧取得

```bash
# workflow は 100 本超 (.github/workflows/ に 103 ファイル、 2026-10-26)。 --limit 50 では取りこぼす
gh workflow list --limit 200 --json name,state,id --jq '.[] | select(.state == "active") | .name'
```

`--workflow` 指定時はその 1 つだけ、 省略時は全 active workflow を順次処理。

## フェーズ 2: 各 workflow の最近 run 集計

```bash
gh run list --workflow="$WORKFLOW" --limit "$LIMIT" \
    --json conclusion,name,headBranch,createdAt,displayTitle,databaseId,event
```

集計:

- 全 run 数
- conclusion 別 (success / failure / cancelled / skipped)
- failure rate (failure / (success + failure))。 cancelled は failure rate に入れないが、 件数は別に出す。 cancelled の run はフェーズ 4 で runner_name を確かめ、 runner=null なら flake として数える

CircleCI はこの `gh run` 集計へ混ぜない。opt-in pilot が明示的に起動された
場合だけ、[`docs/ci/circleci-pilot.md`](../../../docs/ci/circleci-pilot.md) の
commit/test-scope/時間/credit 表へ別行で記録する。CircleCI の run status を
Actions failure rate、required status、review/approve 判断へ変換しない。

## フェーズ 3: failure run の commit / branch クラスタリング

同じ commit SHA / branch で複数 run があれば flake 疑い。 異なる branch で同じ workflow が同じ step で fail なら drift 疑い:

```bash
gh run list --workflow="$WORKFLOW" --status=failure --limit 50 \
    --json headSha,headBranch,databaseId,createdAt \
    --jq 'group_by(.headSha) | map({sha: .[0].headSha, count: length, branches: ([.[].headBranch] | unique)}) | .[]'
```

`count >= 2 && branches.length == 1` = flake or test bug。 `count == 1 && branches.length > 1` = drift。

## フェーズ 4: 失敗ログのパターン抽出

failure / cancelled の run の上位 3 件について、 失敗 step のログと annotation (`gh run view` の ANNOTATIONS。 `The job was not acquired by Runner` はログではなくここにだけ出る) をまとめて取り、 既知 pattern と grep:

```bash
# 一時的な失敗 (再実行で直る) の signature。 create-pr / watch-pr と同じ文字列を使う
# (3 つの skill で一致することを、 tests/scripts/ の test_pr_skill_ci_rules.py が検査する)
FLAKE_RE='could not resolve plugin artifact|Could not resolve|plugins\.gradle\.org|The job was not acquired by Runner|timed out|timeout|connection reset|connection refused|rate limit|TLS handshake|ECONNRESET|ETIMEDOUT|502 Bad Gateway|503 Service Unavailable'

# テストの失敗の signature (大文字小文字を区別する)。 素の `FAILED` は使わない:
# Gradle は取得失敗でも必ず `BUILD FAILED` を出すので、 一時的な失敗まで TEST になる
TEST_FAIL_RE='FAILED .*::|FAILED.*test_|--- FAIL:|panicked at|test result: FAILED| > .+ FAILED|There were failing tests|AssertionError|Failed!  - Failed:'

LOG="${TMPDIR:-/tmp}/run_$RUN_ID.log"
{
  gh run view "$RUN_ID" --log-failed 2>&1 | tail -n 200
  gh run view "$RUN_ID" 2>&1   # ANNOTATIONS を含む
} > "$LOG"

# Pattern matching
# テストの失敗が 1 つでもあれば TEST (再実行で流さない)。 なければ FLAKE_RE を見る
if grep -Eq "$TEST_FAIL_RE" "$LOG"; then
  grep -E "$TEST_FAIL_RE" "$LOG" | head -n 5 | sed 's/^/TEST: /'
elif grep -Eiq "$FLAKE_RE" "$LOG"; then
  echo "FLAKE: $(grep -Eio "$FLAKE_RE" "$LOG" | head -n 1)"
fi
grep -Eiq "disk full|no space left" "$LOG" && echo "ENV: disk"
grep -Eiq "qemu|exec format error|illegal instruction" "$LOG" && echo "ENV: arm64-emulation"
grep -Eq "go\.mod|inconsistent vendoring|missing go\.sum" "$LOG" && echo "DRIFT: go.mod"
grep -Eq "ruff|format.*drift|cargo fmt" "$LOG" && echo "DRIFT: format"
```

cancelled の run は、 cancel された job に runner が付いたかを確かめる。 `runner_name` が null なら、 runner が割り当てられないまま cancel された (flake):

```bash
gh api --paginate "repos/ayutaz/piper-plus/actions/runs/$RUN_ID/jobs?per_page=100" \
  --jq '.jobs[] | select(.conclusion == "cancelled")
        | if (.runner_name // "") == "" then "FLAKE: cancel (runner=null)\t\(.name)"
          else "CANCEL: runner=\(.runner_name)\t\(.name)" end'
```

runner が付いたあとの cancel (`CANCEL: runner=...`) は、 手動の cancel・concurrency による打ち切り・timeout のどれかなので、 ログで原因を確かめてから分類する。

抽出した signature を分類カテゴリに mapping。 `TEST:` は test bug (`FLAKE:` は出ない)。 `FLAKE` と `ENV` / `DRIFT` が同時に出たら、 `FLAKE` 以外を優先する (本物の失敗を再実行で流さない)。

## フェーズ 5: report 生成

```markdown
## CI Pattern Report — $(date +%Y-%m-%d)

### Summary
- workflows scanned: $N
- total runs (last $LIMIT): $TOTAL
- failure rate (overall): $RATE%

### Top failing workflows (値は記入例)
| Workflow | Failure% | Primary category |
|----------|---------|------------------|
| docker-build | 45% | env (arm64 QEMU) |
| go-ci | 14% | drift (go.mod) |
| ... | ... | ... |

### Action items
- [ ] go-ci drift: `go mod tidy` を pre-push に追加検討
- [ ] docker-build flake: arm64 build を concurrency 制限
- [ ] csharp-ci issue-426: 個別 fix (test bug)
```

## フェーズ 6: 既存 skill との連携

flake と判定したら、 次の手順での再実行を提案する (実行はユーザーの了承を得てから)。 run が実行中 (`status` が `completed` でない) のあいだは `gh run rerun --failed` が拒否されるので、 completed になるまで待つ:

```bash
# 1. run が completed になるまで待つ (長くなるので background で回す)
until [ "$(gh run view "$RUN_ID" --json status --jq .status)" = "completed" ]; do sleep 60; done
# 2. 失敗・cancel の job だけ再実行する
gh run rerun "$RUN_ID" --failed
# 3. 2 が HTTP 500 で失敗したら、 REST API を直接呼ぶ
gh api -X POST "repos/ayutaz/piper-plus/actions/runs/$RUN_ID/rerun-failed-jobs"
```

再実行のあと、 同じ signature でまた落ちたら flake ではない。 env と判定したら何もしない (runner 側の問題として記録)。 drift と判定したら以下を提案:

- ruff drift → `/bump-deps ruff --target <ver>` 推奨
- ORT drift → `/bump-deps ort --target <ver>` 推奨
- format drift → `pre-commit run --all-files`
- contract drift → 該当 contract gate を pre-commit + CI で再走

test bug は個別 fix なので skill では着手しない、 issue 番号で記録。

## 注意

- **cancelled / skipped は failure ではないが、 緑でもない**: failure rate には入れない。 ただし baseline の検証が黙って skip / cancel されることがある (PR #419) ので、 件数は必ず報告し、 runner=null の cancel は flake として再実行を提案する。
- **matrix は減らさない**: OS × version の組み合わせを減らす提案はしない (網羅性を優先する)。
- **再実行は了承を得てから**: `gh run rerun` / `gh workflow run` を自動では実行しない。 ユーザーの了承を得てから実行する。
- **rate limit**: gh CLI は GH API の 5000/h を共有。 大量 workflow ある repo では `--limit` を保守的に。

## 使用例

```text
# 全 workflow の health check
/watch-ci-patterns

# docker-build に絞って深堀り
/watch-ci-patterns --workflow docker-build.yml --limit 50

# 最近 24h の failure のみ
/watch-ci-patterns --since 24h

# loop で 30 分ごと監視
/loop 30m /watch-ci-patterns --since 24h
```

## 期待効果

- chronic flake (2026-05 監査時の docker-build 45% など) と **本物の drift / test bug を分離**
- failure log の **手作業 `gh run view` 巡回を skill 化**
- drift と判定したら **既存 `/bump-deps` / `/precheck` skill** にバトンを渡す
- `/loop` と組み合わせて **継続的 CI health monitor**
