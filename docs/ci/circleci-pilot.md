# CircleCI Linux pilot

この runbook は、既存の GitHub Actions を置き換えずに CircleCI の Linux
実行を一度だけ比較するためのものです。CircleCI 側は required check ではなく、
明示的に許可した手動 pipeline の opt-in job です。

## 選択した pilot

既存の高 ROI entrypoint は `scripts-tests.yml` です。これは repository の
gate、release check、helper のテストを `tests/scripts` 全体で実行し、Linux では
`scripts/check_orphan_test_files.py` も実行します。

| 項目 | GitHub Actions (正) | CircleCI pilot |
|---|---|---|
| 起動 | PR / `dev`・`main` push | 手動 parameter のみ、default off |
| OS / Python | Ubuntu runner / Python 3.13 | `cimg/python:3.13` |
| install | `scripts/requirements_scripts_tests.txt` | 同じ requirements file |
| test | `pytest tests/scripts -q -o addopts= -p no:cacheprovider` + Linux の orphan gate | 同じ test command + JUnit XML + orphan gate |
| resources | Actions の既存設定 | CircleCI `small` |
| upload | Actions の既存挙動 | test results のみ。artifact、secret、context は無し |
| required status | `ci-required` / `required-gate/all-workflows` | 追加しない |

Local parity benchmark（macOS 上の CPython 3.13 temporary venv）は 1,663 passed、
8 skipped、36.01 秒（wall 36.51 秒）でした。これは Linux 実測ではないため、
CircleCI の実行時間・credit・network/storage 使用量は未確定です。

GHA の早期観測（2026-12-02〜12-08 の 7 UTC 日、集計途中）は Scripts Tests
130 workflow runs、全 gate 系 2,384 / 5,927 runs でした。代表 Linux job は
created→started の queue proxy 87 分 15 秒、started→completed 1 分 45 秒です。
この proxy は runner-ready queue ではなく、workflow/job scheduling を含むため、
CircleCI の queue と直接比較しません。30 日確定値ではなく、pilot の ROI 仮説を
選ぶための early sample として扱います。

## Architecture A–E の比較

### A: 二プロバイダーの workflow responsibilities

GitHub Actions が required gate、matrix、release、publish の正本を担い、CircleCI は
明示 parameter の比較 job だけを担う。**初回 rollout は A+C の staged rollout** とし、
Actions-only を baseline にする。

### B: Linux concentration

CircleCI は Linux x86_64 の `tests/scripts` 1 job に限定する。Windows/macOS と
GPU/ARM/Docker/release は既存 Actions の網羅性を維持し、CircleCI に移さない。

### C: matrix split

Actions の Ubuntu/Windows/macOS matrix と `fail-fast: false` は維持し、CircleCI は
`small` 1 jobだけを opt-in で追加する。matrix を縮小したり required job を置換したりしない。

### D: PR/release split

PR の required contexts、release、publish、auto-merge は Actions のみ。CircleCI は
test results の比較に限り、release credential、context、artifact upload を持たない。

### E: GHA YAML translation preview

CircleCI config は Actions YAML の自動翻訳ではなく、既存の install/test contract を
明示した preview である。翻訳の正確性、status integration、同一 SHA checkout は
Stage 8 の evidence が揃うまで未計画とする。

### 既存 CI との境界

GitHub Actions の required contexts、branch ruleset、release/publish job、
auto-merge 判定には CircleCI を接続しません。CircleCI の legacy status は
GitHub Checks run や required integration の存在を証明しないため、pilot の
成功だけで branch protection を変更してはいけません。

## 実行方法（明示的な pilot trigger のみ）

CircleCI Dashboard の `ayutaz/piper-plus` project で **Trigger pipeline** を
選び、対象 branch と parameter `run_circleci_pilot=true` を指定します。
一度に一 pipeline だけ起動し、schedule・push trigger・API token の repository
保存は行いません。`false`（default）では pilot workflow/job は生成されませんが、
OAuth project の pipeline metadata が作られる可能性はあります。

CLI を使う場合も、認証情報をファイルや環境変数へコピーせず、ユーザーが
明示的に認証したセッションでのみ実行します。local validation は以下です。

```bash
circleci config validate
```

未導入の環境では YAML parser による構文確認だけでは CircleCI の semantic
validation の代替にならないため、trigger 前に Dashboard または公式 CLI の
validation を通してください。

公式参照:

- [CircleCI CLI](https://circleci.com/docs/guides/toolkit/how-to-use-the-circleci-local-cli/)
- [Configuration reference](https://circleci.com/docs/reference/configuration-reference/)
- [Pipeline parameters](https://circleci.com/docs/guides/orchestrate/pipeline-variables/)
- [Resource classes](https://circleci.com/docs/guides/execute/resource-class-overview/)

## 記録する parity / missing evidence

pilot 実行時に次を記録します。

1. commit SHA、workflow/job 名、Python version、resource class
2. test count、skip count、wall time、install time、JUnit result
3. CircleCI credit、network、storage 使用量と実行時刻
4. GitHub Actions 同一 SHA の `scripts-tests` 結果との差分
5. timeout、retry、cache、line-ending、subprocess `python` の環境差

CircleCI の public GET API は exact project の pipeline/workflow/job 結果を
read-only 取得できます。認証情報を保存せずに job の created/started/completed
時刻を記録できますが、Free plan remaining credits と v1 settings は認証なしでは
確認できません。

現時点の未計画項目は、Linux runner の実測、Free plan の残予算確認、
CircleCI GitHub App の Checks integration、Docker image tag の digest parity、
失敗時の再実行 cost です。古いサンプル SHA `4e06c088` で legacy
`ci/circleci: say-hello` status が success になった事実はありますが、
`check-runs` は空であり、required status integration の証拠にはしません。
同一 SHA の比較も、PR の Actions checkout が merge ref になる場合と CircleCI
branch checkout が head ref になる場合があるため、run の SHA だけで checkout
内容の同一性を主張せず、commit と test scope を別々に記録します。

新規 runbook と measurement doc の executable bash blocks を公式 generator で
snapshot に反映した後、GHA-equivalent local parity は `1,663 passed / 8 skipped`
で green になりました。fixture 更新は docs の executable block 増加に伴う同一
scoped change であり、pilot は drift を skip や allowlist で隠していません。

## Shadow verifier（未接続、read-only 準備）

`scripts/check_circleci_shadow.py` は、将来の単一 Linux shadow job を接続する前に
GitHub の PR metadata と CircleCI checkout の同一性を fail-closed で検査する。
この commit では `.circleci/config.yml` の job、webhook、required check、trigger は
変更せず、手動 pipeline も起動しない。

検査に渡す evidence JSON は、認証済みの read-only GitHub API GET で取得した次の値を
含める（token や秘密値は保存しない）。

- `project = ayutaz/piper-plus` と `base_branch = dev`
- `head_repo = ayutaz/piper-plus`（fork PR は対象外で、GHA だけに fallback）
- PR の `head_sha` と `merge_sha`（40 桁の immutable SHA）
- `event = pull_request`

CircleCI 側では checkout 上で `git rev-parse --verify HEAD` を実行した SHA、project、
`CIRCLE_JOB` を渡す（`CIRCLE_SHA1` は pipeline VCS SHA として proof に使わない）。
`merge_sha` と checkout の SHA が完全一致し、job が `circleci-linux-script-pilot` であることを
確認する。missing/malformed evidence、head SHA の checkout、fork、base branch の
不一致はすべて失敗とする。config の single job / small resource / timeout /
`test-results` のみという allowlist は既存 contract test が固定する。

API v2 の `GET /pipeline/{id}/config` から `source` も取得し、maintainer-approved
config の SHA-256 と一致しなければ失敗とする。Legacy OAuth の pipeline object には
`pipeline.config.ref` / `pipeline.config.sha` が無い場合があるため、source hash を
正本の設定 identity とする。

この verifier は caller が提示した evidence の形と SHA equality だけを検査する。
GitHub API の真正性・PR success・required status を自ら証明するものではなく、
既存 Actions gate の代替にもならない。

Stage 8 の実行手順は次の順序に限定する。

1. GitHub API で対象 PR の merge ref と head を read-only 取得し、expected revision を
   trusted context から決める（PR本文やPR由来の任意 JSON は信頼しない）。
2. `GET /pipeline/{id}`、`/workflow`、`/workflow/{id}/job`、`/pipeline/{id}/config`
   を bounded timeout / pagination で取得し、project、revision、source hash、workflow/job
   status を一致検証する。
3. project `gh/ayutaz/piper-plus` の正本 pipeline definition がこの config を読むことを
   Dashboard/公式 CLI で validate する。
4. 1 pipeline、1 allowlisted job、同じ immutable merge SHA だけを手動実行する。
5. GHA の同一 SHA の `tests/scripts` と test count / skip / JUnit / timeout を比較し、
   timeout・cancel・dependency failure・SHA mismatch は失敗扱いにして Actions の
   required 判定へ fallback する。

Read-only API positive control: pipeline UUID
`240c788d-34db-4991-ab09-c32b58dfa003` (`#10`) returned project
`gh/ayutaz/piper-plus`, revision `b77b7cc2`, workflow
`circleci-opt-in-pilot=success`, and job
`circleci-linux-script-pilot=success`. A wrong expected revision or config hash is a
negative control (the positive config source hash was
`1f9474cd2b9eb4a03ca4433b956be3f4f8ab2d43917e53122737e4f01bb3e450`). This branch does not claim that this legacy branch pipeline proves a
PR merge checkout; that requires the separate trusted GitHub PR merge-ref context above.

App integration positive control: pipeline UUID
`1a6dfaa0-6e92-459f-9f05-aba61b0b2049` (`#11`) has no `.vcs` object; its
`trigger_parameters.github_app.commit_sha` and `trigger_parameters.git.checkout_sha`
both identify protected dev `5a83ca2f`. The compiled source hash is
`569ad3daecd57a2b0b07cee30f46614bf25182de7b731fd56ecd684efaf646fd`, workflow
`fe58414b-5b80-4b31-8408-aeb8eeee231b` is `success`, and job #4
`696e1087-4d53-437a-bab7-e862b1934d20` is the successful
`circleci-linux-script-pilot`. Its compiled verifier step carries PR #1154 head
`ba5fba3d`, expected merge `d19c9fb1`, and expected base `5a83ca2f`; the provider
step exited 0. This proves the App/provider evidence path for this run, but does
not make an arbitrary PR-authored log authoritative or imply every future
pipeline has the same merge-ref proof.

The API verifier additionally binds the App result to the public v1.1 job view at the
fixed `gh/ayutaz/piper-plus` endpoint. It requires `build_num` to equal the v2
`job_number`, and the v1.1 `job_id`, `workflow_id`, `job_name`, and `workflow_name`
to equal the v2 job/workflow metadata. It then requires exactly one
`Verify exact GitHub PR merge ref` action with `status=success` and `exit_code=0`.
Because v1.1 does not expose a pipeline UUID, the v2 workflow's `pipeline_id` is the
pipeline-to-workflow link. This public read is an additional result check, not API
authentication; the expected PR metadata and approved config digest still require an
independent trusted GitHub/maintainer context.

これは現時点の operational plan であり、CircleCI の status を required にしたり、
PR 全体へ自動 trigger を広げたり、fork を秘密付きで実行したりする許可ではない。

## Phase 1 cutover policy simulation (local only)

`scripts/decide_circleci_cutover.py` models the future provider decision without
starting a pipeline or changing a status. It is default-off. Even when enabled,
CircleCI is selected only for a fresh successful App result whose project,
`dev` base, PR number, head SHA, and merge SHA exactly match the trusted GitHub
context, with a complete JUnit scope and zero failures. Missing, pending,
failed, cancelled, stale, malformed, fork, or identity-mismatched evidence
always selects the existing GitHub Linux `scripts-tests` fallback.

The simulator's 900-second freshness default is a demonstration parameter, not
a production SLA. GitHub queue time can exceed that window; a future trusted
gate must use a measured, administrator-approved horizon for the exact
repository/base/head/merge tuple and still reject stale or superseded results.

The next production hook belongs in the existing Required Status Check Gate
evaluation path, after an administrator-controlled exact allowlist token has
enrolled one same-repository PR (number + head/base/merge SHAs + verified
CircleCI fingerprint). It must evaluate before allocating the existing Linux
runner: a verified CircleCI result can satisfy that one allowlisted lane, while
clearing enrollment or any non-success result restores the native GitHub lane.
The hook must not add a second Linux job, accept arbitrary PR parameters,
disable the matrix, or treat enrollment alone as success. This branch does not
wire that hook or alter required checks.

## Trusted receipt adapter (not wired)

`scripts/build_circleci_receipt.py` is a thin adapter for a future trusted
cutover. It reuses `scripts/verify_circleci_shadow_api.py` for the fixed
CircleCI App v2 pipeline/config/workflow/job and v1.1 provider-step checks, then
reads the v2 per-job test-results endpoint with bounded pagination. A receipt
requires a non-empty result scope, at least one passing test, and zero failure
or unknown results; malformed pages, API errors, incomplete pagination, and
provider mismatches never become success.

The GitHub tuple must be parsed from an official authenticated PR API response:
same repository, open PR, protected `dev` base, and exact base/head/merge SHAs.
The adapter has no success-JSON CLI, credentials, storage, trigger, or required
status wiring. The recorded CircleCI #11 probe found 1,716 results (1,709
passed, 7 skipped) and a successful provider step, but current GitHub PR #1154
is already merged/closed; the adapter rejects that historical replay and does
not treat it as a current receipt.

## Protected selector adapter (inactive)

`docs/spec/circleci-cutover-selector.toml` is the repository-controlled
enrollment record for the future cutover. It is deliberately `enabled = false`
and has no PR, SHA, or provider IDs. When an administrator changes it on the
protected `dev` revision, every field must name one open same-repository PR and
one immutable CircleCI pipeline/workflow/job tuple. `scripts/admit_circleci_cutover.py`
accepts only the typed `CircleCIReceipt` produced by the API adapter; it does
not accept caller-supplied success JSON. An exact match delegates to the
existing policy, while a disabled, missing, stale, malformed, forked, or
mismatched record selects the existing GitHub Linux fallback. An authenticated
CircleCI failure remains a block and is never translated into success.

This commit intentionally does not add a workflow trigger or place the adapter
in the required gate. The existing protected `workflow_run` gate now performs
one optional read-only diagnostic after checkout when the administrator-set
repository variable `CIRCLECI_CUTOVER_DIAGNOSTIC=true` is present: it reads
the selector from the default-branch revision and compares its enrolled head
to the completed workflow head. The variable is absent by default, the step is
`continue-on-error`, and an exact match still reports GitHub fallback because
no typed provider receipt is available at that point. The aggregate verdict
and all existing required checks are unchanged. When enabled for debugging,
the diagnostic reuses the already allocated gate runner and adds no token
scope, provider call, or runner/job stop.

A production hook must still read this selector before allocating the Linux
Scripts Tests runner, recheck the fresh provider receipt, and preserve the
native GitHub job for every other PR. The current GitHub workflow is loaded
from the PR revision, so wiring a job-level skip there before an
administrator-controlled protected-config boundary would let untrusted PR
code influence admission. That trust-boundary decision, plus how the required
status consumes a provider result, is the remaining production dependency;
the adapter, gate diagnostic, and executable tests make the fallback and
exact-tuple behavior reviewable without changing live CI.

## Optional PR merge-ref foundation (not enabled)

The repository also contains a default-off `circleci-pr-merge-ref-pilot` shape for
a future GitHub-App-backed run. It is separate from the measured pilot and has
not been triggered. The job must start from protected `dev` config, with
CircleCI's `pipeline.config.ref` and `pipeline.config.sha` proving which config
was loaded. Legacy OAuth runs do not expose that provenance and the verifier
rejects them; a caller-provided JSON payload or SHA is not evidence.

For a same-repository PR only, the verifier fetches the PR from GitHub, checks the
full base/head/merge SHAs, rejects forks and non-`dev` bases, verifies merge
parents/tree, then fetches `refs/pull/<N>/merge` and compares its resolved
commit/tree before checkout. A missing ref, conflict, API error, or mismatch
fails closed. No GitHub token, context, required status, webhook, release, or
automatic run is added by this foundation.

## Fail-closed / rollback / Stage 8

- install は 2 分、dependency install は 12 分、test は 15 分の `timeout` を持つ。
- `no_output_timeout` も設定し、無出力ハングを許容しない。
- timeout、依存解決失敗、test failure、予算超過、secret/context 要求があれば
  その時点で pilot を停止し、Actions の判定は変更しない。
- rollback は `.circleci/config.yml` の pilot commit を revert するだけでよい。
  `.github/workflows`、ruleset、branch protection、release job は触らない。
- Stage 8 は、承認後の単一実行結果をこの表に追記し、A 案（Actions のみ）との
  parity と運用費をレビューする段階とする。成功しても required 化、全 PR
  mirror、schedule、auto-merge は自動では行わない。

## Skills / entrypoints

CircleCI の状態を GitHub Actions の状態と混同しないよう、次の entrypoint は
この runbook を参照します。

- `.claude/skills/create-pr/SKILL.md`: PR の required CI は Actions のまま、
  CircleCI pilot はユーザー明示時のみ
- `.claude/skills/watch-pr/SKILL.md`: `gh pr checks` に CircleCI が無いことを
  warning とし、CircleCI 起動や approve/reply は自動化しない
- `.claude/skills/watch-ci-patterns/SKILL.md`: CircleCI は opt-in 実測を別集計し、
  GitHub failure rate に混ぜない
- `.claude/skills/precheck/SKILL.md` / `check-pr-ready`: local parity と pilot
  の違いを明記し、pilot を green の前提にしない
