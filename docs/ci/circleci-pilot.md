# CircleCI の PR offload と Linux pilot

CircleCI の使い方は 2 つあります。**PR offload** は、同じリポジトリから `dev` への PR で、対応表 (`.circleci/offload.toml`) に載った Linux の job を、GitHub Actions の代わりに CircleCI で自動で回す仕組みです (下の [PR offload](#pr-offload) 節)。
**手動 pilot** は、Actions を置き換えずに CircleCI の Linux 実行を一度だけ比較する、明示的に許可した手動 pipeline の opt-in job で、「選択した pilot」から「Optional PR merge-ref foundation」までの節が扱います。
2 つは別の仕組みです。手動 pilot の制約 (手動 trigger のみ・required に使わない・merge SHA の allowlist) は、PR offload には当てはまりません。

## 選択した pilot

既存の高 ROI entrypoint は `scripts-tests.yml` です。これは repository の
gate、release check、helper のテストを `tests/scripts` 全体で実行し、Linux では
`scripts/check_orphan_test_files.py` も実行します。

| 項目 | GitHub Actions (正) | CircleCI pilot |
|---|---|---|
| 起動 | PR / `dev`・`main` push | 手動 parameter のみ、default off |
| OS / Python | Ubuntu runner / Python 3.13 | `cimg/python:3.13` |
| install | `scripts/requirements_scripts_tests.txt` | 同じ requirements file |
| test | `pytest tests/scripts -q -o addopts= -p no:cacheprovider -n logical --dist loadfile` (pytest-xdist で論理 CPU 数の worker、ファイル単位に配る) + Linux の orphan gate | xdist を付けない同じ test command (`small` は 1 vCPU) + JUnit XML + orphan gate |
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

手動 pilot は、GitHub Actions の required contexts、branch ruleset、release/publish job、auto-merge 判定に接続しません。
PR offload も required contexts と ruleset は変えません。required gate (`required-gate/all-workflows`) が、対応表の job について CircleCI の commit status を読むだけです。
release/publish、`dev`・`main` への push、fork の PR は Actions だけで回ります。CircleCI の legacy status は GitHub Checks run の存在を証明しないため、
手動 pilot の成功だけで branch protection を変更してはいけません。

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

## Production の単一 Linux 軸置換（明示 opt-in、Draft）

repository variable `CIRCLECI_TRUSTED_MERGE_SHAS` は、保守担当が**成功を確認した
exact merge SHA**だけを登録する allowlist である。既定は未設定（空）で、そのときは
Ubuntu 軸を外さない。variable・secret・ruleset の変更は、管理者が settings で手作業で
行う。この文書の手順とスクリプトは、それらを書き換えない。

### allowlist の書式

- 値は 40 桁の小文字 SHA を `,` だけでつなぐ（通常は 1 件）。例: `<sha>`、`<sha1>,<sha2>`。
- 空白・タブ・改行、空の要素（先頭や末尾の `,`、`,,`）、大文字は使えない。
- 理由: matrix の判定は
  `contains(format(',{0},', vars.CIRCLECI_TRUSTED_MERGE_SHAS), format(',{0},', github.sha))`
  の部分一致で、`,` で挟まれた SHA しか見つけない。たとえば `<sha1>, <sha2>` と書くと、
  `<sha2>` は matrix にとって未登録のままになる。
- `scripts/check_circleci_required_route.py` も同じ書式だけを受け付ける。外れた値は
  malformed として `required-gate/all-workflows` を失敗にする（native の Ubuntu が
  成功していても失敗にする）。登録が黙って効かないまま通ることは無い。
- 両者が同じ規則で読むことは、`tests/scripts/test_check_circleci_required_route.py`
  が matrix の式を写したモデルと突き合わせて固定する。

### matrix と required gate の判定

`pull_request` の同一リポジトリ + base `dev` で、`github.sha` がその allowlist に
完全一致した場合だけ `Scripts Tests` の Ubuntu 軸を matrix から外す。Windows/macOS、
fork、push、allowlist 未登録または SHA 不一致は従来の3軸をそのまま実行する。
ただし macOS は matrix ではなく別の job (`scripts-tests-macos`) で、PR ではシェルの
入力 (`*.sh`、`.claude/hooks` など) が変わったときだけ回り、それ以外は job の `if:` で
skipped になる (docs/ci/pr-vs-dev-matrix.md)。
matrix の判定はイベント値と repository variable だけを使い、PR本文やPR checkoutの
設定は信頼しない。

既存の `Required Status Check Gate` は、protected `dev` から取得した設定の hash、
GitHub API の現在の open same-repository PR (base/head/merge)、CircleCI の固定
project の App pipeline/workflow/job、成功した merge-ref step、JUnit test-result
を独立に照合する。allowlist 登録時に Ubuntu job が absent/skipped なのに receipt
が無い、古い、別SHA、失敗、fork、設定hash不一致なら `required-gate/all-workflows`
を成功にしない。Windows/macOS の job (`tests/scripts (windows-latest)` /
`(macos-latest)`) は、成功か、workflow の `if:` で skipped なら通し、存在しない・失敗・
cancelled なら成功にしない (`_scripts_tests_state`)。allowlist が空なら route は `not_enrolled` で既存 GHA gate のみを
通し、追加のGHA runnerを待たない。

receipt の受理期限は6時間のbounded windowとする（SHA自体はimmutable）。期限切れや
API欠落は成功ではなく失敗診断になる。この仕組みは、CircleCI pipeline の自動 trigger、
GitHub job の停止、required 設定の変更、publish、merge を行わない。

### 運用手順

前提として、Free plan の容量（残り credit）と CircleCI GitHub App の権限を、管理者が
別に確かめておく。確かめていなければ、pipeline を trigger せず、allowlist にも登録しない。
読むだけの GitHub / CircleCI の GET は、いつ行ってもよい。

1. 対象 PR の tuple を読み、記録する。
   - PR が同一リポジトリ・open・draft でない・base `dev` であること。
   - 現在の `refs/heads/dev`、PR head、`refs/pull/<N>/merge` の SHA。
   - merge commit の親が、順に `[dev の SHA, PR head の SHA]` であること。
   - PR 本文や PR の checkout にある workflow / config を、信頼の根拠にしない。
2. 管理者が、その tuple（PR 番号・base・head・merge）を parameter に入れて、
   `circleci-pr-merge-ref-pilot` の pipeline を 1 回だけ trigger する。fork や任意の
   branch からは trigger しない。認証情報を PR のコードに置かない。
3. protected `dev` の checkout（`HEAD` が今の dev）のリポジトリ root で preflight を実行する。

   ```bash
   python -m scripts.preflight_circleci_enrollment \
     --repo-root "$PWD" \
     --head-sha "$PR_HEAD_SHA" \
     --pipeline-id "$CIRCLECI_PIPELINE_ID"
   ```

   preflight は次の 2 軸を両方照合し、`awaiting` / `blocked` / `verified` のどれかを出す。
   片方の軸だけでは足りない。`GITHUB_TOKEN` は環境から読み、表示も保存もしない。
   - GitHub の canonical tuple: 上の 1. の値を、live の ref と merge commit の親から
     読み直したもの。PR payload の古い `base.sha` だけでは判定しない。
   - CircleCI の receipt: project・workflow・job・pipeline・config の source hash・
     checkout した merge SHA・PR 番号・JUnit の結果。JUnit は空でなく、1 件以上の成功と
     0 件の失敗が要る。呼ぶ側が渡す JSON は receipt として受け付けない。
4. `verified` のときだけ、管理者はその merge SHA を allowlist に登録してよい（書式は上記）。
   `awaiting` / `blocked` なら登録しない。
5. 登録の後、PR の tuple と required gate の結果を読み直す。tuple が動いていたら、
   下の「中止と撤回」に従う。

### 中止・再実行・撤回の制約

- dev・PR head・merge ref のどれかが動いたら、その時点で中止する。その receipt と
  preflight の結果は捨て、新しい tuple に使い回さない。dev が動くたびに merge SHA は
  変わるので、登録した SHA はすぐ古くなる。
- PR に新しい commit が積まれると merge SHA が変わり、allowlist と一致しなくなる。
  そのため、次の Scripts Tests の run は Ubuntu を含む。古い SHA は allowlist から消す。
- 登録の後に、既にある Scripts Tests の run を再実行しても、Ubuntu が外れるとは限らない。
  変数を変えた後の full re-run が新しい `vars` を読むかは、確かめていない。部分的な
  re-run では、元の run に無かった Ubuntu の job は作られない。
- 撤回は、allowlist から SHA を消すことで行う。ただし、消すだけでは新しい Ubuntu の run
  は作られず、自動で fallback する保証も無い。Ubuntu を含む Scripts Tests の run が
  改めて走ったこと（新しい push など）と、required gate が native の結果で判定している
  ことを確かめる。CircleCI の workflow 定義と ruleset は変えない。関係のない workflow
  を cancel・再実行しない。

### 既知の制約（merge SHA、Issue #1226）

確かめたこと:

- allowlist は PR の merge SHA で照合する。matrix は run の `github.sha` を、route は
  `_current_pr` が読む現在の merge ref を使う。
- dev が動くと merge SHA はすぐ変わる。dev の first-parent のコミットは
  2026-12-08〜12-14 に 1 日 0〜22 件あった。登録した SHA は短時間で古くなる。
- 区切り文字の解釈が matrix（`,` の部分一致）と route（空白でも分割）で食い違って
  いた。上の「allowlist の書式」の 1 つの規則にそろえ、テストで固定した。

確かめていないこと:

- GitHub の re-run が、元の run の `github.sha` のまま、更新後の `vars` を読むか。
  元の run の後に dev が動くと、登録する SHA（現在の merge ref）と re-run の
  `github.sha` がずれると推測する。
- 同じ merge SHA で GitHub Actions と CircleCI の `tests/scripts` を比べた記録は、
  まだ無い。PR #1198 の [run 48999988697](https://github.com/ayutaz/piper-plus/actions/runs/48999988697)
  （merge commit `5d793c5f`、2,032 passed / 10 skipped）は native の baseline で、
  same-SHA の CircleCI 比較ではない。比べるときは、queue・end-to-end・test 数・
  skip の理由を、同じ merge SHA で両方について記録する。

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

これは手動 pilot の operational plan であり、この verifier を根拠に CircleCI の status を
required にしたり、fork を秘密付きで実行したりする許可ではない。PR ごとの自動 trigger は、
この verifier とは別の根拠で [PR offload](#pr-offload) として入れた。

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
- この節は手動 pilot の rollback である。PR offload の止め方は下の
  [PR offload](#pr-offload) の「止める」に書く。

## PR offload

同じリポジトリから `dev` への PR で、対応表 `.circleci/offload.toml` に載った Linux の
job を、GitHub Actions の代わりに CircleCI で回す。CircleCI は PR ごとに自動で起動する
(GitHub App pipeline の trigger。`/create-pr` などの skill が起動するのではない)。
Actions の required gate (`required-gate/all-workflows`) が正本である点は変わらず、
gate が対応表の job について CircleCI の結果も読む。

### なぜ Linux だけを分けるか

- GitHub Free の同時実行は全体 20 本・macOS 5 本で、アカウント (`ayutaz`) の全リポジトリで
  共有している。PR が 12 本並ぶと、Linux の job が 1 時間以上待つ。
- CircleCI の公開リポジトリ向けの Free は、Linux / Docker / Arm が月 400,000 credit まで無料で、
  同時 30 本まで動く。macOS は同時 1 本・月約 150 分、Windows は月約 750 分しかないので、
  分担先は Linux に限る。
- 手動 pilot の実測では、CircleCI の起動待ちは 2〜4 秒、`tests/scripts` は `small` で約 2.5 分・
  13〜14 credit だった。

### 仕組み

| 部品 | 役割 |
|---|---|
| `.circleci/pr-offload.yml` | GitHub App pipeline が読む config。trigger は「PR opened or pushed to, default branch and tag pushes」。workflow `pr-offload` は `pipeline.event.name == "pull_request"` のときだけ動く (同じ trigger で起動する `dev` への push の pipeline では job を作らない)。各 job は head に `origin/dev` を merge してから検査し、Actions が checkout する merge ref (`refs/pull/<N>/merge`) と同じ中身を見る。結果は commit status `ci/circleci: <job>` として PR の head に付く |
| `.circleci/offload.toml` | CircleCI の job と、それが置き換える Actions の job (workflow 名 `workflow` / PR の run での job 表示名 `gha_job`) の対応表。載っている job だけが offload の対象。1 つの CircleCI job が複数の Actions job を置き換える **bundle** は、同じ `circleci_job` の entry を並べ、各 entry に job id `job` と、matrix の job なら leg の値 `matrix` を書く (`workflow` / `gha_job` の組は 1 回だけ) |
| repo 変数 `CIRCLECI_PR_OFFLOAD` | `false` でないとき (未設定を含む)、対応表に載った Actions の job は、同じリポジトリから `dev` への PR で外れる (例: `scripts-tests.yml` の matrix)。fork の PR、`dev`・`main` への push では外れない |
| `scripts/check_circleci_offload.py` | required gate の中で、対応表の job ごとに「Actions の job が success」か「CircleCI の status が success」のどちらかを求める |
| `scripts/run_offload_bundle.py` | bundle の CircleCI job が呼ぶ。対応表から自分の `circleci_job` の entry (`job` を持つもの) を読み、PR の変更ファイル (fork 点から head まで) で `scripts/ci_job_matrix.py` の `expand()` を offload を off にして評価し、Actions がこの PR で回す job だけを選ぶ (workflow の paths、dorny/paths-filter の outputs、job の `if:` が反映される。`.circleci/` か runner が変わったら全部)。選んだ job を同じ container で workflow の `needs` の順に 1 つずつ `run_workflow_job_steps.py` で回す。前の job の `outputs` と結果は後の job の `needs.<id>` に渡し (bundle に無い dorny/paths-filter の job は変更ファイルから outputs を作る)、job の `if:` は Actions の規則 (status 関数が無ければ `success()`) で判定し、upload-artifact したものは同じ container の download-artifact で受け取れる。Actions の job は毎回新しい runner で始まるので、2 つ目以降の job の前に `git checkout -- .` と `git clean -ffdqx` で戻し (ignored のファイルも消す。CircleCI の cache の `src/rust/target` だけ残す、`KEEP_IGNORED`)、毎回の job の前に RUNNER_TEMP (`/tmp/run-steps/tmp`) を `ort-cache`・`openjtalk`・`nltk_data` 以外空にし (`KEEP_TEMP`)、`--clean-tmp /tmp` で前の job が `/tmp` に作ったもの (`/tmp/parity` など) を消す。bundle の save_cache が workspace か RUNNER_TEMP に持つ path は `KEEP_IGNORED` / `KEEP_TEMP` に載せる (`tests/scripts/test_circleci_offload_contract.py` が照合する)。`--select-only` は選ぶだけで、1 件も無ければ exit 3 (CircleCI の job はそこで緑で止まる)。1 つでも失敗すれば exit 1 |
| `scripts/run_workflow_job_steps.py` | Actions の job の step を workflow から読み、Actions と同じ規則 (`if:`、`env:`、`$GITHUB_OUTPUT` などの受け渡し、shell (`bash -e {0}` のような指定も)、`defaults.run`、`timeout-minutes`、`hashFiles()`) で実行する。matrix の job は `--matrix KEY=VALUE` で 1 本を選び (offload を off にしたときに PR が回す leg の中から。無ければ失敗)、reusable workflow を呼ぶ job は `with:` を型どおりに評価して callee の job を回す。ローカルの composite action (`./.github/actions/...`) は step ごとに `inputs` / `outputs` 付きで回す。CircleCI の `lint-gates`・`multilingual-tts-ubuntu`・`go-unit-test-ubuntu`・`go-openjtalk` がこれで回るので、step を写さず、workflow に足した step は CircleCI でも回る。action は代わりの実装がある分だけ (markdownlint-cli2・gitleaks・lychee・Go・.NET SDK・uv のバイナリ、setup-python は job ごとに RUNNER_TEMP に pip 入りの uv の venv を作って PATH の先頭に置き (`pip`・`pip3`・`python`・`python3`)、`UV_PYTHON` をその python にする (`uv pip install --system` がそこに入れる。uv は `--system` で venv を飛ばすため)。Actions と同じく base の Python (`sys.base_prefix`) の `pythonLocation`・`Python_ROOT_DIR`・`Python2_ROOT_DIR`・`Python3_ROOT_DIR`・`PKG_CONFIG_PATH`・`LD_LIBRARY_PATH` (`libpythonX.Y.so` のあるディレクトリを先頭に。sysconfig の `LIBDIR`、`LIBDIR/MULTIARCH` (Debian の system Python)、`<base>/lib` の順に探す) も入れ、見つからなければ Actions と同じく失敗させずに `::warning::` を出す、checkout・upload-artifact、`actions/cache` は path が全部あれば hit (CircleCI の `restore_cache` が置いたもの)・save はしない、PR へのコメントと Codecov は skip、`dorny/test-reporter` の dotnet-trx は JUnit XML にして CircleCI の test results へ、setup-node は nodejs.org の tarball を `SHASUMS256.txt` で照合して入れる、download-artifact は同じ CircleCI job の前の job が upload-artifact で置いたものを copy、dtolnay/rust-toolchain は rustup で toolchain・component・target を入れて `rustup default`、Swatinem/rust-cache は何もしない (CircleCI の `save_cache` が target を持つ)、taiki-e/install-action は action 自身の manifest (その ref の版・URL・sha256) の prebuilt を入れ、無ければ `cargo install --locked`、golangci-lint-action は release の binary を checksum で照合して `golangci-lint run`、dorny/paths-filter は fork 点から head までの変更ファイルに filter を当てて outputs を作る)。`--cpus N` は N を返す `nproc` を PATH の先頭に置く。step の環境から CircleCI の `BASH_ENV` を外す (runner の起動時に読み済みで、bash の step ごとに読み直すと CircleCI の pip の無い Python が PATH の先頭に戻る)。代わりの無い action と、token・`secrets.*`・PR の label / 番号を読む `run:` step は、CircleCI の job を失敗させる (`tests/scripts/test_run_workflow_job_steps.py` が PR の時点で検出する)。例外は `github.token` を `GITHUB_TOKEN` / `GH_TOKEN` の env に渡すだけの値で、空で回す (ort-cache の Download step。使い道は android の fallback だけ) |
| `scripts/report_circleci_usage.py` | 公開 API (token 不要) から、期間の job ごとの回数・分・credit・月換算を表にする ([月の使用量の確かめ方](#月の使用量の確かめ方)) |
| `.github/workflows/required_status_check_gate.yml` | `workflow_run` に加えて `status` イベント (context が `ci/circleci: <job>` の形で、state が pending でないもの) でも起動し、CircleCI の結果が届いたときに判定し直す。offload の検査結果は `--circleci-offload-report` で集計に入る。対応表と検査スクリプトは protected `dev` から読む |
| `scripts/check_circleci_required_route.py` | 手動 pilot の経路 (merge SHA の allowlist `CIRCLECI_TRUSTED_MERGE_SHAS`)。対応表に Ubuntu 軸があり allowlist が空なら、Ubuntu の job が無いことを失敗にせず offload の検査に任せる |

テスト: `tests/scripts/test_check_circleci_offload.py` (判定)、
`tests/scripts/test_circleci_offload_contract.py` (対応表の両側の job が実在し、名前が一致すること。名前は `scripts/ci_job_matrix.py` で offload を off にした PR の job 一覧 (matrix を展開し、reusable workflow は `<caller> / <callee>`) と照らし、offload を on にしたとき対応表の job だけが消えることも確かめる)、
`tests/scripts/test_run_workflow_job_steps.py` (step の runner と、offload した job の step がすべて CircleCI で回せること)、
`tests/scripts/test_run_offload_bundle.py` (bundle の選び方・`needs` の順と outputs・artifact の受け渡し・job 間の掃除と、対応表の bundle の全 entry が解決でき plan に回せない step が無いこと)、
`tests/scripts/test_circleci_offload_needs.py` (job ごと offload した job を `needs` に持つ、Actions に残る job が skipped で黙って止まらないこと)、
`tests/scripts/test_report_circleci_usage.py` (使用量の集計)、
`tests/scripts/test_check_circleci_required_route.py`、
`tests/scripts/test_required_gate_workflow_contract.py`。

### 判定 (fail-closed)

対応表の job ごとに、上から順に当てはめる。

| 状態 | 判定 |
|---|---|
| その commit に、対応表の workflow の `pull_request` の run が無い (paths に当たらず起動しなかった) | ok (CircleCI の status が failure / error なら failure) |
| Actions の job が実行中 | pending |
| Actions の job が success | ok |
| Actions の job が失敗・cancelled など | ok (その workflow 自身の結論が集計で gate を落とす) |
| Actions の job が無く、CircleCI の status が success | ok |
| Actions の job が無く、CircleCI の status が無い・pending | pending |
| Actions の job が無く、CircleCI の status が failure / error | failure |

bundle の entry は、どれも同じ status `ci/circleci: <bundle>` を見る。bundle は PR が回す job だけを実行し、1 つでも失敗すれば status が failure になるので、entry ごとの判定でも bundle 全体でも同じ結論になる。

判断は repo 変数ではなく、実際に走った結果で行う。PR が開いている途中で変数を切り替えても、
Actions でも CircleCI でも走っていない job は pending のまま残り、緑にはならない。
ただし workflow 自体が起動しなかった (run が無い) job は要らない。GitHub は 1 つの event の run を一度に作るので、
run が無いのは paths に当たらなかったときで、CircleCI も同じ paths で緑で止まる。これが無いと、対応表に
job が加わる前に開いた PR (CircleCI の config にその job が無い) が、gate で止まったままになる (#1438 の後に起きた)。
`pull_request` の run が無い commit と fork の PR は、この検査の対象外 (ok) とする。fork の PR では
GitHub App pipeline が起動せず (CircleCI の仕様)、workflow も job を外さないので、今までどおり
Actions だけで回り、集計がその job を見る。

### 信頼の水準

以前の文書は「CircleCI は自動起動しない・required に使わない・PR 側の config を信頼しない」と
していた。PR offload では、同じリポジトリの PR に限って自動起動にし、その status を required gate
の判定に使う。同じリポジトリの PR では、Actions の PR workflow もそもそも PR 側の定義で動くので、
CircleCI が PR 側の `.circleci/pr-offload.yml` で動いても信頼の水準は変わらない、と判断した。
fork の PR は CircleCI が起動しないので Actions に残る。CircleCI の job は secret・context・
artifact の upload を持たない。

対応表と検査スクリプトは gate が `dev` から読むので、PR は自分の判定を書き換えられない。
その代わり、対応表に job を足す PR 自身は、`dev` の (足す前の) 対応表で判定される。足す PR では、
足した job の `ci/circleci: <job>` が success になっていることを目で確かめてから merge する。

### 有効にする (管理者が 1 回だけ)

1. CircleCI の `ayutaz/piper-plus` project で Project Settings → Project Setup → **Add Pipeline**
   を選び、GitHub App の pipeline を作る。config file path は `.circleci/pr-offload.yml`。
2. その pipeline に GitHub trigger「PR opened or pushed to, default branch and tag pushes」を足す。
3. repo 変数 `CIRCLECI_PR_OFFLOAD` は設定しない (未設定なら有効)。止めるときだけ `false` にする。

1・2 は画面の代わりに、CircleCI CLI の `circleci api` (認証済みのセッション) で API を呼んでも作れる。
`POST api/v2/projects/<project_id>/pipeline-definitions` で GitHub App の pipeline 定義
(config file path `.circleci/pr-offload.yml`) を作り、
`POST api/v2/projects/<project_id>/pipeline-definitions/<id>/triggers` で trigger を足す。
trigger の `event_preset` は `only-build-prs` で、画面の「PR opened or pushed to, default branch and
tag pushes」に当たる。認証情報はファイルやリポジトリに保存しない。

現在の状態 (2026-12-25): 1・2 は API で済んでいる (pipeline 定義 `pr-offload`、config
`.circleci/pr-offload.yml`、trigger の `event_preset` は `only-build-prs`)。PR offload を入れる PR
自身は、まだ dev の (古い) required gate で判定されるので、その PR を通すあいだだけ repo 変数
`CIRCLECI_PR_OFFLOAD` を `false` にしておき、マージ後に変数を消す。消した時点で、以後の PR の run
から offload が効く。

順番は 1・2 を先にする。trigger が無いまま offload を有効にすると、Actions の job は外れ、
CircleCI の status も来ないので、gate は pending のまま止まる (緑にはならない)。
有効にした後、同じリポジトリの PR で、`ci/circleci: <job>` の status が付くこと、
対応表の Actions の job (例: `tests/scripts (ubuntu-latest)`) が run に無いこと、
`required-gate/all-workflows` が CircleCI の結果を受けて success になることを確かめる。

### 止める

- repo 変数 `CIRCLECI_PR_OFFLOAD` を `false` にする (未設定や `false` 以外の値は有効の扱い)。以後に始まる PR の run は、
  対応表の job も Actions で回す。CircleCI の pipeline が走り続けても、Actions の job の success で
  gate は通る。credit を使わないようにするには、CircleCI 側の trigger も外す。
- 既に開いている PR で CircleCI の status が来ない (CircleCI の障害、credit 切れ、trigger の設定漏れ)
  ときは、変数を外したあと、新しい commit を push するか、Actions の run を全部再実行する。
  部分的な再実行では、元の run に無かった job は作られない。全部の再実行が新しい変数を読むかは
  確かめていないので、確実なのは新しい commit の push である。

### 対応表に job を足す

- 足すのは Linux の job だけにする (macOS / Windows は CircleCI の無料枠が小さい)。
- `.circleci/pr-offload.yml` に job を足し、workflow `pr-offload` に並べる。Actions の job と同じ
  依存の一覧・同じコマンドを使い、`checkout-merged-with-dev` で `dev` と merge してから検査する。
  pull request の pipeline 値は step で読まない (`dev` への push の pipeline で値が無く、失敗する)。
- `.circleci/offload.toml` に `[[job]]` を足す。`workflow` は Actions の workflow の `name:`、
  `gha_job` は PR の run での job の表示名 (matrix なら展開後の名前)。
- Actions の側で、同じリポジトリから `dev` への PR かつ `vars.CIRCLECI_PR_OFFLOAD != 'false'` のとき
  だけ、その job を外す。fork の PR と push では外さない。
- `tests/scripts/test_circleci_offload_contract.py` が、両側の job の実在と名前の一致を検査する。
  名前がずれると、同じリポジトリの PR は全部 pending のままになる。
- 短い job は bundle にまとめる。`.circleci/offload.toml` に同じ `circleci_job` の entry を足し、`job` (job id) と、matrix の job なら `matrix` (leg の値) を書く。CircleCI 側は既存の bundle job (`bundle-python` など) なら何も足さなくてよい (`scripts/run_offload_bundle.py` が対応表から読む)。新しい bundle は `bundle-select` → `bundle-prepare` → `run-bundle` の command で書く。artifact を後の job が download する workflow は、渡し先の job も同じ bundle に入れる (`bundle-cross-runtime`)。job ごと外した job を Actions に残る job が `needs` に持つと、その job は skipped になって黙って回らなくなるので、残る job の `if:` を `!cancelled() && !contains(needs.*.result, 'failure')` の形にする (`tests/scripts/test_circleci_offload_needs.py` が検出する)。
- step の多い job は、step を写さずに `scripts/run_workflow_job_steps.py` で workflow から読んで回す
  (`lint-gates`)。GitHub の token や PR の label を読む step は、Actions に残す job に分ける
  (`lint-gates.yml` の `lint-github`)。
- matrix の job は `run-workflow-job` の `args` に `--matrix KEY=VALUE` を書き、Actions 側では
  その leg を外す。`include` の entry が付く matrix (`csharp-ci.yml` など) は、軸から leg を外しても
  その leg の `include` が新しい leg として足し戻されるので、`include` も同じ条件で外す
  (`go-ci.yml` の `build` の書き方)。PR で 1 本しか残らない matrix は job の `if:` で外す
  (空の matrix は GitHub がエラーにする)。
- reusable workflow を呼ぶ job の表示名は `<caller の名前> (<matrix>) / <callee の job 名>` になる
  (`Build and test multilingual TTS (ubuntu-latest) / Build on ubuntu-latest`)。
- CircleCI の Docker の job では `nproc` が host の CPU 数を返すので、`-j$(nproc)` は使わず、
  resource class の vCPU 数で固定する (`cpp-abi-check` は medium で `-j2`、runner で回す job は
  `--cpus` に small = 1 / medium = 2 / large = 4)。pytest-xdist も `-n auto` / `logical` を使わず
  数で固定する (`scripts-tests-ubuntu` は medium で `-n 2`)。
- path の検査 (`stop-unless-workflow-paths`) に当たらず止まる job も、CircleCI は 1 分に切り上げて
  数える (small 5・medium 10・large 20 credit)。PR の push ごとに全部の job が起動するので、
  足す job の数だけこの分が増える。

### 移した job と、CircleCI 側での違い

| CircleCI の job | Actions の job (workflow) | CircleCI 側での違い |
|---|---|---|
| `scripts-tests-ubuntu` | `tests/scripts (ubuntu-latest)` (Scripts Tests) | medium で `-n 2 --dist loadfile` (Actions は 4 vCPU で `-n logical`) |
| `rust-tests-ubuntu` | `tests (ubuntu-24.04)` (rust-tests) | 無し (toolchain は同じ rolling stable) |
| `lint-gates` | `Lint and gates` (Lint and gates の `lint`) | step は `run_workflow_job_steps.py` が workflow から読む。markdownlint-cli2-action は同梱の markdownlint-cli2 (v25.1.0 は 0.24.2)、gitleaks-action は既定の gitleaks (v3.0.0 は 8.24.3) をバイナリで回し、PR の commit は「fork 点から head まで」で選ぶ (action は API で PR の最初の commit を引く)。lychee は `lycheeVersion` のバイナリで同じ引数・`.lychee.toml` を使うが、GitHub の token が無いので github.com への link は rate limit に当たりやすい (外部 link を見るのは PR で変えた Markdown だけ)。lychee の cache は使わない。PR へのコメント (public-abi-snapshot の sticky、cli-help の drift) は付かず、内容は log と artifact に残る。token や label が要る action-sha-drift・dependency-review・migration-guide-lint は `lint-github` (Actions) に分けた |
| `multilingual-tts-ubuntu` | `Build and test multilingual TTS (ubuntu-latest) / Build on ubuntu-latest` (Test Multilingual TTS → `build-piper.yml`) | step は runner が `build-piper.yml` から読み、`test-multilingual-tts.yml` の `with:` (PR では `include-tests: false`、`e2e: multilingual`) で回す。build は `--cpus 2` で `make -j2`。`/usr/lib/ccache` を PATH の先頭に置き、ccache を `restore_cache` / `save_cache` で持つ (key は ISO 週と `CMakeLists.txt`・`cmake/*.cmake`)。ORT (ort-cache) と CMake の事前 download も `restore_cache` で持つ。artifact は CircleCI の artifacts に残る (後の job へ渡す Actions の artifact は無い)。Actions 側は PR で Ubuntu しか回らないので job の `if:` で外す |
| `go-unit-test-ubuntu` | `unit-test (ubuntu-24.04)` (Go CI) | step は runner が `go-ci.yml` から読む。setup-go は `src/go/.go-version` の最新 patch を go.dev から入れ、Go と module / build cache を週ごとの key で持つ。Codecov の upload は skip (Actions でも `continue-on-error` で、判定に使う check は無い)。sparse checkout ではなく全体を checkout する |
| `go-openjtalk` | `openjtalk` (Go CI) | 同上。OpenJTalk の build は `restore_cache` (key は `src/go/scripts/build-openjtalk.sh`) で持ち、runner の `actions/cache/restore` が hit にする。Actions 側は PR で pinned の 1 本しか回らないので job の `if:` で外す |
| `cpp-abi-check` | `ABI diff (libpiper_plus.so head vs base)` (C++ ABI Compliance Check) | apt の道具・configure の flag は同じ (契約テストで揃える)。base は `origin/dev` (Actions の `pull_request.base.sha` に当たる。head は dev と merge 済みなので、fork 点と比べると dev 側の ABI 変更まで PR の差分に入る)。build は `-j2`。ccache は `restore_cache` / `save_cache` (key は ORT の版・`CMakeLists.txt`・`cmake/*.cmake` の checksum、前方一致で直近を拾う)。report は artifact `abi-compat-report` |
| `bundle-python` (bundle) | `piper-tts + piper-plus in clean venv (Python 3.13)` (Co-install Smoke)、`python-environments` (CLI and Python consumer contracts)、`contract-checks (ubuntu-latest)` (Extended contract gates)、`parity` (Parity Hub)、`pytest --doctest-modules` (Python Doctest)、`gates`・`Wheels (ubuntu-24.04, Python 3.11 / 3.13 / 3.14)` (Python license and wheel consumers)、`pip-audit (Python)` (Security Audit) | medium・`--cpus 2`。pip / uv の cache と tool cache を週ごとの key で持つ。`python-license.yml` の `changes` は Windows / macOS の Wheels が使うので Actions に残し、bundle では同じ filter を変更ファイルに当てる |
| `bundle-go-dotnet-node` (bundle) | `build (ubuntu-24.04, linux, amd64, piper-plus-linux-amd64)`・`lint` (Go CI)、`cli (go)`・`cli (csharp)` (CLI and Python consumer contracts)、`go-public-api`・`csharp-public-api` (public-api-diff)、`govulncheck (Go)`・`nuget-audit (.NET)`・`npm audit (src/wasm/openjtalk-web)`・`npm audit (src/wasm/g2p)` (Security Audit)、`regression` (CSharp deleted working directory regression)、`lint`・`test (ubuntu-latest, node 24.x)`・`size-check` (G2P WASM CI) | medium・`--cpus 2`。apt で build-essential (cgo) と ICU (.NET。image に無ければ apt にある `libicuNN` の最新、Ubuntu 24.04 では libicu74) を入れる。Go の module / build cache、NuGet・npm の cache、tool cache (Go・.NET SDK・Node・golangci-lint) を持つ。Go CI の `docker-build` は Docker の build なので Actions に残す。golangci-lint は `go-ci.yml` が `version:` を書かないので、Actions と同じく実行時の最新版 (action の版の表で解決) になる |
| `bundle-rust` (bundle) | `test (ubuntu-24.04, stable / 1.88)`・`feature flags`・`build` (G2P Rust CI)、`MSRV (ORT crates, Rust 1.92)`・`rustfmt`・`clippy`・`piper-wasm wasm-bindgen tests (wasm32)`・`piper-plus-python build` の Ubuntu 3 本 (rust-tests)、`rust-public-api` (public-api-diff)、`cargo-audit (Rust)` (Security Audit)、`cli (rust)` (CLI and Python consumer contracts) | large・`--cpus 4` (onnx の build は ORT を静的に link する。`rust-tests-ubuntu` と同じ理由)。toolchain (`~/.rustup`)、registry、`src/rust/target` (workspace crate の成果物は保存前に消す)、ort-sys の ORT、install-action の道具を週ごとの key で持つ。rust-tests の `build (x86_64-unknown-linux-gnu)` は clippy を `needs` に持つので、clippy が skipped でも回る `if:` にした |
| `bundle-cross-runtime` (bundle) | Runtime Parity Deep の全 job (`dump-python` / `dump-rust` / `dump-go` / `dump-csharp` / `dump-cpp` / `dump-wasm` → `compare`)、Integration Tests (Issue #426) の全 job (`Build fixture (Python + torch)` → Python / Rust / C++ / C# の integration) | medium・`--cpus 2`、`CMAKE_BUILD_PARALLEL_LEVEL=2`。後の job が前の job の artifact を download するので、workflow の全 job を 1 つの container で回す (段が無くなる)。ccache と cargo・Go・tool cache・ort-cache に加え、`dump-go` / `dump-csharp` が使う OpenJTalk の build (key は `src/go/scripts/build-openjtalk.sh` の checksum だけ)、`dump-python` の NLTK data (key は `scripts/fetch_nltk_data.py` と `nltk-data` の action)、C# の CLI が落とす OpenJTalk の辞書 (`~/.local/share/piper-plus`) を持つ。compare の sticky comment は付かず、差分の表は artifact と log に残る |

`cpp-abi-check.yml` の PR の paths は、C ABI を決めるファイル (`src/cpp/piper_plus.h`、
`src/cpp/piper_plus_c_api.cpp`、共有ライブラリの flag を決める `CMakeLists.txt` と
`cmake/{CompilerSettings,PiperCommon,PiperLink,PiperPlusShared}.cmake`、workflow 自身) に絞った。
abi-dumper は `-public-headers src/cpp/piper_plus.h` で宣言された関数と型だけを比べるので、
ほかの C++ の変更では ABI は変わらない。取りこぼしが無いよう、dev への push では今までの paths
(`src/cpp/**`・`cmake/**`・`CMakeLists.txt`) で回す (push 前の commit と比べる。dev-failure-notifier の
一覧にも載せた)。dev の直近 348 件の merge では、今までの paths に当たったのが 49 件、絞った paths では
10 件だった。

### credit の見積もり

見積もり (2026-12-25)。単価は Docker の small 5・medium 10・large 20 credit/分で、job ごとに分を
切り上げる。1 回の時間は CircleCI の実測 (`report_circleci_usage.py`)、まだ回していない job は
Actions の実測からの見込み。回数は 2 つのペースで出す。

- **普段のペース**: 直近 3 日の Actions の PR の run の回数から。同じリポジトリの PR の push が月約
  1,340 回、そのうち workflow の paths に当たるのが rust 約 840・Multilingual TTS 約 900・Go 約 900・
  ABI 約 500 回。当たらない push でも job は起動して 1 分ぶん数える (表の「止まる」)。
- **一斉に push したペース**: 2026-12-25 04:04Z〜07:00Z (14 本の PR に一斉に dev を取り込んだ) の
  実測で、2.9 時間に 21 回の push・3,150 credit (`scripts-tests-ubuntu` 1,605、`rust-tests-ubuntu`
  1,380)。1 時間あたり約 7 回の push で、普段 (1 時間あたり約 1.9 回) の約 4 倍になる。

| job | resource class | 1 回 (paths に当たる) | 止まる | 普段の回数 (月) | 普段の credit (月) |
|---|---|---|---|---|---|
| `scripts-tests-ubuntu` | medium (10/分) | 約 7.5 分・約 80 (見込み。small の実測は 14.7 分・約 75) | — | 約 1,340 | 約 107,000 |
| `rust-tests-ubuntu` | large (20/分) | 2.8 分・約 60 (実測) | 20 | 約 840 + 止まる 500 | 約 60,000 |
| `lint-gates` | small (5/分) | 3.0 分・約 15 (実測) | — | 約 1,340 | 約 20,000〜27,000 |
| `cpp-abi-check` | medium (10/分) | 3〜9 分・平均約 60 (実測 2 回) | 10 | 約 500 + 止まる 840 | 約 38,000 |
| `multilingual-tts-ubuntu` (追加) | medium (10/分) | ccache ありで約 6 分・約 60 (見込み。Actions は 4 vCPU で 11.6 分、C++ テストの build を含む) | 10 | 約 900 + 止まる 440 | 約 58,000 |
| `go-unit-test-ubuntu` (追加) | small (5/分) | 約 3 分・約 15 (見込み。Actions は 1.3 分) | 5 | 約 900 + 止まる 440 | 約 16,000 |
| `go-openjtalk` (追加) | small (5/分) | OpenJTalk の cache ありで約 3 分・約 15 (見込み。Actions は 0.8 分) | 5 | 約 900 + 止まる 440 | 約 16,000 |

合計は、普段のペースで月約 32 万 (今までの 4 job が約 23 万、追加の 3 job が約 9 万)。開発の
ペースが落ちて push が半分になれば月約 16 万になる。一斉に push したペースでは 1 時間に約 1,700
credit (追加分を含む) を使い、それが続けば月 100 万を超える。公開リポジトリの Linux の枠
(月 400,000) を超えたときの挙動 (止まるか) は公式の文書に無いので、普段のペースで月 32 万を上限の
目安にし、一斉に push する日は次のように運用する。

- 多数の PR に一斉に dev を取り込む前に、repo 変数 `CIRCLECI_PR_OFFLOAD` を一時的に `false` にする
  (その間の push は全部 Actions で回る。終わったら変数を消す)。
- 月の途中で `report_circleci_usage.py` の月換算が 32 万を超えたら、出力の「対応表から外す候補」の
  上から job を外す ([枠を超えそうなときに job を外す](#枠を超えそうなときに-job-を外す))。

Actions の runner の削減 (普段のペース、1 日あたり): `multilingual-tts-ubuntu` で約 30 job・約 350 分、
`go-unit-test-ubuntu` で約 30 job・約 40 分、`go-openjtalk` で約 30 job・約 25 分。どれも同時実行の
枠 (全体 20 本) を待つ Linux の job である。

Actions に残したもの:

- `python-tests` の Ubuntu 3.13: CircleCI の実測で large・平均 14.2 分、1 回約 300 credit。普段の
  ペース (月約 1,050 回) で月約 31 万になり、これだけで上限に届く。
- `C# CI` の `build-and-test (ubuntu-24.04)`: Actions で 5 分 (4 vCPU)。medium で約 7 分・約 70
  credit、月約 930 回で約 7 万になり、上の 3 job と合わせると普段のペースで 32 万を超える。runner は
  setup-dotnet と dorny/test-reporter (dotnet-trx → JUnit) の代わりを持つので、予算が空けば
  `.github/workflows/csharp-ci.yml` の os 軸と `include` を外す条件を足すだけで移せる
  (`include` も外す。上の「対応表に job を足す」)。
- `Go CI` の `integration-test`: ORT の推論を `-race` で回すので medium にしたく、1 回約 30〜40
  credit・月約 3 万。追加の 3 job で上限に届くので見送った。runner では全 step が回る (plan で確認)。
- `cpp-tests / C++ Release on ubuntu-24.04` (`ci.yml` → `_build-test-cpp.yml`): medium で約 95 credit/回。
  `ci.yml` の `changes` (dorny/paths-filter) で選ばれる job なので、workflow の paths で止める今の step
  では足りず、`scripts/ci_job_matrix.py` の `expand("pull_request", files)` を offload の変数を off と
  して評価する選別の step が要る。
- `Lint and gates (GitHub API)` (`lint-gates.yml` の `lint-github`): GitHub の token と PR の label が要る。

Rust を large にしたのは、2 CPU / 4 GB では onnx の test binary のリンクがメモリ不足で落ちたため
(手元の再現)。`dev` への push でも pipeline は起動するが、workflow `pr-offload` は job を作らない。
job を足すときは、`report_circleci_usage.py` で 1 回の credit を確かめてこの表を書き直す。

#### bundle の見積もり (2026-12-25、まだ CircleCI で回していない)

bundle は、短い Linux の job を道具ごとに 4 本の CircleCI の job にまとめ、Actions の job の本数と
`needs` の段を減らすためのもの。1 回の時間は、元の job の Actions の実測 (4 vCPU、cache あり) の和に、
checkout・apt・cache の restore の約 1 分を足した見込み。PR が回す job だけを実行するので、paths に
当たる job が少ない push ほど短い。

| CircleCI の job | resource class | 置き換える Actions の job | 全部回すとき (見込み) | 何も選ばれないとき |
|---|---|---|---|---|
| `bundle-python` | medium (10/分) | 10 本 | Actions の和 4.2 分 → 約 6 分・約 60 | 10 |
| `bundle-go-dotnet-node` | medium (10/分) | 14 本 | Actions の和 8.3 分 → 約 11 分・約 110 | 10 |
| `bundle-rust` | large (20/分) | 14 本 | Actions の和 16 分 → 約 14〜16 分・約 280〜320 | 20 |
| `bundle-cross-runtime` | medium (10/分) | 12 本 | Actions の和 11 分 (4 vCPU) → 2 vCPU で約 15 分・約 150 | 10 |

- 1 回の push で、全部の bundle が全部の job を回すと約 620 credit、何も選ばれないと 50 credit。
  ふつうの PR は 1〜2 の領域しか変えないので、約 100〜300 credit と見込む。
- 普段のペース (月約 1,340 回の push) に当てると、月約 25〜37 万の追加になる (`bundle-rust` が
  約半分)。今までの job (月約 32 万) と合わせると目安を超えるので、有効にした後
  `report_circleci_usage.py` で実測し、超えるなら「対応表から外す候補」の上から外す。外す順の目安は
  `bundle-rust` (1 回が最も高い)、`bundle-cross-runtime`。bundle の一部の job だけを外すときは、
  対応表の entry とその job の Actions 側の条件を消す。
- Actions の Linux の job (paths を無視した最大の場合) は 174 本から 124 本に減る。`needs` の段は、
  G2P Rust CI・G2P WASM CI が 2 段から 1 段に、Runtime Parity Deep・Integration Tests (Issue #426)
  は Actions から消える (CircleCI の 1 本の job の中で順に回る)。

bundle に入れなかった job と理由:

- `ci.yml` の `release-contract`・`wasm-onnx-contract`: ruleset の必須 check `ci-required` が
  `--always-run` で成功を求めている (skipped を失敗とする)。外すには `ci-required` の判定を変える
  必要があり、名前と存在を変えない約束の check に手を入れることになるので見送った。
- `cli-help-extract.yml` (`select` → `extract (*)` → `drift-check`): `extract` は Actions の cache
  (dev で保存した build 済みの CLI、`./.github/actions/build-cli`) に頼っており、CircleCI では毎回
  source から build する (C++ の CLI は Actions でも timeout 30 分)。matrix も前段の outputs で決まる。
- `public-base-runtime.yml` (`prepare` → `infer (*)` → `summarize`): 6 つのランタイムの推論と
  公開 model の download を 1 本に並べると長く、`infer` の matrix も前段の outputs で決まる。
- `wasm-build.yml` の `wasm-build / build (*)` と `wasm-test`: reusable workflow の中の matrix
  (runner が未対応) と emscripten の build。
- `test-webassembly.yml`: emscripten-core/setup-emsdk の代わりが無い。
- `kotlin-g2p-ci.yml` の `Native x86_64`: setup-java と Android NDK、artifact を後段の Gradle の
  job (Actions に残る) へ渡す。
- `release-shared-lib.yml` の `Build linux-x64`: C++ の build で短くなく、bundle にまとめる相手がいない。
- `go-ci.yml` の `docker-build`、`security-audit.yml` の `trivy-docker (*)`: Docker の build。
- `pr-metadata.yml`、`security-audit.yml` の `Dependency Review (PR)`・`changes`、CodeQL: GitHub の
  API・token や PR の本文を使う (`changes` は Actions に残る trivy が使う)。
- `python-license.yml` の `changes`: Windows / macOS の Wheels が使う。
- `memory-regression.yml` の `Peak RSS per language (Ubuntu)`: 基準値 (`tests/fixtures/memory-baseline.json`、+15 % で失敗) は GitHub の VM で測った peak RSS。CircleCI の Docker の job では ONNX Runtime が host の CPU 数 (`nproc` の shim は効かない) を見てスレッドを作るので、RSS が基準からずれて誤って失敗する恐れがある。

### 月の使用量の確かめ方

`scripts/report_circleci_usage.py` (stdlib のみ) が、公開プロジェクトの CircleCI API v2 を token なしで
読み (pipeline → workflow → job、job の詳細から実際の resource class と時間)、job ごとの回数・分・
credit・月換算を表にする。credit は job ごとに `ceil(分) × 単価` (CircleCI は job を分単位で切り上げる)。

```bash
python3 scripts/report_circleci_usage.py                # 直近 7 日
python3 scripts/report_circleci_usage.py --since 2026-12-25T04:04:00Z --until 2026-12-25T07:00:00Z
python3 scripts/report_circleci_usage.py --format json --fail-over-budget   # 月 400,000 を超えたら exit 1
```

- 測るのは PR offload の開始 (2026-12-25 04:04Z、#1434 のマージ) より後の期間にする。月換算は
  「期間の中で最初に job が走った時刻から期間の終わりまで」の実効の長さで割り、表にもその長さを出す
  (24 時間未満なら、短い期間からの換算で幅が大きいと注が付く)。
- 多数の PR に一斉に dev を取り込んだ日は普段より数倍多い (2026-12-25 は 14 本の PR に一斉に dev を
  取り込み、04:00Z〜06:30Z の約 2.5 時間で約 2,700 credit)。普段の見積もりには、そうした時間帯を
  含まない期間 (数日〜1 週間) を使う。
- 月換算が `--target` (既定 320,000) を超えると、外す候補を月の credit の大きい順に出す。

### 枠を超えそうなときに job を外す

1. `report_circleci_usage.py` の「対応表から外す候補」で、月換算の credit が大きい job を選ぶ。
2. `.circleci/offload.toml` からその `[[job]]` を消し、`.circleci/pr-offload.yml` の workflow
   `pr-offload` の `jobs:` からその job を消す (job の定義は残してよい)。
3. Actions 側で、その job を外していた条件 (job の `if:`、matrix の `fromJSON(...)` / `exclude`) を
   元に戻す。`tests/scripts/test_circleci_offload_contract.py` と
   `tests/scripts/test_run_workflow_job_steps.py` の `OFFLOADED_RUNS` も合わせる。
4. 対応表と検査スクリプトは gate が `dev` から読むので、この PR 自身は外す前の対応表で判定される。
   すぐに止めたいときは、PR を待たずに repo 変数 `CIRCLECI_PR_OFFLOAD` を `false` にする (全部の
   job が Actions に戻る)。

## Skills / entrypoints

CircleCI の状態を GitHub Actions の状態と混同しないよう、次の entrypoint は
この runbook を参照します。

- `.claude/skills/create-pr/SKILL.md`: CI 監視では、PR offload の
  `ci/circleci: <job>` の status も check の 1 つとして数える。失敗のログは
  CircleCI 側にある。手動 pilot は、ユーザーが明示したときだけ起動する
- `.claude/skills/watch-pr/SKILL.md`: 同じく `ci/circleci: <job>` を check として
  集計し、失敗はリンク先の CircleCI のログで分類する。手動 pilot の起動や、
  CircleCI の結果を根拠にした approve/reply は自動化しない
- `.claude/skills/watch-ci-patterns/SKILL.md`: CircleCI は opt-in 実測を別集計し、
  GitHub failure rate に混ぜない
- `.claude/skills/precheck/SKILL.md` / `check-pr-ready`: local parity と pilot
  の違いを明記し、pilot を green の前提にしない
