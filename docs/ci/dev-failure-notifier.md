# Dev failure notifier の運用

`.github/workflows/dev-failure-notifier.yml` (workflow 名 `Dev failure notifier`)
は、保護された `dev` で `push` または `schedule` として走った workflow が
`failure` で終わったときに、その失敗を 1 件の Issue の表に集める listener です (#1114)。
required gate (`ci-required` / `required-gate/all-workflows`) の判定には
関与せず、失敗を見落とさないための通知だけを担います。

## 何をするか

- 対象 workflow の run が `failure` で完了すると、`workflow_run` で起動する。
- reporter (`scripts/report_dev_workflow_failure.py`) は、保護された default
  branch (`dev`) を checkout し、その時点の workflow ファイルから対象一覧を
  導出し直してから判定する。event の内容だけを信用しない。
- Issue は全 workflow で 1 件だけで、タイトルは `[ci-failure] dev CI failures`
  (`dev_failure_notification_policy.ISSUE_TITLE`)。workflow ごとに Issue を作らず、
  失敗のたびにコメントもしない。
  - 同じタイトルの open Issue が無ければ新規作成する。
  - ちょうど 1 件あれば、その本文を書き換える (`gh issue edit --body-file`)。
  - 2 件以上あれば、どちらに書くか決められないので何も書かずに job を失敗させる
    (fail closed)。重複した Issue を 1 件にまとめれば次の失敗から元に戻る。
- 本文は、`dev` の最新の `push` / `schedule` の run が失敗している workflow の表です。
  列は workflow 名、最新の失敗 run へのリンク、run attempt、失敗した時刻 (UTC)、表に
  載ってから記録した失敗の回数。同じ内容を本文末尾の HTML コメント
  (`<!-- dev-failure-state: {...} -->`) に JSON で持ち、次の報告はそこから表を読み直す。
- 報告のたびに、表を次のように更新する。
  - 今回の run の行を足す (同じ workflow の行があれば置き換え、回数を 1 増やす)。
  - 表にある workflow と今回の workflow を 1 つずつ、Actions API の
    `GET /repos/{repo}/actions/workflows/{file}/runs?branch=dev&status=completed`
    で新しい順に読み (30 件 × 最大 10 ページ、数える run が見つかったページで止める)、
    `push` / `schedule` の run のうち `cancelled` / `skipped` 以外で一番新しい 1 件を
    その workflow の結果とする。その run が表の失敗より新しく `success` なら、その
    workflow の行を消す (直った)。`failure` ならその run で行を置き換える。今回報告
    する run の行は常に残す。workflow ファイルで引くので、改名前の名前で記録された
    run もその workflow の結果として数える。
    以前は repository 全体の完了済み run を新しい順に 200 件だけ読んでいた。200 件は
    `dev` の 20〜40 分ぶんで、数時間前に直った workflow の `success` が範囲に入らず、
    行が表に残り続けた (#1397 の 12 行のうち 9 行)。
  - `push` と `schedule` の両方で動く workflow は、`schedule` の run の失敗を `<workflow> (schedule)`
    の別の行に載せる (`dev_failure_notification_policy.SCHEDULE_ROW_SUFFIX`)。`python-tests` /
    `rust-tests` / `G2P Python CI` の macOS の Python の版 (3.13 以外) は毎晩の schedule でしか
    回らないため ([pr-vs-dev-matrix.md](pr-vs-dev-matrix.md))、1 行のままだと次の dev の push が
    通っただけで毎晩の失敗が消えていた。この 2 行は、それぞれ自分の event の run だけで引き直す
    (API に `&event=push` / `&event=schedule` を付ける)。push の行は push の `success` で、
    `(schedule)` の行は schedule の `success` で消える。どちらか一方でしか動かない workflow は
    従来どおり 1 行で、`push` と `schedule` のどちらの run でも引き直す。
  - 対象一覧 (下記) から外れた workflow の行は消す。
  - ある workflow の run が読めなかったとき (API や JSON のエラー)、または 10 ページ
    以内に数える run が無かったときは、その workflow の行を消さずに残す (失敗を
    隠さない側)。報告は止めない。
  - run の一覧の呼び出しは、1 回の報告で「表の行の数 + 1」回ほど (たいてい各 1 ページ)。
    このほかに Issue の読み書きと、下記の印の判定 (ジョブと annotation) がある。
    同じ workflow は、書き込みの再試行でも読み直さない。
  - 一覧を引くのに数秒かかるので、引き終えてから本文を読み直し、その本文をもとに
    書く (読み直しで新しく現れた行があれば、それも引いてから)。別の workflow の
    報告は並行して走るため、早く読んで遅く書くと、その間に別の報告が書いた行を
    消してしまい、書いた後の読み直しでも見つけられない。
  - 今回報告する run の行は、その workflow のより新しい `success` が見えていても
    残す (書いた後の読み直しが、自分の行があることで書き込みを確かめるため)。
    次の報告でその行は消える。
- 次の run は対象外で、何も書かない。
  - `pull_request` / `workflow_dispatch` など `push` / `schedule` 以外の event。
  - `dev` 以外の branch、fork や別 repository からの run。
  - Dependabot が actor の run。
  - `failure` 以外の結論 (`cancelled` / `timed_out` / `skipped` など)。
  - ランナー未割り当てだけで落ちた push / schedule の 1 回目の attempt (下記)。

## ランナー未割り当ての cancel は再実行のあとで報告する

`dev` の push または schedule の 1 回目の attempt が失敗し、その workflow が
`rerun-runner-cancels.yml` の一覧にあり、失敗したジョブがすべて「ランナーが
割り当てられないまま cancel された」ものなら、notifier は Issue に載せません
(判定は `scripts/classify_runner_cancels.py`、委ねる条件は
`dev_failure_notification_policy.may_defer_to_rerun`)。

`rerun-runner-cancels.yml` が失敗ジョブを 1 回だけ再実行し、5 分ごとの
`rerun-runner-cancels-followup.yml` が再実行の完了 (または 180 分の経過) を
見つけてから、この workflow を `workflow_dispatch` (入力 `run_id` / `workflow`)
で起動します。再実行のあいだ runner を持ち続けないためです。`GITHUB_TOKEN` で起こした再実行の完了で `workflow_run` が届くことを前提に
しないため、この引き渡しで結果を受け取ります (届くこともあり、run 51855416778 の
attempt 2 では届いた。そのときは同じ run を 2 回報告し、表は 1 行のまま)。dispatch のとき reporter は API から
run の今の状態を読み、workflow 名が入力と一致することを確かめ、`workflow_run`
のときと同じ条件で判定します。2 回目の attempt の失敗、待ち時間内に終わらな
かった再実行 (attempt の欄に「did not finish」と書く)、判定に失敗して再実行
しなかった run は、従来どおり Issue の表に載せます。表には run attempt の欄が
あります。

同じ workflow の、同じ event のより新しい `dev` の run (状態は問わない) があるときは、
`rerun-runner-cancels.yml` は再実行も引き渡しもしません。新しい run がその
commit を含めて確かめ、失敗なら自分で報告するので、古い run は表に載りません
(`docs/ci/runner-cancel-rerun.md` の「新しい run がある dev の run」)。schedule の
run を置き換えるのは schedule の run だけで、push の run は置き換えません。

schedule の run の再実行の結果も同じ `workflow_dispatch` で届きます。reporter は
API から読んだ run の event (`schedule`) で行を決めるので、`<workflow> (schedule)`
の行に載ります。再実行が成功したときは何も書かず、既にある `(schedule)` の行は、
次の報告 (どの workflow の報告でもよい) がその attempt の成功を見つけたときに消えます。

判定の API がエラーのときは、ここで直接報告します (fail-closed)。dispatch は
`dev` の ref からのみ受け付けます。

### ランナー未割り当ての印 (`no_runner`)

表に載せる run の最新の attempt で、失敗したジョブがすべてランナー未割り当ての
cancel だったときは、attempt の欄に「no runner was assigned to this attempt」と
書き、state に `"no_runner": true` を持ちます (#1397)。判定は `classify_runner_cancels.latest_attempt_runner_only` で、
`workflow_run` の経路 (再実行の attempt の event を含む) と `workflow_dispatch` の
引き渡しの両方で行います。再実行に委ねた run (表に載せない) は判定しません。
ほかの workflow を報告するついでに、既存の行をより新しい失敗の run で書き換える
ときも、その run を同じ判定にかけます (`report_failure` の `runner_check` で
注入、`merge_state` の `no_runner`)。以前はここで判定せず、誰も報告しなかった
ランナー不足の run (Python license and wheel consumers の run 52286694202) が、
印なしの本物の失敗のように表に載りました。
API のエラーや、ジョブが 1 ページ (100 件) に収まらないときは印を付けません
(印は失敗の説明であって、失敗を隠さない)。

## 対象 workflow の決め方

対象は `scripts/dev_failure_notification_policy.py` の `derive_inventory()` が
`.github/workflows/*.yml` の `on:` から導出します。`schedule` を持つ workflow
と、`push` で `dev` に反応する workflow (branch 指定なし、または `branches` に
`dev` を含み `branches-ignore` に含まない) が対象です。

`workflow_run` の `workflows:` には glob を使わず、この導出結果を workflow 名で
明示的に列挙しています。`tests/scripts/test_dev_failure_notification_policy.py`
の `test_listener_contract_matches_explicit_policy_inventory` が、一覧と導出結果
(ファイル名順) の一致を検査します。

**`push: dev` か `schedule` を持つ workflow を追加・改名・削除したときは、同じ
PR で `dev-failure-notifier.yml` の `workflows:` も更新してください。** 更新を
忘れると上記のテストが `Scripts Tests` で落ちます。workflow 名に `+` などの
filter 特殊文字が含まれる場合は `\+` のようにエスケープします
(`Co-install Smoke (piper-tts \+ piper-plus)` を参照)。

## Issue は自動で close しない

notifier は Issue を作成するか本文を書き換えるだけで、close はしません。直った
workflow の行は次の報告のときに表から消え、表が空になると本文は「No workflow is
currently failing on dev」になります。それでも Issue は開いたままなので、確認した
うえで人が close してください。close 済みの Issue は検索の対象外なので、次の失敗で
新しい Issue が 1 件作られます。行が消えるのは、どれかの workflow の失敗を報告した
ときだけです (成功した run では notifier は動きません)。

## 同時に書いたときの取りこぼし

notifier の concurrency group は workflow ごと
(`dev-failure-notifier-<workflow 名>`) です。1 つの group にすると、GitHub は待って
いる run を 1 件しか残さず、ほかを cancel するためです。そのため別の workflow の
報告が同時に走ると、後から書いた方が先の行を消すことがあります。reporter は本文を
書いたあと 5 秒待って読み直し、自分の行が無ければ読み直した本文に足して書き直します
(3 回まで。3 回とも消されたら job を失敗させる)。それでも、読み直したあとに別の報告
が古い本文で書くと、その行は消えたままになります。消えた行は、その workflow が次に
失敗したときに戻ります。また、Issue が無いときに 2 つの報告が同時に作成すると、
Issue が 2 件になり、以降の報告は fail closed になります。1 件を close してください。

## 止め方

通知が多すぎる、または誤作動しているときは workflow を無効化します。

```bash
gh workflow disable "Dev failure notifier"
# 再開するとき
gh workflow enable "Dev failure notifier"
```

無効化しても required gate や各 workflow 自体の結果には影響しません。

## 既知の二重通知

次の scheduled workflow は、失敗を検出すると自分で Issue を作り、そのうえで
run も `failure` で終わります。そのため notifier の `[ci-failure]` Issue と
二重に通知されます (notifier の Issue では表の 1 行)。現状は意図して残している重複です。

| workflow | 自前の Issue | run が failure になる理由 |
|---|---|---|
| `Action SHA Drift Detector` (`action-sha-drift.yml`) | `[action-sha-drift] Drift detected (<日付>)` | drift 検出時に detector が exit 1 (再試行後の取得失敗と件数の下限割れも exit 1 だが、自前の Issue は作らず notifier の表にだけ載る) |
| `CLI Help Extract` (`cli-help-extract.yml`) | `[cli-help-drift] CLI help drift detected (<日付>)` | `Fail on drift` step が exit 1 |
| `Rekor Verify` (`rekor-verify.yml`) | `[rekor-verify] verify failed (<日付>)` | verify step が失敗する (冒頭コメントの「continue-on-error」は現状と異なる) |
| `Release Artifact Verification` (`release-verify.yml`) | `release-verify-failure: <日付> on <sha>` | registry 検証 job が failure |

`Typosquatting Watch` も Issue を作りますが、疑わしい package を見つけても run
は成功で終わるため、通常は二重になりません。

`Lint and gates` の scheduled run については、reporter に専用の抑止が入って
います。同じ run で `Link-check scheduled issue report` job が成功し、かつ失敗
した step がすべて `link-check:` で始まるときだけ notifier は書きません。この
job は #1172 で追加される予定で、それまでは link-check だけの失敗でも notifier
の表に載ります。link-check 以外の step が失敗した場合は常に通知します。
