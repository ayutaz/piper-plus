# Dev failure notifier の運用

`.github/workflows/dev-failure-notifier.yml` (workflow 名 `Dev failure notifier`)
は、保護された `dev` で `push` または `schedule` として走った workflow が
`failure` で終わったときに、その失敗を Issue に集める listener です (#1114)。
required gate (`ci-required` / `required-gate/all-workflows`) の判定には
関与せず、失敗を見落とさないための通知だけを担います。

## 何をするか

- 対象 workflow の run が `failure` で完了すると、`workflow_run` で起動する。
- reporter (`scripts/report_dev_workflow_failure.py`) は、保護された default
  branch (`dev`) を checkout し、その時点の workflow ファイルから対象一覧を
  導出し直してから判定する。event の内容だけを信用しない。
- Issue のタイトルは `[ci-failure] <workflow 名> failed on dev`。
  - 同じタイトルの open Issue が無ければ新規作成する。
  - ちょうど 1 件あれば、その Issue に run の URL をコメントする。
  - 2 件以上あれば、どちらに書くか決められないので何も書かずに job を失敗させる
    (fail closed)。重複した Issue を 1 件にまとめれば次の失敗から元に戻る。
- 次の run は対象外で、何も書かない。
  - `pull_request` / `workflow_dispatch` など `push` / `schedule` 以外の event。
  - `dev` 以外の branch、fork や別 repository からの run。
  - Dependabot が actor の run。
  - `failure` 以外の結論 (`cancelled` / `timed_out` / `skipped` など)。
  - ランナー未割り当てだけで落ちた push の 1 回目の attempt (下記)。

## ランナー未割り当ての cancel は再実行のあとで報告する

`dev` への push の 1 回目の attempt が失敗し、その workflow が
`rerun-runner-cancels.yml` の一覧にあり、失敗したジョブがすべて「ランナーが
割り当てられないまま cancel された」ものなら、notifier は Issue を作りません
(判定は `scripts/classify_runner_cancels.py`、委ねる条件は
`dev_failure_notification_policy.may_defer_to_rerun`)。

`rerun-runner-cancels.yml` が失敗ジョブを 1 回だけ再実行し、その完了を待って
から、この workflow を `workflow_dispatch` (入力 `run_id` / `workflow`) で起動
します。`GITHUB_TOKEN` で起こした再実行の完了では `workflow_run` が届かない
ため、この引き渡しで結果を受け取ります。dispatch のとき reporter は API から
run の今の状態を読み、workflow 名が入力と一致することを確かめ、`workflow_run`
のときと同じ条件で判定します。2 回目の attempt の失敗、待ち時間内に終わらな
かった再実行 (「did not finish」と書く)、再実行しなかった run (commit が `dev`
の先頭でなくなった、判定に失敗した) は、従来どおり Issue にします。Issue の本文
には `Run attempt:` を書きます。

判定の API がエラーのときは、ここで直接報告します (fail-closed)。dispatch は
`dev` の ref からのみ受け付けます。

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

notifier は Issue を作成またはコメントするだけで、後続の run が成功しても
自動では close しません。原因を直したことを確認してから、人が close して
ください。close 済みの Issue は重複判定の対象外なので、同じ workflow が再び
失敗すると新しい Issue が作られます。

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
二重に通知されます。現状は意図して残している重複です。

| workflow | 自前の Issue | run が failure になる理由 |
|---|---|---|
| `Action SHA Drift Detector` (`action-sha-drift.yml`) | `[action-sha-drift] Drift detected (<日付>)` | drift 検出時に detector が exit 1 (再試行後の取得失敗と件数の下限割れも exit 1 だが、自前の Issue は作らず notifier の Issue だけになる) |
| `CLI Help Extract` (`cli-help-extract.yml`) | `[cli-help-drift] CLI help drift detected (<日付>)` | `Fail on drift` step が exit 1 |
| `Rekor Verify` (`rekor-verify.yml`) | `[rekor-verify] verify failed (<日付>)` | verify step が失敗する (冒頭コメントの「continue-on-error」は現状と異なる) |
| `Release Artifact Verification` (`release-verify.yml`) | `release-verify-failure: <日付> on <sha>` | registry 検証 job が failure |

`Typosquatting Watch` も Issue を作りますが、疑わしい package を見つけても run
は成功で終わるため、通常は二重になりません。

`Lint and gates` の scheduled run については、reporter に専用の抑止が入って
います。同じ run で `Link-check scheduled issue report` job が成功し、かつ失敗
した step がすべて `link-check:` で始まるときだけ notifier は書きません。この
job は #1172 で追加される予定で、それまでは link-check だけの失敗でも notifier
が Issue を作ります。link-check 以外の step が失敗した場合は常に通知します。
