# Artifact の保存期間と再実行

GitHub Actions の artifact の `retention-days` は
[`docs/spec/artifact-retention-contract.toml`](../spec/artifact-retention-contract.toml)
で決めています。この文書は、同じ run の job 間で受け渡す artifact の決まりと、
期限切れで再実行が失敗したときの対処をまとめます (#1223)。

## 同じ run で受け渡す artifact は 7 日以上

前段の job が upload し、同じ workflow run の後段の job が download する
artifact は、契約の `[handoff].min_retention_days` (7 日) 以上を指定します。

「Re-run failed jobs」は失敗した job とその後段だけを再実行し、成功した前段の
job (upload した側) は再実行しません。前段の artifact が期限切れで消えていると、
後段の download が必ず失敗します。以前は 5 つの workflow が受け渡し用の
artifact を 1 日で消していたため、macOS runner の待ちや週末をはさんで翌日以降に
再実行すると `Artifact not found ... Please ensure that your artifact is not
expired` で落ちていました。

`scripts/check_artifact_retention.py` (`Contract Gates Extended` の
`artifact-retention` step と pre-commit hook) が、workflow の YAML から upload と
download の対応を導出し、7 日未満の受け渡しを失敗にします。

- 名前の `${{ ... }}` は wildcard として扱います。
- `name:` / `pattern:` の無い download は run の全 artifact を受け取るものとします。
- reusable workflow (`on: workflow_call`、例: `build-piper.yml`) の upload は、
  それを `uses: ./.github/workflows/...` で呼ぶ workflow の download と突き合わせます。
- `retention-days` を省略した upload (GitHub の既定 90 日) はこの規則を満たします。
  省略そのものは次の節の規則で違反になります。

後段の job が読まない debug 用の artifact は、従来どおり 1 日 (`ephemeral`) を
使えます。

## retention-days は省略しない

`actions/upload-artifact` の step はすべて `retention-days` を書きます
(契約の不変条件 `no-implicit-retention`、#1051)。省略すると GitHub の既定の
90 日になり、PR の debug 用には長すぎます。同じ gate が workflow と composite
action (`.github/actions/**/action.yml`) の YAML を辿り、省略した step を
file・job・step の名前で報告します。upload step が 1 件も見つからない走査
(パスの指定違いなど) も失敗にします。

gate を入れた時点で省略していた 40 件の step には、すべてカテゴリの値を書き、
契約の `[[missing_retention_allowlist]]` は空になりました。新しい upload step
には entry を足さず、`retention-days` を書いてください。値の選び方は次の
とおりです。

- PR や dev の push で作る test の結果・debug 用の証跡は `pr-debug` (7 日)。
- 同じ run の後段 job が download する artifact は、前の節のとおり 7 日以上。
- 定期的な検証の報告など、1 か月前と比べたいものは `regression-baseline` (30 日)。
- release で配る物と、release の公開前後に検証した証跡は `release-publish`
  (90 日)。`release-shared-lib.yml` の配布物は release の復旧スクリプト
  (`scripts/check_shared_release_recovery.py`) が元の run から読むため、
  短くすると復旧が失敗します。

## 期限切れで再実行が失敗したとき

受け渡しの download が失敗すると、次の注釈がログに出ます。

```text
Handoff artifact unavailable: The artifact downloaded above is uploaded by an earlier job of this workflow run and has most likely expired ...
```

この場合は「Re-run failed jobs」を繰り返しても直りません。run 画面の
「Re-run all jobs」(または `gh run rerun <run-id>` を `--failed` なしで実行) で、
artifact を作る前段の job から再実行してください。保存期間 (7 日) を過ぎた run
でも、全体の再実行なら artifact を作り直せます。

この案内は、受け渡しの download を持つ次の workflow に入っています:
`bundle-size-gate.yml`、`dev-build-all.yml`、`integration-tests-issue-426.yml`、
`release-shared-lib.yml`。ほかの workflow で `Artifact not found` が出たときも
対処は同じです。
