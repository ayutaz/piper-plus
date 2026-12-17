# ランナー未割り当ての cancel の自動再実行

GitHub が hosted runner (多くは `macos-latest`) を割り当てられないまま、ジョブを
「The job was not acquired by Runner of type hosted even after multiple
attempts」で cancel することがあります。この場合 run は `failure` で終わり、
必須の `required-gate/all-workflows` も赤になります (#1100)。

`.github/workflows/rerun-runner-cancels.yml` (workflow 名
`Rerun runner-unassigned cancels`) は、この理由だけで落ちた pull request の run
について、失敗したジョブを **1 回だけ** 自動で再実行します。

## 再実行する条件

次のすべてを満たすときだけ再実行します。判定は
`scripts/classify_runner_cancels.py` が行います。

- `pull_request` の run で、`failure` で完了している。
- 1 回目の attempt (`run_attempt == 1`) である。2 回目以降は再実行しない。
- 失敗・cancel したジョブのうち少なくとも 1 つが「ランナー未割り当て」である。
  - `conclusion` が `cancelled`、`runner_name` が空、`runner_id` が 0、`steps` が 0 件。
  - かつ、check run の注釈に `was not acquired by Runner` がある。
    新しい push による cancel (concurrency) も同じ形のジョブを作るため、
    注釈で区別する。こちらには `Canceling since a higher priority waiting
    request` が付く。
- それ以外の失敗ジョブは、同じ workflow の needs 集約ジョブだけである
  (`NEEDS_AGGREGATORS`。現在は `CI` の `ci-required` だけ)。

ステップが 1 つでも動いて失敗したジョブ、フィールドが欠けているジョブ、API の
エラーは、どれも「再実行しない」に倒します。本物の失敗を再実行して緑にして
しまうことはありません。

## 構成と権限

| job | 権限 | すること |
|-----|------|---------|
| `classify` | `contents: read` / `actions: read` / `checks: read` | `dev` の `scripts/classify_runner_cancels.py` だけを sparse checkout して判定し、`rerun=true/false` を出力する。API には書き込まない。 |
| `rerun` | `actions: write` のみ | checkout しない。`run_attempt` がまだ 1 であることを確かめてから `POST /actions/runs/{id}/rerun-failed-jobs` を呼ぶ。 |

- `workflow_run` は default branch のコードで動き、PR のコードは checkout しない。
  fork からの PR の run も対象になる。
- `workflows:` は `required_status_check_gate.yml` と同じ一覧にする。
  `tests/scripts/test_rerun_runner_cancels_workflow.py` が一致を検査する。
  gate 側の一覧は gate の契約テストが全 pull_request workflow と照合するので、
  pull_request workflow を追加したら **両方の `workflows:` に足す**。

## 必須 gate との関係

- gate の判定は変えていません。ランナー未割り当ての cancel も失敗のままで、
  fail-closed を保ちます。
- `required-gate/all-workflows` の説明は、該当する run があると
  `N failed (K runner unavailable, rerun needed): ...` になります。名前の一覧が
  長くて 140 文字で切られても注記が残るよう、名前より前に置いています。
- `ci-required` (`scripts/check_ci_required.py`) は、自分の run のジョブ一覧を
  読んで、ランナーが付かなかったジョブを別の行に数えて表示します。判定は
  `needs` だけで決まり、ジョブ一覧が取れなくても変わりません。
- 再実行した run が完了すると、gate はその完了で再び評価される想定です (gate は
  同じ workflow 群の `workflow_run` で動くため)。`GITHUB_TOKEN` で起こした再実行の
  完了でも `workflow_run` が届くかは、導入後の最初の発生で確かめます。届かない
  場合でも status は直前の評価 (失敗) のまま残るだけで、緑にはなりません。その
  ときは gate の run を手で再実行してください。
- ランナー未割り当ての run は `failure` で終わるので、gate はその完了で発火し、
  失敗と「rerun needed」を表示します。結論が `cancelled` の run では gate が
  発火しませんが、計測した範囲 (2026-12-17 時点の直近の cancelled な
  pull_request run 32 件) では、どれも新しい push による cancel でした。

## 手で再実行が必要な場合

- 2 回目の attempt でもランナーが付かなかったとき。
- 本物の失敗が混ざっていたとき。
- `classify` が API エラーなどで判定できなかったとき (Actions の Summary に理由が出る)。

`gh run rerun <run-id> --failed` で再実行してください。run が完了する前に実行すると
「already running」で失敗します。
