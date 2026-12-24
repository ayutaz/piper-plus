# ランナー未割り当ての cancel の自動再実行

GitHub が hosted runner (多くは `macos-latest`) を割り当てられないまま、ジョブを
「The job was not acquired by Runner of type hosted even after multiple
attempts」で cancel することがあります。この場合 run は `failure` で終わり、
必須の `required-gate/all-workflows` も赤になります (#1100)。`dev` への push の
run では、`Dev failure notifier` が `[ci-failure]` Issue に載せます
(2026-12-17 時点、workflow ごとに Issue を作っていたころの open 13 件中 12 件がこの
原因でした。今は 1 件の Issue の表です)。

`.github/workflows/rerun-runner-cancels.yml` (workflow 名
`Rerun runner-unassigned cancels`) は、この理由だけで落ちた pull request の run と
`dev` への push の run について、失敗したジョブを **1 回だけ** 自動で再実行し、
再実行の結果を gate と notifier に届けます。

## 再実行する条件

次のすべてを満たすときだけ再実行します。判定は
`scripts/classify_runner_cancels.py` が行います。

- `failure` で完了していて、次のどちらかである。
  - `pull_request` の run。
  - `dev` への `push` の run で、同じ repository のもの、かつ同じ workflow の
    より新しい `dev` への push の run が無いもの (下記「新しい run がある dev の
    run」)。commit が今の `dev` の先頭のときも、先頭でなくても `paths` の都合で
    新しい run が無いとき (G2P WASM CI、Cache Warm など) も、再実行します。
    fork やほかの branch、`schedule` は対象外です。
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

## 新しい run がある dev の run

失敗したジョブがすべてランナー未割り当ての、`dev` への push の 1 回目の
attempt について、`classify` は同じ workflow (同じ `workflow_id`) の
`dev` への push の run を `GET /actions/workflows/{id}/runs?branch=dev&event=push`
で 1 回だけ読み (新しい順に 20 件)、`run_number` がこの run より大きい run が
あるかを見ます。状態は問いません (queued / in_progress / completed)。

- **ある**: その run がこの commit を含む tree を確かめ、失敗すれば自分で
  notifier に報告します。古い run は再実行せず、`handoff=false` として
  notifier にも渡しません。notifier の `workflow_run` 側はランナー未割り当てと
  して手を引くので、`[ci-failure]` の表には載りません。既にある表の行は
  そのまま残り、新しい run の報告や、ほかの報告のときの最新 run の確認で
  従来どおり更新・削除されます。
- **無い**: 再実行します (上の条件)。
- 一覧が読めない・形が違うときは再実行せず、`handoff=true` で notifier に
  渡します (fail-closed)。

2026-12-24 時点の `[ci-failure]` の表 16 行のうち 15 行は、macOS arm64 の
runner 不足でランナー未割り当てのまま cancel された run で、cancel の時点で
commit がもう `dev` の先頭ではなかったため再実行されずに残っていました。

## 構成と権限

| job | 権限 | すること |
|-----|------|---------|
| `classify` | `contents: read` / `actions: read` / `checks: read` | `dev` の `scripts/classify_runner_cancels.py` だけを sparse checkout して判定し、`rerun` と `handoff` を出力する。新しい dev の run の一覧も `actions: read` で読む。API には書き込まない。 |
| `rerun` | `actions: write` / `statuses: read` | checkout しない。`run_attempt` がまだ 1 であることを確かめてから `POST /actions/runs/{id}/rerun-failed-jobs` を呼び、再実行の完了を待つ (最大 180 分)。pull request では、そのあと gate の run を再実行する。 |
| `handoff` | `actions: write` のみ | `dev` への push のときだけ。checkout しない。`dev-failure-notifier.yml` を `workflow_dispatch` で起動し、run id を渡す。 |

- `workflow_run` は default branch のコードで動き、PR のコードは checkout しない。
  fork からの PR の run も対象になる。
- `workflows:` は `required_status_check_gate.yml` と同じ一覧にする。ただし gate と
  違い `dev` の run を除外しない (`branches-ignore: [main]`)。`schedule` やほかの
  branch の完了は job の `if:` で落とすので、runner は使わない。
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
- `GITHUB_TOKEN` で起こした再実行の完了では、`workflow_run` は届かないものとして
  扱います。GitHub の文書は「`GITHUB_TOKEN` が起こしたイベントは、
  `workflow_dispatch` と `repository_dispatch` を除き新しい run を作らない」とし、
  再実行を例外に挙げていません。そこで `rerun` job が再実行の完了を待ち、commit
  status `required-gate/all-workflows` の `target_url` にある gate の run
  (`.github/workflows/required_status_check_gate.yml` のものであることを確かめる)
  を `POST /actions/runs/{id}/rerun` で再実行します。gate はその head commit の
  全 workflow を最新の attempt で評価し直すので、再実行が成功すれば緑、失敗すれば
  赤のまま更新されます。
- 仮に `workflow_run` が届く場合でも、gate が 2 回評価されるだけで結果は同じです。
- 待ち時間を過ぎた、status が見つからない、などのときは `rerun` job が失敗し、
  gate は直前の評価 (失敗) のまま残ります。緑にはなりません。
- ランナー未割り当ての run は `failure` で終わるので、gate はその完了で発火し、
  失敗と「rerun needed」を表示します。結論が `cancelled` の run では gate が
  発火しませんが、計測した範囲 (2026-12-17 時点の直近の cancelled な
  pull_request run 32 件) では、どれも新しい push による cancel でした。

## dev の失敗通知との関係

`Dev failure notifier` (`docs/ci/dev-failure-notifier.md`) は、`dev` への push の
1 回目の attempt が失敗し、その workflow がこの workflow の一覧にあり、失敗ジョブが
すべてランナー未割り当てのとき (`scripts/classify_runner_cancels.py` で同じ判定)、
Issue に載せずにこの workflow に任せます。この workflow は次の場合に `handoff`
job で notifier を `workflow_dispatch` で起動し、run id を渡します。

- 再実行して、その完了を待ったあと (待ち時間切れでも)。
- `classify` が API エラーなどで判定できなかったとき。

同じ workflow のより新しい `dev` への push の run があるとき (superseded) は
渡しません。その run が自分の結果を報告します。

notifier は API から run の今の状態を読み、失敗なら従来どおり Issue の表に載せる
(Issue が無ければ作り、あれば本文を書き換える)。成功なら何も書かない。待ち時間を過ぎても
終わっていない run は「did not finish」として報告する。本物の失敗が混ざった run
は、最初から notifier が直接報告する。判定がずれる場合 (片方だけ API エラーなど)
は、表が二度書き換えられることはあっても、黙って失われることはない。

## 手で再実行が必要な場合

- 2 回目の attempt でもランナーが付かなかったとき。
- 本物の失敗が混ざっていたとき。
- `classify` が API エラーなどで判定できなかったとき (Actions の Summary に理由が出る)。
- `rerun` job が失敗したとき (待ち時間切れ、gate の status が見つからない)。gate の
  run (status の Details から開ける) を再実行してください。

`gh run rerun <run-id> --failed` で再実行してください。run が完了する前に実行すると
「already running」で失敗します。
