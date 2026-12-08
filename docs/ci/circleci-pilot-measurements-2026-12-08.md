# CircleCI pilot Phase 0–3 measurements (2026-12-08)

この資料は、GitHub Actions の実測を CircleCI pilot の候補選定に使うための
measurement supplement です。既存の required check、ruleset、release/publish、
auto-merge の挙動は変更しません。CircleCI の実行をこの調査から起動したり、
請求設定を変更したりしていません。

## Scope と再現方法

- baseline: `origin/dev` `3eebd026454854f90df19950a43a6873f3e6fd7b`
- workflow inventory: `.github/workflows` の YAML 102 本、GitHub API inventory
  115 workflow（dynamic workflow を含む）
- 7日窓: 2026-12-02T00:00:00Z–2026-12-08T23:59:59Z。12月8日は取得時点までの
  partial day。run metadata は日次・1000件 cap 検出時の半日/時間分割で全件取得。
- run metadata: 5,927 runs、API error 0
- jobs: 各 workflow の最近の completed run を最大1つ選び、`filter=all` で attempts
  を含めてページング。90 sampled runs / 301 job records。これは全 runs の jobs
  ではなく、representative sample である。
- 再現コマンド:

  ```bash
  python scripts/collect_github_actions_metrics.py \
    --repo ayutaz/piper-plus \
    --since 2026-12-02T00:00:00Z \
    --until 2026-12-08T23:59:59Z \
    --jobs-per-workflow 1 \
    --checkpoint /private/tmp/piper-plus-circleci-7d.checkpoint.json \
    --output /private/tmp/piper-plus-circleci-7d.json
  ```

  `gh` の credential store を使い、token を引数・出力・checkpoint に書かない。
  checkpoint は API 中断後の再開用である。collector は run metadata と sampled
  jobs を分離し、job endpoint は `filter=all` を指定する。

## 7日 run の候補順位

`run_started_at → updated_at` の workflow elapsed と run 数から、観測 total elapsed
（単純な候補順位であり、CircleCI credits の予測ではない）を出した。Required Gate
のような orchestration workflow は下表の順位から除外した。

| 候補 | runs | median elapsed | observed total | 判断 |
|---|---:|---:|---:|---|
| CI | 129 | 1,852 s | 120.1 h | 高 ROI だが matrix/Docker/required 境界が広く、Phase 0 の直接移行は不可 |
| Build All Platforms | 109 | 1,250 s | 96.5 h | Linux/Windows/macOS と release artifact の境界を分割できるか要調査 |
| CodeQL | 131 | 1,261 s | 88.1 h | security toolchain / permissions の差が大きく pilot 候補外寄り |
| Runtime Parity Deep | 100 | 1,301 s | 74.8 h | model/data と長時間 job の再現性を確認してから候補化 |
| Multi-Runtime RTF | 83 | 1,617 s | 67.4 h | benchmark/model input があり、初回 pilot の scope として大きい |
| Scripts Tests | 130 | 519 s | 66.2 h | Linux x86・単一 job・release secret 不要で最初の pilot 候補 |
| Docker Build and Push | 66 | 2,106 s | 49.4 h | push/publish/cache/provenance 境界があり、初回移行対象外 |

`Required Status Check Gate` は 2,384 runs、median 20 s、observed total 143.1 h
だったが、required status orchestration であって compute workload として数えない。
`PR metadata`、`Lint and gates` も required/gate の責務を持つため、直接移行候補の
run-hour と混ぜない。

## Sampled jobs の queue / runtime

| 指標 | 値 | 解釈 |
|---|---:|---|
| job records | 301 | 90 runs の representative sample |
| runner_name あり | 162 | 実行 runner を観測できた job |
| runner_name なし | 139 | queued/skipped/未開始を含む。occupancy から除外 |
| completed / queued | 300 / 1 | current-day の right-censored は別扱い |
| queue proxy mean / p50 / p95 | 6,424 / 8,431 / 9,956 s | `created_at → started_at`。workflow scheduling を含み、runner-ready queue ではない |
| runtime mean / p50 / p95 | 223 / 96 / 539 s | runner_name あり、conclusion が null/skipped でない job の `started_at → completed_at` |
| active runner seconds | 36,113 s | sampled jobs の実行時間合計 |
| sample occupancy proxy | 0.196 | sampled job の active seconds / sample wall。GitHub runner pool occupancy ではない |
| cache hit | unavailable | compact job record に cache step bytes/hit を保存していない |

GitHub の created→started は「workflow ready → runner ready」だけを観測しない。
`needs`、concurrency、max-parallel、runner-ready timestamp はこの API data から分離
できないため、純粋な runner queue として CircleCI と比較しない。

## CircleCI credits / budget scenarios

公式 price list（2026-10-08 更新）では x86 Docker が small 5、medium 10、large 20
credits/min。credits は秒単位で消費され、1分未満を1分へ切り上げない。

- Scripts Tests の sampled runtime p50 96 s を単一 CircleCI job と仮定した場合:
  small 約8 credits、medium 約16、large 約32。install/cache/image 差は未計測。
- GHA `Scripts Tests` 130 workflow runsを同じ1 jobへ単純写像した場合:
  p50 96 s → small 約1,040、medium 約2,080、large 約4,160 credits/7日。
  これは migration cost の見積りではなく、matrix/取消し/trigger 差を無視した
  上限寄りの scenario である。
- Free organization の included allotment は network 1 GB、storage 2 GB-month。
  network/storage 超過と self-hosted runner の network は別料金要素で、cloud Docker
  の network bytes が0 creditsでも bytes の計測自体は必要。cache hit/miss、image
  pull、artifact、network、storage の実測値はまだ無い。

公式資料:

- [CircleCI price list](https://circleci.com/pricing/price-list/)
- [Plans and credits](https://circleci.com/docs/guides/plans-pricing/plan-performance/)
- [Using credits](https://circleci.com/docs/guides/plans-pricing/credits/)
- [Persisting data: network/storage](https://circleci.com/docs/guides/optimize/persist-data/)
- [CircleCI Usage API](https://circleci.com/docs/api/v3)

Usage API は org ごとに 10 calls/min の制限がある。認証無し public API では
project pipeline の read-only 状態は確認できるが、Free plan remaining credits、
plan settings、billing は確認できない。

## Phase 0–3 conclusion / gaps

1. **Phase 0**: Actions inventory と run metadata は取得できた。GitHub workflow run
   は orchestration と compute を混ぜるため、`Required Status Check Gate` を候補から
   除外した。
2. **Phase 1**: 初回 eligible candidate は `Scripts Tests`。Linux x86、single job、
   test results のみ、release secret/context なしという boundary を保てる。
3. **Phase 2**: `CI`、`Build All Platforms`、`CodeQL` は observed hours が大きいが、
   matrix、Docker、security permission、artifact/provenance を含むため後段候補。
4. **Phase 3**: CircleCI は explicit manual opt-in の比較 job のみ。required status、
   release/publish、auto-merge、branch ruleset には接続しない。

未計測・未確定:

- 30日 run metadata の date-split 収集は別 checkpoint で進行中。30日 jobs 全件は
  API budget 上できないため、7日代表 sample と混同しない。収集完了値は
  2026-11-09T00:00:00Z–2026-12-08T23:59:59Z の 11,892 runs、115 workflows、
  API errors 0 である（12月8日は取得時点までの partial day）。
- CircleCI Linux 実測、同一 SHA checkout、test count/skip、credit/network/storage、
  cache hit、artifact size は pilot の単一 opt-in 実行後にのみ確定する。
- `circleci` CLI は環境に未導入。Dashboard/official CLI semantic validation と
  authenticated trigger はこの調査では実施しない。
- GitHub run metadata の run elapsed は job 並列性を表さない。jobs の全件取得、
  runner-ready queue、cache hit は別の authenticated/usage data が必要。
