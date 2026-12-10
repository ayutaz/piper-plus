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

機械可読 artifacts: [workflow inventory](circleci-workflow-inventory-2026-12-08.csv)、
[7/30日 workflow aggregates](circleci-workflow-aggregates-2026-12-08.csv)、
[7日 sampled job aggregates](circleci-job-sample-aggregates-2026-12-08.csv)。inventory は
`on` を文字列として扱う PyYAML loader で、trigger、runner、matrix、needs、
concurrency、cache、platform constraints を抽出する。
CSV の再生成は `scripts/export_circleci_phase0_artifacts.py` に同じ 7/30日 JSON を
渡して行う。CSV の p50/p95/mean は raw run metadata から再計算できる。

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

候補 family の優先順位は次のとおりである。

| family | benefit | complexity / security | parity / cache / parallel | required priority |
|---|---|---|---|---|
| Scripts Tests | 中。gate/helper の Linux 比較 | 低。secret/release なし | command parity 高、cache 低、single job | P0 pilot |
| Pre-commit / lint-gates | 中。短時間 gate の比較 | 低〜中。required status と分離 | step grouping、cache は未計測 | P1 |
| Python/Rust/Go/C#/WASM runtime tests | 高。主要 test minutes | 高。OS/matrix と native toolchain | matrix/cache parity が必要、並列度大 | P2 |
| Build/package/Docker | 高。長時間 runner minutes | 高。artifact/cache/provenance 境界 | Docker layer/cache、parallel build | P3 |
| Security/compliance | 高。CodeQL/SBOM/audit | 高。permissions・SARIF・証跡 | cache/secret/context 差を確認 | P3、pilot外 |
| Benchmark/model/RTF | 中〜高。長時間だが再現条件が重い | 高。model/data/license | model cache、parallel axis | P4、pilot外 |
| ARM/Windows/macOS | 中。coverage の維持 | 高。runner image/native toolchain | OS parity と resource class | P4、pilot外 |
| Release/publish/provenance | 高だが対象は限定 | 最高。OIDC/secret/attestation | artifact digest/required gate | pilot外、Actions正本 |

## 100k–400k credits/month scenarios

これは run 数ではなく **CircleCI credits/month の budget case** である。Scripts Tests の
Linux representative 105 runner seconds を equal-velocity reference にすると、x86
Docker の概算は small=8.75、medium=17.5、large=35 credits/job である。実際は秒精度と
credit rounding があるため丸め前の感度値であり、image pull、install、cache、network、
retry、無料枠は別である。

| credits/month | credits/day | jobs/month (small / medium / large) | jobs/day (small / medium / large) | unique PR/month R=3 / R=5 (small) |
|---:|---:|---:|---:|---:|
| 100,000 | 3,333 | 11,429 / 5,714 / 2,857 | 381 / 190 / 95 | 3,810 / 2,286 |
| 200,000 | 6,667 | 22,857 / 11,429 / 5,714 | 762 / 381 / 190 | 7,619 / 4,571 |
| 300,000 | 10,000 | 34,286 / 17,143 / 8,571 | 1,143 / 571 / 286 | 11,429 / 6,857 |
| 400,000 | 13,333 | 45,714 / 22,857 / 11,429 | 1,524 / 762 / 381 | 15,238 / 9,143 |

`unique PR/month` は small の jobs を `R=3/R=5` revisions per PR で割ったもの。
Medium/large は同じ式で jobs/month を割る。30並列の throughput ceiling は budget と
独立して `30 × 1,440 / critical_path_minutes` jobs/day である。

| critical path | 30並列 jobs/day | jobs/month (30日) |
|---:|---:|---:|
| 105 s reference | 24,686 | 740,571 |
| 210 s | 12,343 | 370,286 |
| 420 s | 6,171 | 185,143 |

Speed-vs-credit break-even は small の 8.75 credits/job を基準にすると Medium は
`≤52.5 s`、Large は `≤26.25 s`。つまり resource class を上げても速度がこの閾値を
下回らなければ credits/job は減らない。感度は次のとおりである。

| runner time variant | seconds/job | small / medium / large credits |
|---|---:|---:|
| faster (-25%) | 78.75 | 6.56 / 13.13 / 26.25 |
| equal reference | 105 | 8.75 / 17.5 / 35 |
| conservative (+25%) | 131.25 | 10.94 / 21.88 / 43.75 |
| conservative (+50%) | 157.5 | 13.13 / 26.25 / 52.5 |

GHA→CircleCI を pilot で複製する間は **cost reduction は 0**。完全移行して初めて、
1 shifted job あたり GHA の 105 runner seconds を削減できる（GHA の redemption price、
matrix expansion、retry、cancelled job は未確定）。network は `jobs × bytes/run`、
storage は retention footprint × retention days であり、今回 bytes は未計測。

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

## CircleCI official rates / non-compute charges

公式 price list（2026-10-08 更新）では x86 Docker が small 5、medium 10、large 20
credits/min。credits は秒単位で消費され、1分未満を1分へ切り上げない。

- Scripts Tests の Linux representative runtime 105 s を単一 CircleCI job と仮定した場合:
  small 約9 credits、medium 約18、large 約35。install/cache/image 差は未計測。
- GHA `Scripts Tests` 130 workflow runsを同じ1 jobへ単純写像した場合:
  105 s → small 約1,138、medium 約2,275、large 約4,550 credits/7日。
  これは migration cost の見積りでも上限でもなく、matrix/取消し/trigger、retry、
  CircleCI queue/cache 差を無視した illustrative scenario である。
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

- 30日 run metadata の date-split 収集は完了した。30日 jobs 全件は API budget 上
  できないため、7日代表 sample と混同しない。収集完了値は
  2026-11-09T00:00:00Z–2026-12-08T23:59:59Z の 11,892 runs、115 workflows、
  API errors 0 である（12月8日は取得時点までの partial day）。
- CircleCI Linux 実測、同一 SHA checkout、test count/skip、credit/network/storage、
  cache hit、artifact size は pilot の単一 opt-in 実行後にのみ確定する。
- `circleci` CLI は環境に未導入。Dashboard/official CLI semantic validation と
  authenticated trigger はこの調査では実施しない。
- GitHub run metadata の run elapsed は job 並列性を表さない。jobs の全件取得、
  runner-ready queue、cache hit は別の authenticated/usage data が必要。
