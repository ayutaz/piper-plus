# job の timeout-minutes

`timeout-minutes` の無い job は、GitHub の既定の 360 分まで動きます。テストや
ダウンロードが止まると、runner を最大 6 時間ふさぎます。free plan では同時に 20 job
(macOS は 5) しか動かないので、ほかの PR の job が待たされます。その job を待つ必須の
ゲート (`ci-required` など) も終わりません。

2026-12-17 の時点で、PR か dev の push で起動する workflow に、timeout の無い job が
44 個ありました。すべてに `timeout-minutes` を付けました。

## 決まり

- PR か dev の push で起動する workflow の job と、その workflow が呼ぶ reusable workflow の
  job には、すべて `timeout-minutes` を付ける。`if:` が schedule や tag でしか真にならない
  job も、同じファイルにあれば付ける。
- 値は、実測の所要時間の p95 の 2〜3 倍を目安にする。新しく付けるときは 10 分以上にする
  (以前からある 5 分の小さな job はそのまま)。build の重い job は、キャッシュが空のときを
  考えて、多めにする。
- reusable workflow は、`inputs.timeout-minutes` (`type: number`、既定値つき) で受けて、
  `timeout-minutes: ${{ inputs.timeout-minutes }}` と書く (`_build-test-cpp.yml`、
  `build-piper.yml`)。呼ぶ側の job (`uses:`) には `timeout-minutes` を書けない。

`tests/scripts/test_job_timeouts.py` が、これを検査します。例外は `NO_TIMEOUT` に理由付きで
載せます (今は空です)。

## 付けた値

実測は 2026-12-17 に、各 workflow の直近の完了した run (最大 25 本、成功と失敗) の job
から取りました。キャッシュが効いた run がほとんどです。

| job | p95 / 最大 (分) | timeout (分) |
|---|---|---|
| `python-tests` の `test` (macOS / Ubuntu / Windows) | 18.1 / 20.9 (macOS) | 60 |
| `rust-tests` の `test` | 11.1 / 11.7 (macOS) | 45 |
| `rust-tests` の `build` | 5.1 / 7.9 | 30 |
| `rust-tests` の `check` / `clippy` | 2.0 / 2.1 | 20 |
| `rust-tests` の `wasm-test` / `fmt` | 1.2 / 0.4 | 15 / 10 |
| `build-piper.yml` の `build` (`inputs.timeout-minutes` の既定値) | 12.7 / 13.2 (辞書テスト用) | 45 |
| `trivy-container-scan` の `scan` / `scan-trials` | 20.0 / 22.9 (python-inference) | 60 |
| `trivy-container-scan` の `scan-heavy` | 6.8 / 6.8 | 30 |
| `docker-build` の `test-cpp-unit-tests` (`docker-test` から移した) | 9.9 / 10.2 | 30 |
| `security-audit` の `trivy-docker-scan` | 6.5 / 8.9 | 30 |
| `security-audit` の `cargo-audit` (計測はキャッシュ miss で cargo install していたとき。今はビルド済みを入れる) | 3.3 / 3.4 | 20 |
| `deploy-webassembly-demo` の `build` / `deploy` | 3.6 / 2.3 | 30 / 15 |
| `public-api-diff` の `rust-public-api` | 3.7 / 3.8 | 20 |
| `g2p-rust-ci` の `test-features` | 2.2 / 2.5 | 20 |
| `wasm-build` の `wasm-test` | 3.8 / 4.0 | 15 |
| `test-hf-space` | 1.8 / 1.8 | 15 |
| `sbom` の `aggregate` (tag だけ) | — | 15 |
| `release-shared-lib` の `release` (tag だけ) | — | 30 |
| ほかの小さな job (paths-filter、summary、`ci-required`、audit、lint、publish-pypi-stub など) | 1 分未満 | 10 |
