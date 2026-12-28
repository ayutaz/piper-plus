# dev への push で動かす workflow

dev への push で動く workflow を、その workflow が検査する入力が変わったときだけに絞る決まりと、
dev の run をキャンセルしない理由をまとめます。PR で減らした組み合わせを dev の push で回す決まりは
[pr-vs-dev-matrix.md](pr-vs-dev-matrix.md)、キャッシュを dev でだけ保存する決まりは
[actions-cache.md](actions-cache.md) を参照してください。

## 背景

GitHub Actions の無料プランで同時に動く job は約 20、うち macOS は 5 までです。2026-12-17 までの
7 日間に、dev への push は 2,120 の run を起こし、その 45% は次のマージでキャンセルされていました。

12 の workflow (`ci`、`codeql`、`consumer-contracts`、`contract-gates-extended`、
`model-card-generation`、`parity-hub`、`python-license`、`release-drafter`、`runtime-parity-deep`、
`scorecard`、`scripts-tests`、`security-audit`) は、dev の push に paths がありませんでした。
2026-12-10〜17 の dev の push 47 回すべてで、この 12 本が動いていました (paths のある
`python-tests` は 23 回、`rust-tests` は 13 回)。docs だけのマージでも約 25 job (macOS 4) が動き、
PR の job から runner を奪っていました。

## 決まり

- **dev の push は、PR を起動するファイルでは必ず起動する。** PR は matrix の一部だけを回し、
  残りは dev の push で回すためです。PR に paths がある workflow は、dev の push に同じ paths を
  付けます。PR の paths を変えたら、push の paths も同じに変えます。
- **PR に paths が無く、job を `changes` filter で選ぶ workflow** (`ci.yml`、`codeql.yml`) は、
  dev の push の paths を「job の `if:` が読む filter の和集合」にします。PR は必ず起動します
  (`ci.yml` の `ci-required` は required check)。dev の push では、どの job も選ばれない push で
  起動しても、毎回走る job が PR と同じことを繰り返すだけだからです。
  - `ci.yml` で毎回走る `release-contract` と `wasm-onnx-contract` は、自分の script と test の
    ファイルを paths に入れます。それらのテストが読むほかのファイル (release の workflow など) は、
    すべての dev の push で `tests/scripts` を全部回す `scripts-tests.yml` が見ます。
- **paths を付けずに、すべての dev の push で動かす workflow は次だけにする。**

  | workflow | 理由 |
  |---|---|
  | `release-drafter.yml` | マージされた PR ごとに、リリースノートの下書きを更新する |
  | `scorecard.yml` | OpenSSF の推奨は default branch の push ごとの実行。公開スコアと code scanning の alert を今の dev に合わせる。1 job |
  | `scripts-tests.yml` | gate のテストはリポジトリ中のファイル (workflow、manifest、docs) を読むので、どのマージでも落ちうる |
  | `lint-gates.yml` / `pre-commit.yml` / `sbom.yml` | この変更では見直していない |

- **`security-audit.yml` は、依存のファイルが変わった push と、毎日の schedule で動かす。**
  push は PR と同じ paths (lockfile / manifest / Dockerfile) で、全部の ecosystem を監査します。
  変わっていない lockfile を監査しても結果は同じです。変わっていない依存に新しい advisory が
  出たときは、毎日 03:00 UTC の schedule (以前は毎週月曜) が見つけます。
- **`runtime-parity-deep.yml`** は、PR と同じ paths に、全 dump が読むテスト用モデル
  (`test/models/multilingual-test-medium.onnx` と `.onnx.json`) を PR と push の両方で足しました。
  テストだけの変更や学習コードの変更では、PR でも dev の push でも動きません
  (dump は phoneme ID を読むので、出力が変わらない)。#1442 で、E2E のケースが使う
  `src/wasm/g2p`、`tests/fixtures/onnx_io_kinds/**`、`test/models/zero-shot-test.onnx` (と `.onnx.json`)、
  `docs/spec/onnx-compat-matrix.toml`、`scripts/onnx_parity_driver.py`・`scripts/onnx_compat_report.py`、
  `nltk-data` の action と `scripts/fetch_nltk_data.py` を PR と push の両方の paths に足しました。
- **`public-base-runtime.yml`** は PR と同じ paths で起動し、dev の push と dispatch でだけ公開モデル
  4 つを追加で合成します (PR は base だけ)。モデルの取得は push ごとに prepare の 1 回 (約 220 MB) です。
- **`onnx-released-runtime.yml`** (#1442) は PR と同じ paths の push と、毎週月曜の schedule で動きます。
  各ランタイムの新しい release は、このリポジトリの commit 無しに結果を変えるためです。

### workflow ごとの dev の push

| workflow | 以前 | 今 |
|---|---|---|
| `ci.yml` | すべての push | job を選ぶ filter の和集合と、毎回走る 2 job の入力 |
| `codeql.yml` | すべての push (`filter` job だけで終わることが多い) | 言語別 filter の和集合。schedule は全部の言語 |
| `consumer-contracts.yml` / `contract-gates-extended.yml` / `model-card-generation.yml` / `parity-hub.yml` / `python-license.yml` | すべての push | PR と同じ paths |
| `runtime-parity-deep.yml` | すべての push | PR と同じ paths (テスト用モデルを足した) |
| `onnx-released-runtime.yml` | (新設、#1442) | PR と同じ paths (exporter・`onnx_io_kinds`・判定に使う script と契約)。毎週月曜の schedule と dispatch も |
| `build-linux-armv7.yml` | dev への push (新設) | PR の paths (ARMv7 固有のファイルだけ) に `src/cpp/**`・`cmake/**`・`VERSION` を足したもの。一般の C++ の変更は PR では回さず、ここで検証する |
| `security-audit.yml` | すべての push、毎週の schedule | PR と同じ paths、毎日の schedule |
| `release-drafter.yml` / `scorecard.yml` / `scripts-tests.yml` | すべての push | 変えていない |
| `kotlin-g2p-ci.yml` | `android/piper-plus-g2p/**`、C++ と G2P の data | PR と同じ paths に `android/piper-plus/**` と root の Gradle 設定を足した。`changes` filter が、変わったモジュール (`:piper-plus-g2p` の job か `:piper-plus` の `tts-unit-tests`) を PR と dev の push で同じように選ぶ (#1416) |

2026-12-03〜17 の dev の push 148 回の変更ファイルを、`scripts/ci_job_matrix.py` (paths と
`changes` filter を当てはめた静的な展開) で数えた job 数:

| | 合計 | Linux | macOS | Windows |
|---|---|---|---|---|
| 上の 12 workflow (変更前) | 7,043 | 5,639 | 702 | 702 |
| 上の 12 workflow (変更後) | 3,316 | 2,410 | 453 | 453 |
| 全 workflow (変更前) | 13,435 | 9,806 | 1,939 | 1,690 |
| 全 workflow (変更後) | 9,708 | 6,577 | 1,690 | 1,441 |

docs だけの push (`README.md`、`CHANGELOG.md`、`docs/guides/**`) は、47 job (macOS 4) から
8 job (macOS 1、`scripts-tests`) になります。

`dev-failure-notifier.yml` の一覧は、`push: dev` か `schedule` を持つ workflow から導出されます。
paths の有無は見ないので、一覧は変わりません ([dev-failure-notifier.md](dev-failure-notifier.md))。
`onnx-released-runtime.yml` (#1442) は `push: dev` と `schedule` を持つので一覧に入り、required gate の
`workflow_run` の一覧にも入ります (PR でも動くため)。
`required_status_check_gate.yml` は dev と main の push を見ないので、影響はありません。

## dev の run はキャンセルしない

キャッシュは dev でだけ保存します。保存の多くは job の最後 (`Swatinem/rust-cache` と
`setup-uv` の post step、`go-cache` / `npm-cache` の `mode: save`) にあります。
`cancel-in-progress: true` の workflow では、マージが続くと前の dev の run が途中でキャンセルされ、
キャッシュが一度も保存されないことがありました。

そのため、キャッシュを保存する workflow は、dev の run をキャンセルしません。

```yaml
concurrency:
  group: ${{ github.workflow }}-${{ github.head_ref || github.ref }}
  cancel-in-progress: ${{ github.ref != 'refs/heads/dev' }}
```

PR やほかの ref では、古い run をこれまでどおりキャンセルします。この変更で書き換えたのは
`ci`、`codeql`、`consumer-contracts`、`python-license`、`runtime-parity-deep`、`scripts-tests` です。
`security-audit` は以前から PR だけキャンセルしていました。キャッシュを保存しない workflow
(`contract-gates-extended`、`model-card-generation`、`parity-hub`、`scorecard`) は、キャンセルを
続けます。新しい push の run が古い run の確認を含むので、途中の run を捨てても失うものはありません。

### runner の使い方との釣り合い

- **同時に動く dev の run は増えない。** GitHub は concurrency group ごとに、動いている run 1 本と
  待っている run 1 本だけを持ちます。新しい push が来ると、待っていた run はキャンセルされて
  入れ替わります。dev の run が溜まって runner を埋めることはありません。以前も、キャンセルの
  直後に新しい run が同じ runner の数を使っていました。
- **runner の合計時間は増える。** 以前は途中で止めていた run を最後まで回します。代わりに、
  上の paths で、そもそも起動する dev の run が減ります。
- **dev の最新の結果が出るのは遅くなる。** 新しい push の run は、動いている run が終わるまで
  待ちます。待つのは同じ workflow の dev の run だけで、PR の run は待ちません。
- **キャッシュを保存しないのは損が大きい。** PR は dev のキャッシュを復元します。dev で保存
  されないと、PR が毎回ダウンロードと build をやり直し、レジストリの rate limit にも当たります
  ([actions-cache.md](actions-cache.md))。

キャッシュを保存する残りの workflow (`python-tests`、`rust-tests`、`go-ci`、`csharp-ci`、`lint-gates`、
`pre-commit`、`sbom`、`trivy-container-scan`、`wasm-build` など 19 本) も、あとから同じ形にしました。
`deploy-webassembly-demo` は PR では起動せず、run はすべて dev のもの (push、`workflow_run`、
`workflow_dispatch`) なので、`cancel-in-progress: false` にしています。GitHub の Pages 用の雛形と
同じで、動いている deploy を最後まで終わらせ、待っている最新の run がそのあとに続きます。
例外の一覧 (`STILL_CANCELLING`) はありません。

## 検査

`tests/scripts/test_dev_push_triggers.py` が次を検査します。

- paths の無い dev の push を持つ workflow が、`EVERY_DEV_PUSH` (理由付き) と一致する。
- PR と dev の push の両方に paths がある workflow で、PR を起動する tracked ファイルが、dev の
  push も起動する。以前からの例外は `KNOWN_PUSH_GAPS` に載せる。
- `ci.yml` と `codeql.yml` の dev の push の paths が、job の `if:` が読む filter の全ファイルを含む。
- docs だけの push は `EVERY_DEV_PUSH` の workflow しか起動しない。
- キャッシュを保存する workflow (自分か、呼び出す reusable workflow で保存するもの) が、dev の push
  で `cancel-in-progress` を false にする。例外は認めない。

PR と同じ paths を push にも書くとき、YAML のアンカーは使わず、一覧をそのまま並べます。ほかの
workflow (`python-tests.yml` など) と同じ書き方で、上の検査がずれを見つけます。

## workflow が呼ぶもの・テストが開くもの

paths のある workflow は、次のファイルも paths に入れます (#1113)。PR と dev の push の両方に
入れ、`changes` filter で job を選ぶ workflow (`ci.yml` など) では、その job の `if:` が読む
filter にも入れます。

- job が呼ぶもの: `uses: ./...` の composite action と reusable workflow、`run:` で呼ぶ `*.sh`、
  `tools/*.py`、`scripts/*.py`。呼んだ composite action や reusable workflow がさらに呼ぶものも
  含みます (例: `ort-cache` action が呼ぶ `scripts/install_onnxruntime_nuget.sh`)。
- ランタイムのテストが開くファイル: contract の fixture、テスト用モデル、golden など。どの
  テストをどの workflow (または `ci.yml` の job) が回すかは `docs/spec/test-trigger-map.toml`
  に書きます。

`scripts/check_helper_fixture_triggers.py` が検査し、`scripts-tests.yml` が毎 PR で回す
`tests/scripts/test_check_helper_fixture_triggers.py` が、漏れがあると落ちます。
`workflow_dispatch` / `schedule` / tag だけで動く job と step、呼ぶ側の `with:` で外れる step
(`build-piper.yml` の `if: inputs.e2e == 'japanese'` など) は対象外です。paths に入れない
理由があるものは、`docs/spec/test-trigger-map.toml` の `[[exemptions]]` に理由つきで書きます。
Docker の `COPY` 元の例外 (`tests/scripts/test_docker_workflow_paths.py`) も同じ表に置きます。
`scripts/check_trigger_coverage.py` が見る gate の script とその入力は、そちらの検査に任せます。
