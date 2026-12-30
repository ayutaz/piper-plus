# PR と dev で回す matrix

GitHub Actions の無料プランで同時に動く job は、全体で約 20、うち macOS は 5 までです。
2026-12-17 05:00Z には、open PR 10 件で未完了の job が 578 個あり (Linux 417、macOS 92、
Windows 52)、動いていたのは 17 個でした。待ちが長いと、macOS の job が runner の割り当て前に
cancel され、PR の CI が赤くなっていました。

そのため、PR (pull_request event) では macOS と Windows を代表の 1 構成だけにし、Linux も
代表の版と、PR が変えたものに関係する job だけにします。全部の組み合わせは dev への push で
回します (例外: `python-tests` / `g2p-python-ci` / `rust-tests` の `piper-plus-python build` の
macOS の Python の版は、dev の push でも代表の 3.13 だけにし、ほかの版は毎晩の schedule で回す。
下の「[macOS の Python の版は毎晩の schedule で回す](#macos-の-python-の版は毎晩の-schedule-で回す)」)。
dev の push や schedule で回る組み合わせが失敗すると、
[dev-failure-notifier](dev-failure-notifier.md) が 1 件の Issue (`[ci-failure] dev CI failures`)
の表に載せます。PR で見えなかった組み合わせの失敗は、マージ後にこの Issue で気づく、
という前提です。同じリポジトリから dev への PR では、Linux の job の一部を GitHub Actions ではなく CircleCI で回します (下の「[Linux の job の一部を CircleCI で回す](#linux-の-job-の一部を-circleci-で回す)」)。

## 決まり

- PR では、matrix の macOS / Windows を代表の 1 構成だけにする。代表は、プロジェクトの
  基準版 (Python は 3.13、Rust は stable) か、リリースが使う runner (C# は `macos-15`) にする。
- 版の matrix は、PR では最小の版、基準の版 (Python は 3.13)、最新の版を残し、間の版は dev の
  push で回す。Rust の MSRV job、Debian の bullseye (glibc の下限) と trixie も残す。
- 言語の処理系の版のうち、上流のリリースで勝手に変わる版 (Go の `stable`) と、パッケージが
  宣言する下限より新しい major (Node 26。`engines.node` は `>=24.0.0` で上限が無い) は、dev の
  push だけで回す。PR は固定した版 (Node は engines の下限の `24.x`、Go は `src/go/.go-version`)
  で回す。上流のリリースだけで PR が赤くなるのを避け、dev で落ちたら
  [dev-failure-notifier](dev-failure-notifier.md) の Issue で気づく (#1105)。`lts/*` のように
  版が勝手に動く指定は使わない (`tests/scripts/test_node_go_ci_versions.py`)。
- ランタイムごとの job を並べた workflow (benchmark、公開 base の推論、CodeQL、依存の監査、
  Docker image) は、PR では変わったランタイムの job だけを回す。共通のファイル (workflow 自身、
  script、fixture) が変わったときは全部回す。
- 中身が同じ job が 2 つあるときは、PR では片方にする (`cargo check` は `clippy` が同じ build を
  する)。数秒の検査を matrix で並べた workflow は、1 job の step にまとめる (parity-hub、
  sync-gates)。Required Status Check Gate は workflow が 1 本終わるたびに起動して runner を待つので、
  workflow の本数がそのまま gate の待ちになる。
- 結果がマージを決めない workflow (全 step が `continue-on-error`、警告だけ) と、ほかの workflow
  と同じ build だけをする workflow は、PR では回さず dev の push で回す (下の「PR では回さない
  workflow」)。
- OS に依存するコード (ネイティブ build、macOS の依存解決など) を持つランタイムは、各 OS の代表を
  最低 1 つ残す。ただし macOS の代表は、PR では macOS に固有の入力 (その job の挙動が macOS で
  変わりうるファイル) が変わったときだけ回す (下の「[macOS は macOS の入力が変わった PR だけで回す](#macos-は-macos-の入力が変わった-pr-だけで回す)」)。
  ランタイムのテストの Windows の代表も同じく、Windows に固有の入力が変わったときだけ回す (下の
  「[Windows は Windows の入力が変わった PR だけで回す](#windows-は-windows-の入力が変わった-pr-だけで回す)」)。
  C++ の Windows Debug (`ci.yml`) と `tests/scripts` の Windows は毎回回す。
  例: #1263 の「macOS で韓国語 G2P が動かない」は macOS の Python テストでしか見つからないが、
  原因は依存 (python-mecab-ko) なので、依存の宣言と lock を macOS の入力に入れている。
- リポジトリのファイルを読んで比べるだけの gate は、PR では Ubuntu と Windows で回す。Windows は
  CRLF の checkout、既定の文字コード (cp1252)、パス区切りが違う。macOS は Ubuntu と同じ POSIX / LF
  なので、dev の push だけにする。
- macOS の Python の版の総当たりは、dev の push でも回さない。`python-tests.yml`・
  `g2p-python-ci.yml`・`rust-tests.yml` (`piper-plus-python build`) の macOS は、PR と dev の push で
  代表の 3.13 だけを回し、ほかの版は毎晩の schedule と dispatch で回す (下の「[macOS の Python の版は毎晩の schedule で回す](#macos-の-python-の版は毎晩の-schedule-で回す)」)。
  Ubuntu と Windows の版、macOS の 3.13 以外の job は、これまでどおり dev の push で全部回す。
- PR で減らした組み合わせは、dev の push (同じ paths) で必ず回す (上の macOS の Python の版は毎晩の schedule)。dev の push の paths の決め方は
  [dev-push-triggers.md](dev-push-triggers.md) を参照する。PR でしか動かない workflow の
  matrix を減らすときは、同じ paths の `push: branches: [dev]` を足す。足したら
  `dev-failure-notifier.yml` の一覧にも workflow 名を足す (`tests/scripts/test_dev_failure_notification_policy.py`
  が導出した一覧との一致を検査する)。
- リリース用のビルド (Release Shared Library) は、PR ではリリースが持つファイル (C API、
  shared / iOS 用の CMake、G2P の FFI、パッケージ用の script) が変わったときだけ回す。
  ほかの C++ / CMake / G2P の変更は、dev の push で回す。

## PR ブランチで dev 限定の構成を回す

dev 限定の構成は、PR では回らないまま merge されることがありました
(#1345 の Android API 24、#1340 の Node 26)。そこで、PR か branch への push で起動する workflow には、すべて
`workflow_dispatch` を付けます。dispatch で起動すると、dev の push と同じ「全部回る」側に
なります (PR が変えたファイルにも依存しない。毎晩の schedule だけで回る macOS の Python の版も回す)。

```bash
gh workflow run kotlin-g2p-ci.yml --ref <pr-branch>
gh run list --workflow kotlin-g2p-ci.yml --branch <pr-branch> --event workflow_dispatch --limit 1
```

**規則:** 次の PR は、PR ブランチで `gh workflow run <workflow> --ref <pr-branch>` を実行して
緑を確かめ、その run の URL を PR 本文の Test Plan に書いてから merge する。

- dev 限定の構成 (この文書の表で「dev の push」にだけある組み合わせ) を足す・変える PR。
- その構成でしか動かない領域を触る PR: JNI と minSdk (Android API 24)、lockfile と Node の
  新版 (Node 26)、ロケール、Go の `stable`、Python の間の版、macOS / Windows の dev 限定の版。

書き方の決まり:

- 全部回す側は `github.event_name != 'pull_request'` で書く。`== 'push'` で書くと dispatch が
  PR の側になる。残っている `== 'push'` (dev への公開、baseline・cache の保存) は
  `tests/scripts/test_workflow_dispatch_coverage.py` の `PUSH_ONLY_SWITCHES` に理由と数を書く。
- dorny/paths-filter で job を選ぶ workflow は、dispatch で全部を選ぶ (`ci.yml` の
  `cpp-tests` / `npm-package-tests` は `github.event_name == 'workflow_dispatch' ||`、`codeql.yml`
  は schedule と同じく全言語)。dispatch の dorny は dev との差分を見るので、そのままでは PR と
  同じ選び方になる。
- dispatch で回らない job は、同じテストの `NOT_ON_DISPATCH` に理由を書く (PR の差分を読む
  Dependency Review、dev が公開した image の scan など)。
- `workflow_dispatch` を付けない workflow は `NOT_DISPATCHABLE` に理由を書く: tag の push で
  公開する `g2p-go-publish.yml` / `g2p-rust-publish.yml` / `npm-publish.yml` と、PR の本文や
  label を読む `pr-metadata.yml`。`workflow_call` だけの reusable workflow と、schedule /
  release / `workflow_run` だけの workflow は対象外。
- `docker-build.yml` の dispatch は、branch の image を GHCR に公開する (以前から)。PR の確認に
  使うのは、Docker の dev 限定の構成 (arm64) を変えた PR に限る。

## workflow ごとの対応

「PR」は 1 件の PR が全部のランタイムに触ったときに回る macOS / Windows の job です。

| workflow | job | PR | dev の push |
|---|---|---|---|
| `python-tests.yml` | `test` | Ubuntu 3.11 / 3.13 / 3.14。Windows 3.13 と macOS 3.13 は、それぞれ Windows / macOS の入力が変わったときだけ (下記) | Ubuntu / Windows × 3.11〜3.14、macOS 3.13 (以前は Ubuntu 3.13 だけだった)。macOS 3.11 / 3.12 / 3.14 は毎晩の schedule (下記) |
| `g2p-python-ci.yml` | `test` | Windows 3.13、macOS 3.13 は macOS の入力が変わったときだけ (下記) | Ubuntu / Windows × 3.11〜3.15、macOS 3.13。macOS 3.11 / 3.12 / 3.14 / 3.15 は毎晩の schedule (下記) |
| `rust-tests.yml` | `test` | Windows と macOS は、それぞれの入力が変わったときだけ (下記。Ubuntu は同じリポジトリの PR では CircleCI) | 3 OS |
| `rust-tests.yml` | `python-bindings` | Ubuntu 3.11 / 3.13 / 3.15。Windows 3.13 と macOS 3.13 は、それぞれの入力が変わったときだけ (下記) | Ubuntu / Windows × 3.11〜3.15、macOS 3.13。macOS 3.11 / 3.12 / 3.14 / 3.15 は毎晩の schedule (下記) |
| `rust-tests.yml` | `build` (CLI) | Linux だけ (`test` が macOS / Windows を回す) | 3 target |
| `g2p-rust-ci.yml` | `test` | Ubuntu stable / 1.88。macOS stable は crate の `Cargo.toml` と FFI の面、Windows stable は crate の `Cargo.toml` が変わったときだけ (下記) | 3 OS × 2 toolchain |
| `python-license.yml` | `wheel-consumer` | Ubuntu 3.11 / 3.13 / 3.14。macOS / Windows 3.13 はパッケージのファイル (下記) が変わったときだけ | Ubuntu 3.11〜3.14、macOS / Windows 3.11 / 3.13 (release の workflow_call も全部) |
| `csharp-ci.yml` | `build-and-test` | Ubuntu。Windows と `macos-15` は、それぞれの入力が変わったときだけ (下記) | `macos-latest` も足す |
| `ci.yml` | `cpp-tests` | Ubuntu Release / Debug、Windows Debug、macOS Release は macOS の入力が変わったときだけ (下記) | 3 OS × 2 build type |
| `csharp-ci.yml` | `build-and-test` の CLI の publish (以前の `ci.yml` の `csharp-build`) | native RID 3 つ (`linux-x64` / `osx-arm64` / `win-x64`。`osx-arm64` / `win-x64` は `macos-15` / Windows が回るときだけ) | cross RID 3 つも足す |
| `go-ci.yml` | `unit-test` | Ubuntu。macOS と Windows は、それぞれの入力が変わったときだけ (下記) | 3 OS (Ubuntu は Go `stable` も) |
| `go-ci.yml` | `build` | Linux だけ (`unit-test` が macOS / Windows を回す) | 3 OS |
| `build-all-platforms.yml` | `build-matrix` | 回さない (下の「PR では回さない workflow」) | 3 OS |
| `test-multilingual-tts.yml` | build と E2E の 1 job | Ubuntu だけ、C++ の単体テストの build (`include-tests`) なし (下記) | 全 OS (push を新設)、Linux / macOS で `include-tests` |
| `scripts-tests.yml` | macOS の `tests/scripts` | シェルの入力が変わったときだけ (下記)、ほかは skipped | 3 OS |
| `g2p-wasm-ci.yml` | `test` | Ubuntu、Windows (Node 24) | macOS も足し、3 OS で Node 26 も回す |
| `cpp-tests.yml` | iOS toolchain smoke (macOS) / C API の example の compile | 読むファイルが変わったときだけ (下記) | (PR だけの workflow) |
| `release-shared-lib.yml` | `build-shared` ほか | リリースのファイルが変わったときだけ。Linux は毎回、macOS の `build-shared` と G2P の xcframework の job はそれぞれの macOS の入力が変わったときだけ (下記) | Windows も足す (push を新設、paths は以前の PR と同じ) |
| `contract-gates-extended.yml` | 比較 job | Ubuntu、Windows | macOS も足す |
| `sync-gates.yml` | `gates` | Ubuntu、Windows | macOS も足す |
| `swift-g2p-ci.yml` | `swift-test` | Xcode 16.4 (リリースの Xcode)。Swift のソース・テスト・manifest、FFI の面、テストが開く fixture が変わったときだけ (下記) | Xcode 16.0 (`swift-tools-version` の下限) と 26.3 (macos-15 で最新) も足す。16.4 の job で iOS simulator の `xcodebuild test` も回す (#1107、下記) |

Linux の job (PR が変えたファイルで決まる):

| workflow | PR | dev の push | カバレッジの根拠 |
|---|---|---|---|
| `python-tests.yml` | Ubuntu 3.11 / 3.13 / 3.14 | 3.12 も足す | 最小・基準・最新の版を PR で回し、3.12 は dev の push で回す |
| `g2p-python-ci.yml` / `rust-tests.yml` (`python-bindings`) | Ubuntu 3.11 / 3.13 / 3.15 | 3.12 / 3.14 も足す | 同上 |
| `python-license.yml` (`wheel-consumer`) | Ubuntu 3.11 / 3.13 / 3.14 | 3.12 も足す | 同上。依存の閉包は版で変わり OS では変わらないので、3.12 / 3.14 は Ubuntu だけで回す |
| `training-smoke.yml` (`training-smoke`) | Ubuntu 3.13 (基準の版) | 3.14 も足す (週 1 の schedule と workflow_dispatch も同じ) | CPU で前処理・学習・再開・多話者 base とその再開・FT・export・推論を通す 1 job (#1034 / #987)。train extra を lock なしで解決するので、上流の新しい版で壊れたことを週 1 の schedule でも見る。torch の CPU wheel の install を含めて 1 回が重く、版で変わるのは torch / Lightning / numba などの wheel と CPython の非互換で、PR が持ち込むものではないので、PR は基準の版だけにし、最新の版 (3.14) は dev の push で回す。dev 限定の 3.14 を変える PR は `gh workflow run training-smoke.yml --ref <pr-branch>` で確かめる。GPU (CUDA) の確認は CI では回さず、`scripts/gpu_smoke_check.sh` を GPU 機で人が回す |
| `rust-tests.yml` | `cargo check` を回さない | 回す | `clippy` が同じ `--workspace --all-features` の build を `-D warnings` でする。`build` は `clippy` を待つ |
| `go-ci.yml` (`docker-build`) | amd64 だけ | arm64 (QEMU) も足す | 同じ Dockerfile。arm64 は QEMU で最も遅い Go の job |
| `go-ci.yml` (`unit-test` / `integration-test` / `openjtalk`) | `src/go/.go-version` の Go (go.mod の minor) | Linux で Go `stable` も足す | go.mod の `go 1.26.0` は下限なので、新しい Go も対応範囲に入る。PR は固定した版で回す |
| `kotlin-g2p-ci.yml` (`instrumented-tests`) | API 34 (targetSdk、Gradle Managed Device の `pixel6api34`)。`android/**`、C API (`src/cpp/piper_plus.h`、`src/cpp/piper_plus_c_api.cpp`)、workflow 自身が変わったときは API 24 (minSdk) も (`changes` job の `minsdk`) | API 24 (minSdk) と API 35 (compileSdk、`pixel6api35`) も足す (workflow_dispatch も同じ) | emulator を起動する重い job なので、PR は targetSdk だけにする。AGP 8.7.3 の Gradle Managed Device は API 26 以下を受け付けないので、API 24 は SHA で pin した `reactivecircus/android-emulator-runner` で `connectedDebugAndroidTest` を回す (#1107)。各 job は自分の端末の結果に test case が 0 件なら失敗する (`tests/scripts/test_kotlin_g2p_l3_devices.py`)。JNI が求めるシグネチャ (#1393 の例外クラスの `(String)` コンストラクタ) は API 24 の ART でしか落ちず、PR の API 34 を通って dev で見つかったので、JNI と C API を変えた PR は API 24 も回す |
| `kotlin-g2p-ci.yml` (G2P の job と `tts-unit-tests`) | 変わったモジュールの job (`changes` filter で選ぶ)。`android/piper-plus/**` (TTS の `:piper-plus`) だけなら `tts-unit-tests` (`:piper-plus:testDebugUnitTest`) だけ、`android/piper-plus-g2p/**` と C++・G2P の data だけなら G2P の job だけ、共通のファイル (root の Gradle 設定、workflow、Gradle と NDK の action) なら両方 | PR と同じ選び方 (API 24 / 35 は上の行のとおり足す)。workflow_dispatch は全部 | `:piper-plus` の unit test は fake の bridge で動き、native を build しない (CMake の task も走らない)。G2P の native build・AAR・emulator は `:piper-plus` を build せず、`:piper-plus` の unit test は G2P の変更で結果が変わらない (#1416)。unit test が 1 件も回らなければ job は失敗する |
| `csharp-ci.yml` (`culture-de-de`) | Ubuntu で 1 job、de-DE (毎回) | 同じ | ほかの job は en-US か invariant culture で動き、`CultureInfo.InvariantCulture` を渡し忘れた数値の解析や書式 ("0.8" が 8 になる、#1236) を見つけられない。`LANG` / `LC_ALL` で `CurrentCulture` を de-DE にし、テストが起動する CLI のプロセスにも渡る。`PIPER_PLUS_EXPECT_CULTURE` で `CultureEnvironmentTests` が culture の効いていない runner を落とす。culture の不具合は OS に依存しないので Linux の 1 job だけ |
| `test-webassembly.yml` (`test-openjtalk-web`) | Node 24 (engines の下限) | Node 26 も足す | npm の本体 `piper-plus` も G2P パッケージと同じく新しい LTS で試す。coverage と build の artifact は Node 24 の job だけが上げる |
| `_build-linux-arm64.yml` (`test-arm64-tts` から呼ぶ) | Debian bullseye / trixie | bookworm も足す (release の `dev-build-all.yml` も全部) | glibc の下限と最新を PR で見る |
| `build-linux-armv7.yml` (`Build Linux ARMv7`、QEMU) | ARMv7 に固有のファイル (`cmake/linux-armv7-toolchain.cmake`、`cmake/OnnxRuntime.cmake`、`cmake/OnnxRuntimeArmv7.cmake`、`CMakeLists.txt`、`scripts/build_ort_armv7.sh`、workflow 自身と、それが動かす action・script・data) が変わったときだけ (以前は `src/cpp/**` と `cmake/**` の全部でも回っていた) | `src/cpp/**`、`cmake/**`、`VERSION` を足した paths (push を新設。以前は dev では `dev-build-all.yml` の dispatch と release でしか回らなかった)。release の `dev-build-all.yml` も全部 | 1 回 40 分超の QEMU の build で、2026-12-22〜24 の PR の Linux runner 分の 12.7% を占めていた。一般の C++ の変更は PR で `ci.yml` の `cpp-tests` と ARM64 / multilingual の TTS が build し、ARMv7 は dev の push で見る。dev の run は取り消さず (SDK のキャッシュを保存する)、待っている run だけを新しい push と入れ替える |
| `test-multilingual-tts.yml` / `test-japanese-tts.yml` / `test-arm64-tts.yml` | C++ の build に入るファイル (`src/cpp/**`、`CMakeLists.txt`、`cmake/**`、`VERSION`、`voices.json`、G2P の data、`build-piper.yml` が使う action と script) が変わったとき | 以前の PR と同じ `src/**` に CMake などを足したもの (`test-japanese-tts` は push を新設) | ほかのランタイムのファイルは C++ の CLI に入らない。CMake だけの変更は以前は PR で回っていなかった |
| `build-all-platforms.yml` | 回さない (以前は同上) | 同上 (以前は文書以外の全部の push) | PR の build は `test-japanese-tts.yml` / `test-multilingual-tts.yml` の Ubuntu と同じ `build-piper.yml` の Release build だった |
| `test-arm64-multilingual.yml` (PR だけ) | C++ の build に入るファイル (以前は `src/**`) | (PR だけの workflow) | Dockerfile の builder は全部のファイルを copy するが、build するのは CMake だけ |
| `runtime-parity-deep.yml` | 6 つの dump が build するコード (`src/python_run`、`src/rust`、`src/go`、`src/csharp`、`src/cpp`、CMake、`src/wasm/openjtalk-web`、E2E のケースが WASM の G2P に使う `src/wasm/g2p`)、ケースの fixture (`tests/fixtures/audio-corpus/**`、`tests/fixtures/onnx_io_kinds/**`) とそれが名指すテスト用モデル (`multilingual-test-medium`・`zero-shot-test` の `.onnx` と `.onnx.json`)、判定に使う `audio-parity-contract.toml`・`onnx-compat-matrix.toml`・`audio_parity.py`・`onnx_parity_driver.py`・`onnx_compat_report.py`、job が呼ぶ action と script (`nltk-data`・`fetch_nltk_data.py` など)。テストと `*.md` を除く | PR と同じ paths | 各 dump が fixture `onnx_compat_cases.json` の 44 ケースを全部合成し (timeout は python 25 分、rust・go・csharp 30 分、cpp 35 分、wasm 20 分)、`compare` (15 分) が `onnx_compat_report.py --require-all` でモデル × 検査 × ランタイムのセルを判定する。dump の無いランタイムのセルは未検証で失敗する。学習コードは fixture を作り直すときだけ音声を変え、そのときは fixture が変わる。CMake の変更は以前は PR で回っていなかった |
| `public-base-runtime.yml` (PR だけだった) | 変わったランタイムの推論 (共通ファイルなら 6 つ)。公開 zs-v1 base だけ。起動する paths は 6 つのランタイムが build・実行するファイル (`src/python_run`、`piper-plus-cli` が build する Rust の crate、`src/go`、`PiperPlus.Cli` と csproj が埋め込む G2P の辞書、`src/cpp` と CMake、`openjtalk-web/src` と `@piper-plus/g2p`) と、summarize が使う `audio_parity.py`・`audio-parity-contract.toml`・`onnx_compat_report.py`・`onnx_parity_driver.py`・`onnx-compat-matrix.toml`・`onnx_compat_cases.json` (これらは 6 つすべてを起動する)。各ランタイムのテスト・benchmark・`*.md` だけの変更では起動しない (以前は `src/go` と `src/cpp` だけで、Rust・C#・Python・WASM を変えても回らなかった、#1442) | 6 つ × (base + 固定 revision の公開モデル 4 つ: tsukuyomi zs-v1、v1.12 tsukuyomi (256 幅)、上流 amy-low、semaine)。dispatch も同じ。モデルは prepare で 1 回だけ落とし artifact で渡す (paths は PR と同じ) | `summarize --runtimes` が回ったランタイムの WAV を frames と `compare_pair` (sha256 か peak RMS + SNR) で python 基準に比べ、埋め込み (と semaine の sid) の検出力の対照を見る。dev の push / dispatch は `--public-models` で公開モデルも必須にし、`onnx_compat_report.py --require-all` でセルの表を step summary に出す (PR では呼ばない: base だけで、1 ランタイムだけのことが多く、比べる相手が無いセルが未検証になるため)。どのファイルがどのランタイムを起動するかは `tests/scripts/test_public_base_runtime_triggers.py` が Cargo の path 依存と csproj から導いて確かめる |
| `onnx-released-runtime.yml` (新設) | exporter とそれが書くもの (`export_onnx.py`、`convert_fp16.py`、`vits/**`、`tests/fixtures/onnx_io_kinds/**`、`onnx-io-signature.toml`)、job が呼び・開くファイル (`onnx_released_runtime.py`、`check_onnx_inputs.py`、`onnx_parity_driver.py`、`audio_parity.py`、`onnx_compat_report.py`、`audio-parity-contract.toml`、`onnx-compat-matrix.toml`、`onnx_compat_cases.json`、テスト用モデル、ORT の action と script) が変わったとき。Linux の 1 job | PR と同じ paths。ほかに毎週月曜の schedule と dispatch | 6 つのランタイムの公開済みの最新版 (PyPI・crates.io と release の binary・npm・NuGet・Go の module proxy・C++ の release asset) を入れ、HEAD の exporter が書く `onnx_io_kinds` のモデルと `zero-shot-test`・`multilingual-test-medium` (lang-ja) を合成し、今の Python ランタイムの frames と SNR に比べる。落ちたセルは `audio-parity-contract.toml` の `[[released_known_gaps]]` がランタイム・版・モデルを名指すときだけ既知の差とし、ほかの失敗と、入れられない・動かないランタイムは失敗にする。新しい release は commit 無しに答えを変えるので、schedule で見る |
| `cli-help-extract.yml` (PR と週 1 の schedule で動く) | CLI か canonical が変わったランタイムの help の取得 (sanitizer、その規則とテスト、workflow が変わったら 6 つ) | (dev の push では動かない。schedule と dispatch で 6 つ) | 各ランタイムの help は、そのランタイムの canonical (`docs/reference/cli-help/<runtime>.txt`) とだけ比べる。ランタイムどうしは比べない。`drift-check` は選ばれなかったランタイムを `NOT_RUN` とし、drift に数えない |
| `codeql.yml` | 変わった言語の解析 | 変わった言語 (以前と同じ)、schedule は全部 | 以前も変わっていない言語は step を飛ばしていた。runner を取らなくなっただけ |
| `security-audit.yml` | 依存のファイルが変わった ecosystem の監査 (共通ファイルなら全部) | 依存のファイルが変わったときに全部、毎日の schedule も全部 | `pip-audit` などは変わっていない lockfile を見ても結果が同じ。`trivy-docker` は全 event で Dockerfile の config scan だけを回し、image の build と scan は schedule と手動実行だけ (下記) |
| `docker-build.yml` | image ごとに、その image が copy・install するファイルか PR の検査が読むファイルが変わったときだけ build する。PR で中身を検査する python-inference (GPU)・webui・cpp-inference・cpp-dev はそのすべて、検査の無い python-inference の CPU 版・python-train・wyoming・distroless の試験 image は Dockerfile とその image だけが copy するファイルと依存の manifest のときだけ。workflow 自身の変更では python-inference (GPU) と cpp-inference だけ、`src/cpp/**` だけの変更や Python のテスト (`src/python/tests/**` など)・docker の script とそのテストだけの変更では起動しない。どれも amd64 だけで、push も provenance / SBOM の attestation もしない | 全部 (C++ のソースだけの変更なら cpp-inference だけ)。arm64 も (wyoming / webui / python-inference の CPU 版は QEMU、cpp-inference と distroless の試験 image は native の `ubuntu-24.04-arm`) | PR は Dockerfile が build できることと、検査のある image の中身を amd64 で見る。ソースの検査は native の CI (`python-tests.yml` / `ci.yml` の `cpp-tests` など) が回し、arm64 と attestation は dev の push と release で作る (下記) |
| `parity-hub.yml` | 1 job (10 の検査を step で順に回す、失敗しても続ける) | 同じ | 検査の中身は変えていない |
| `sync-gates.yml` | 変わった gate の step だけ (loanword / swedish / dictionary / pua / timing。`filter` step の一覧は統合前の各 workflow の paths と同じ) | 全部の gate (schedule と dispatch も) | 統合前は 5 本の workflow (15 job) だった。失敗しても後の gate を続ける。各ランタイムの PUA 表のテストは、そのランタイムの workflow (g2p-python-ci / python-tests / g2p-rust-ci / go-ci / g2p-wasm-ci) が pua.json と自分のソースで回すので、重複していた分は外した |

変えていないもの:

- `test-japanese-tts.yml` の OS: `build-piper.yml` の build と合成の E2E を macOS / Windows で
  回す代表として残す (C++ の build に入るファイルが変わった PR で回る。macOS は macOS の入力が
  変わったときだけ、Windows は Windows の入力が変わったときだけ、下記)。`build-all-platforms.yml` を PR
  から外し、`test-multilingual-tts.yml` の macOS / Windows を PR から外せるのは、この workflow と
  `ci.yml` の `cpp-tests` が残るため。
- `ci.yml` の `wasm-onnx-contract` と `release-contract`: `ci-required` が `--always-run` で毎回の
  実行を求める。
- `runtime-parity-deep.yml` の 6 つの dump: ランタイムどうしを比べるので、1 つのランタイムの
  変更でも全部が要る。(`cli-help-extract.yml` も以前はここに挙げていた。実際は各ランタイムを
  自分の canonical とだけ比べるので、上の表のとおり変わったランタイムだけを回す。)
- `kotlin-g2p-ci.yml` の 3 ABI と `bundle-size-gate.yml`: AAR と ABI の gate、ABI ごとのサイズ比較が
  全部の ABI を要る。
- `scripts-tests.yml` の Windows: CRLF の checkout と cp1252 で、データのファイルが変わった
  だけでも gate が落ちうるので、PR で毎回回す。runner の分を減らすため、3 OS とも pytest-xdist
  (`-n logical --dist loadfile`、論理 CPU 数の worker にファイル単位で配る) で並列に回す。
- `test-japanese-tts.yml` の `generate_summary`: Ubuntu の 1 job で、性能の JSON が無いときに
  失敗させ、30 日の集計を残す。

## macOS の短い job をまとめる

2026-12-17 の実測で、PR の macOS の job は runner の割り当てまで中央値 62 分 (p90 124 分) 待ち、
47% は 2 分未満で終わっていました。`needs` で段をつなぐと、段ごとに待ちが重なります
(#1273 の Test Multilingual TTS は実行 15 分未満で、終わるまで 4.5 時間)。

- `test-japanese-tts.yml` / `test-multilingual-tts.yml`: build と E2E を OS ごとに 1 job にした。
  reusable の `build-piper.yml` に `e2e` 入力 (`none` / `japanese` / `multilingual`、既定 `none`)
  を足し、package を upload した後に composite action (`.github/actions/tts-e2e-japanese`、
  `.github/actions/tts-e2e-multilingual`) で E2E を回す。build が `/usr/local/lib` に入れた ONNX
  Runtime は E2E の前に消し、以前の test job と同じく package が持つ ONNX Runtime で動かす。
  `build-all-platforms.yml` と `dev-build-all.yml` は `e2e` を渡さず、build だけ。
  - `test-multilingual-tts.yml` は、辞書のテスト用の build と test、多言語の build と test、echo
    だけの summary の 5 つが 1 つになった。6 言語の合成の後に、Linux / macOS で辞書の自動
    download・offline・無効化のテストをする (同梱の辞書を消すので最後。合成が失敗しても回す)。
    build は dev の push の Linux / macOS で `include-tests: true` (以前の辞書用の build と同じ)。PR では
    `false`: `build-piper.yml` は ctest の失敗を `|| echo "Some tests failed, but continuing..."` で無視し、
    同じテストは `ci.yml` の `cpp-tests` が PR (Ubuntu Release / Debug、macOS Release) で build し、失敗で落ちる。
    E2E は package の binary を動かすので、テスト用の build は使わない。
  - `test-japanese-tts.yml` の `generate_summary` (Ubuntu) は、build の job を待つ。
- `swift-g2p-ci.yml`: `swift test` の job が作った xcframework を artifact で受け取っていた
  HelloG2P の smoke を、同じ job の後ろの step にした。
- `swift-g2p-ci.yml` の Xcode (#1107): Xcode は `xcode-select` で固定する。PR はリリースと同じ 16.4 の
  1 job だけ。dev の push では、下限の 16.0 (`swift-tools-version: 6.0` の Swift 6.0) と、macos-15 で
  最新の 26.3 を matrix の要素として足し、build・test する。16.4 の job の後ろの step で iOS simulator
  用の Rust を build して `xcodebuild test` を回す。iOS simulator のために macOS の runner は増やさない。
- `cpp-tests.yml`: iOS toolchain smoke (`plutil` と `clang -c`) は `cmake/PrivacyInfo.xcprivacy`、
  `cmake/ios*.cmake`、`src/cpp/openjtalk_ios_stub.c` が、C API の example の compile は
  `examples/c-api/**` と `src/cpp/piper_plus.h` が変わったときだけ回す (workflow 自身の変更でも回す)。
  入力が変わらなければ結果も変わらないので、dev の push は足していない。
- `scripts-tests.yml`: macOS は matrix から外して `scripts-tests-macos` job にし、PR ではシェルの
  入力 (`**/*.sh`、`.claude/hooks/**`、`.claude/skills/**`、`.github/actions/**`、
  `scripts/platform_utils.py`、依存の一覧、シェルを実行するテスト、workflow 自身) が変わったとき
  だけ回す。それ以外の PR では job の `if:` で skipped になる。必須ゲートの CircleCI 経路の検査
  (`scripts/check_circleci_required_route.py` の `_scripts_tests_state`) は、Windows / macOS の
  job が skipped なら通し、無い・失敗・cancelled なら失敗にする。matrix の要素は外すと job が
  無くなり、skip と区別できないので、job を分けた。repo 変数 `CIRCLECI_PR_OFFLOAD` が `false` でないあいだ (未設定を含む)、同じリポジトリから dev への PR では Ubuntu の軸 (`tests/scripts (ubuntu-latest)`) も外れ、CircleCI の `scripts-tests-ubuntu` が代わりに回る (下の「Linux の job の一部を CircleCI で回す」)。
- `python-license.yml`: macOS / Windows の wheel consumer は、パッケージのファイル (`pyproject.toml`、
  `uv.lock`、`VERSION`、`setup.py` / `setup.cfg` / `MANIFEST.in`、`requirements*.txt`、ライセンスの
  ファイル、consumer の script、workflow 自身) が変わった PR だけで回す。dev の push と release の
  workflow_call は全部回す。この workflow は `contents` だけを渡す release workflow から呼ばれる
  ので、`changes` job は権限を求めず、dorny/paths-filter を `token: ''` (git の diff) で使う。

## macOS は macOS の入力が変わった PR だけで回す

2026-12-22〜24 の実測で、PR の macOS の job は runner の割り当てまで中央値 112 分待ち、2,245 本の
うち 1,162 本 (52%) が runner の付かないまま (中央値 117 分待って) cancel されていました。macOS の
同時実行の 5 本はアカウントのほかのリポジトリと共有で、PR の完了時間を macOS が決めていました。
runner 分の多い順に `CI` / `cpp-tests` の macOS Release (847 分)、`python-tests` の macOS 3.13
(758 分)、`rust-tests` の `tests (macos-latest)` (314 分)、`C# CI` の `macos-15` (255 分)、
`piper-plus-python build (macos-latest, 3.13)` (216 分)、`Swift G2P CI` (214 分)、
`Release Shared Library` の G2P Apple (計 213 分)、`Test Japanese TTS` の macOS (107 分) でした。
一部の macOS の job は、リポジトリ変数で外部の macOS runner (GetMac / Groundbox) にも振れます ([macos-runner-distribution.md](macos-runner-distribution.md))。

そのため、PR では macOS に固有の入力が変わったときだけ macOS の job を回します。一般の C++ /
Rust / Python / C# の変更は、PR で Ubuntu と Windows を回し、macOS は dev の push で回します
(落ちたら [dev-failure-notifier](dev-failure-notifier.md) の Issue の表に載る)。macOS の入力は次の
ものです。

- macOS の job が使う composite action と script。workflow 自身と reusable workflow は入れない。
  workflow の変更の多くは paths の一覧を足すだけで、それでも macOS が回っていた (下の見積もり)。
  workflow の macOS の部分を壊す変更は、dev の push と dev-failure-notifier で見つかる。
- 依存の宣言と lock (macOS の wheel・NuGet の native asset・crate の ORT は platform ごとに解決
  される)。
- Apple の build 設定 (`cmake/ios.toolchain.cmake`、`cmake/PrivacyInfo.xcprivacy`、`Package.swift`、
  `Sources/**` など)。
- macOS の分岐を持つソース (`sys.platform == "darwin"`、`target_os = "macos"`、`OSPlatform.OSX`、
  `GOOS == "darwin"`・`//go:build darwin`・`_darwin.go`、`__APPLE__`、CMake の `APPLE` の条件)。`tests/scripts/test_pr_macos_job_selection.py` が、分岐を
  持つファイルが filter に無いと落ちる。外すファイル (`src/cpp/tests/CMakeLists.txt` の `APPLE` は
  macOS で `-ldl` を付けないだけ、など) は、そのテストに理由を書く。

| workflow | job | PR で macOS を回す入力 (`changes` job の filter) |
|---|---|---|
| `python-tests.yml` | `python-tests (macos-latest, 3.13)` | `macos`: Python の manifest と lock (`pyproject.toml`、`uv.lock`、`src/python{,/g2p,_run}` の `pyproject.toml`、`src/python/g2p/uv.lock`、`src/python_run/setup.py`・`requirements*.txt`)、`read_pyopenjtalk_locked_version.py`、`fetch_nltk_data.py` と `nltk-data` の action、Cython の `monotonic_align/**`、`darwin` の分岐を持つ `model_manager.py`・`ort_utils.py`・`__main__.py`・`voice.py`・`api/engine.py`、韓国語 (python-mecab-ko は Linux / macOS だけ) の `korean.py`・g2p の `conftest.py`、macOS だけの許容差や prefetch を持つテスト 3 つ |
| `rust-tests.yml` | `tests (macos-latest)`、`piper-plus-python build (macos-latest, 3.13)` | `macos`: `fetch-campplus`・`check-test-skips` の action、workspace と crate の `Cargo.toml`・`Cargo.lock`、`piper-python/pyproject.toml`、`target_os = "macos"` の分岐を持つ `device.rs`・`model_download.rs`・`test_model_download.rs` |
| `csharp-ci.yml` | `build-and-test (macos-15)` | `macos`: 2 つの action、`Directory.Build.{props,targets}`、`*.csproj`、`packages.lock.json`、`OSPlatform.OSX` の分岐を持つ `ModelManager.cs`・`ModelManagerTests.cs`・`DotNetG2PEngineConcurrencyTests.cs` |
| `ci.yml` | `cpp-tests / C++ Release on macos-latest` | `macos-cpp`: `ort-cache`・`check-test-skips` の action、`prefetch_cmake_deps.py`、`APPLE` の分岐を持つ `CMakeLists.txt` と `cmake/*.cmake` 10 個、`cmake/ort_compat/**`、`PrivacyInfo.xcprivacy`、`__APPLE__` の分岐を持つ `src/cpp` のソースとテスト 9 ファイル、`library_path.h`、`openjtalk_ios_stub.c`、vendored の `json.hpp` |
| `test-japanese-tts.yml` | `Build and test Japanese TTS (macos-latest)` | `macos`: `ort-cache`・`tts-e2e-japanese` の action、`build-piper.yml` と action が動かす script、`tools/build-openjtalk-dict-archive.sh`、C++ は `ci.yml` の `macos-cpp` と同じ一覧 (テストが一致を検査する) |
| `release-shared-lib.yml` | `Build piper-plus-g2p Apple *`、`Assemble piper_plus_g2p.xcframework` | `apple-g2p`: G2P の `Cargo.toml`・`cbindgen.toml`・`src/ffi.rs`、`Sources/PiperPlusG2P/**`、`tests/PiperPlusG2PTests/**`、`Package.swift`、`zip_xcframework.py` とそのテスト |
| `release-shared-lib.yml` | `Build macos-arm64` | `macos-shared`: `CMakeLists.txt`、`cmake/PiperPlusShared.cmake` (C API の変更は PR で Linux が build する) |
| `swift-g2p-ci.yml` | `swift test (..., Xcode 16.4)` | workflow の `pull_request` の paths: G2P の `Cargo.toml`・`cbindgen.toml`・`src/ffi.rs`、Swift のソース・テスト・manifest・example、テストが開く fixture (workflow 自身は外した) (`scripts/check_helper_fixture_triggers.py` が要求する)。ほかの G2P の crate の変更は、PR で `g2p-rust-ci.yml` の Ubuntu が `--all-features` (FFI を含む) で試し、macOS は dev の push で回す |
| `go-ci.yml` | `unit-test (macos-latest)` | `macos`: `go-cache`・`check-test-skips` の action、`.go-version`、`go.mod`・`go.sum`・`go.work`・`go.work.sum` と `phonemize` の `go.mod`・`go.sum`、`darwin` の分岐 (`~/Library/Caches` のモデルのキャッシュ) を持つ `model_manager.go`。`//go:build darwin` と `_darwin.go` のファイルは今は無い (テストが、増えたら filter に入っているかを検査する) |
| `g2p-python-ci.yml` | `test (macos-latest, 3.13)` | `macos`: `src/python/g2p` の `pyproject.toml`・`uv.lock` (uv はこのパッケージを workspace の lock ではなく自分の lock で解決する)、`fetch_nltk_data.py` と `nltk-data` の action、platform の分岐を持つ `korean.py`・`tests/conftest.py` (python-mecab-ko は Linux / macOS だけ)。`benchmarks/bench_g2p.py` の `darwin` の分岐はテストが動かさないので外す |
| `g2p-rust-ci.yml` | `test (macos-latest, stable)` | `macos`: crate の `Cargo.toml`、Swift G2P が bind する FFI の面 (`cbindgen.toml`・`src/ffi.rs`、`swift-g2p-ci.yml` の PR の paths と同じ。テストが一致を検査する)。crate に macOS の分岐は無い (テストが検査する)。workspace の `Cargo.lock` はこの workflow を起動しない |

書き方:

- matrix の job は、`changes` job (dorny/paths-filter) の出力を matrix の `exclude` で読み、macOS の
  要素を外す。matrix の要素は job の `if:` で skip できない (`if:` は `matrix` を読めない)。外した
  要素は run に現れないが、`required-gate/all-workflows` は workflow 単位、`ci-required` は
  `cpp-tests` 全体の結果を見るので、判定は変わらない。CircleCI の経路の検査が要素を名前で求める
  のは `scripts-tests.yml` の `tests/scripts (*)` だけで、これは以前どおり job の `if:` で skip する。
- `changes` の出力は `github.event_name != 'pull_request' || <filter>` にし、dev の push と
  release と手動実行では常に `true` (全部回す)。
- `python-tests.yml` / `rust-tests.yml` / `test-japanese-tts.yml` は `workflow_call` でも呼べる
  ので、`python-license.yml` と同じく `changes` job は権限を求めず、filter は `token: ''`
  (git の diff) で動かす。
- `csharp-ci.yml` の `include` は、`macos-15` を外すときは `include` からも外す (どの組み合わせ
  にも合わない `include` は新しい組み合わせになり、`macos-15` が戻る)。
- `release-shared-lib.yml` の G2P の job は matrix ごと job の `if:` で skip し、`build-shared` の
  macOS は `include` の式から外す。
- Linux の要素は `changes` を待たせない。`changes` を待つと、runner が数本しか付かない時間に
  Linux の job も 1 段ぶん列に並び直す。そのため macOS / Windows の要素は、`needs: changes` を
  持つ別の job (`<job>-macos-windows` など) に分け、Linux の要素は `needs` の無い元の job id に
  残す (CircleCI の対応表と route の検査は表示名、required gate は workflow 名で見るので、表示名を
  変えなければ判定は変わらない)。
  - 分けた job は表示名の式、steps (YAML の anchor `&...` / `*...` で共有。reusable workflow の
    呼び出しは `with:` を共有)、`timeout-minutes`・`permissions`・`defaults` を元の job と同じに
    する。macOS と Windows の両方の入力が変わらないときは job の `if:` で skip する (要素の無い
    matrix は run を失敗にする)。
  - 分けた job を待っていた後段の job (`g2p-rust-ci.yml` と `g2p-python-ci.yml` の `build`、
    `test-japanese-tts.yml` の `generate_summary`、`release-shared-lib.yml` の
    `smoke-windows-speaker-embedding` と `release`) は両方を待つ。skip を受け入れる `build` は
    `!cancelled()` と `success` / `skipped` で判定する。
  - 対象: `go-ci.yml` の `unit-test`、`g2p-rust-ci.yml` の `test`、`g2p-python-ci.yml` の `test`
    (Windows の filter は無いので Windows は Ubuntu と同じ job に残し、macOS だけ `test-macos`)、
    `python-tests.yml` の `test`、`rust-tests.yml` の `python-bindings`、`csharp-ci.yml` の
    `build-and-test`、`test-japanese-tts.yml` の `build`、`release-shared-lib.yml` の
    `build-shared`。`tests/scripts/test_pr_macos_job_selection.py` の `SPLIT_JOBS` が、Linux の
    job に `needs` が無いこと、表示名と steps が同じこと、後段が両方を待つことを検査する。
  - `rust-tests.yml` の `test` は分けない。同じリポジトリの PR では Ubuntu の要素を CircleCI で
    回すので、PR では Actions の Linux の job が無い。Linux だけの job を残すには job の `if:` で
    `head.repo` を読む必要があるが、`scripts/check_fork_pr_comment_guard.py` がそれを拒む (そのため
    `changes` の出力 `test` で判定している)。dev の push と fork の PR では Ubuntu も `changes` を待つ。
  - G2P の Apple の build のように、もともと macOS しか無い job は分けない。
  - 2026-12-25 の時点で、`changes` を待つ Linux の job は、全部のランタイムに触る PR で 12 本から
    0 本、dev の push で 17 本から 1 本 (`rust-tests` の `tests (ubuntu-24.04)`) になった。PR・dev
    の push・dispatch で回る job の集合 (`ci_job_matrix.expand`) は分ける前と同じ。
- `changes` job は Linux で数十秒で、それを待つのは macOS / Windows の job だけ。

直前にマージされた PR 80 件 (2026-12-18〜24) の変更ファイルを `scripts/ci_job_matrix.py
--changed-files` の方法で当てはめると、上の workflow が PR で回す macOS の job は 217 本から 56 本
(74% 減) になる (ほかの workflow を含む PR の macOS の job 全体は 283 本から 122 本)。workflow
自身を filter に入れたままだと 101 本 (53% 減) で、差の 45 本は paths の一覧を足すなどの workflow の
変更だけで回っていた。残りの多くは、`piper.cpp`・`voice.py` のように macOS の分岐を持つ大きな
ファイルと、依存の宣言と lock の変更による。

`go-ci.yml` の `unit-test (macos-latest)`、`g2p-python-ci.yml` の `test (macos-latest, 3.13)`、
`g2p-rust-ci.yml` の `test (macos-latest, stable)` は、上の変更の後も言語のコードに触れるだけで
PR で回っていた。これも同じ書き方にすると、2026-12-25 に open だった PR 13 件の変更ファイルで、
この 3 つの PR の macOS の job は 20 本から 2 本 (`src/ffi.rs` と `fetch_nltk_data.py` を変えた
PR)、PR の macOS の job 全体は 50 本から 32 本になる。G2P の crate の一般の変更は、PR では Ubuntu
の `--all-features` (FFI を含む) で試し、macOS は dev の push で回す。

## macOS の Python の版は毎晩の schedule で回す

PR の macOS を絞った後も、dev の push の macOS の job は多く、2026-12 には dev の push の macOS の
job の約半分が runner の付かないまま cancel されていました (macOS の同時実行は 5 本で、アカウントの
ほかのリポジトリと共有)。dev の push 1 回あたりの macOS の job (全部のランタイムに触る push、
`python scripts/ci_job_matrix.py --event push --summary`) のうち 11 本が、次の 3 つの workflow の
Python の版の総当たりでした。そこで、この 3 つの macOS は dev の push でも PR と同じ代表の 3.13
だけにし、ほかの版は毎晩の schedule で回します。dev の push の macOS の job は 43 本から 32 本に
なります。Python の版で変わるのは wheel の解決と CPython の非互換で、macOS に固有の差は 3.13 と
Ubuntu / Windows の全部の版で大半が見つかる、という前提です。

| workflow | job | PR / dev の push の macOS | 毎晩 (cron、UTC) と dispatch の macOS |
|---|---|---|---|
| `python-tests.yml` | `python-tests (macos-latest, <版>)` | 3.13 | 3.11〜3.14 (`23 17 * * *`) |
| `rust-tests.yml` | `piper-plus-python build (macos-latest, <版>)` | 3.13 | 3.11〜3.15 (`23 18 * * *`) |
| `g2p-python-ci.yml` | `test (macos-latest, <版>)` | 3.13 | 3.11〜3.15 (`23 19 * * *`) |

- 切り替えは各 workflow の `changes` job の出力 `macos-every-version` で書く。PR と dev の push は
  `false`、schedule・dispatch・dev 以外 (tag の push、`g2p-python-ci.yml` の main への push) は `true`
  で、matrix の macOS の `exclude` (`g2p-python-ci.yml` は `test-macos` の版の一覧) がこれを読む。
  `github.event_name == 'push'` では書かない (dispatch が PR の側になる。`test_workflow_dispatch_coverage.py`)。
- schedule は workflow 全体を回す (Ubuntu / Windows と、macOS の 3.13 以外の job も)。dev の push と
  同じ job に、macOS の Python の版を足したものになる。`g2p-python-ci.yml` の公開の job
  (`validate-release` / `publish`) は tag と dispatch だけで、schedule では動かない。
- cron の時刻はほかの schedule (すべて UTC 0〜9 時) と重ならない UTC 17〜19 時 (日本時間 2〜4 時) にし、
  3 つの macOS の job が同時に並ばないよう 1 時間ずつずらす。
- schedule の run は dev の push と別の concurrency group (`...-schedule`) にする。同じ group だと、
  待っている毎晩の run が次の dev の push に置き換えられて cancel され、動いている毎晩の run は
  macOS の runner を待つあいだ次の dev の push を止める。
- macOS の runner は GitHub-hosted のまま。Groundbox / GetMac への振り分け
  ([macos-runner-distribution.md](macos-runner-distribution.md)) は PR と dev の push だけで、schedule は振らない。
- 毎晩の run の失敗は [dev-failure-notifier](dev-failure-notifier.md) の Issue の表に、push の行とは
  別の `<workflow> (schedule)` の行として載る。dev の push が通っても毎晩の失敗は消えず、次の毎晩の
  run が通ったときに消える (push と schedule の両方で動く workflow は、どれも同じ扱い)。
- 失敗したジョブがすべて runner の付かないまま cancel された毎晩の run (1 回目の attempt) は、
  dev の push と同じく [rerun-runner-cancels](runner-cancel-rerun.md) が 1 回だけ自動で再実行し、
  再実行の結果を notifier に渡す (`(schedule)` の行に載るのは再実行の結果)。以前は schedule を
  対象外にしていて、2 晩続けて (run 52639923283、52648931614) macOS の job が全部 cancel され、
  毎晩の macOS の確認が 1 回も回らなかった。
- PR ブランチで全部の版を確かめるときは、ほかの dev 限定の構成と同じく
  `gh workflow run <workflow> --ref <pr-branch>` (dispatch は macOS も全部の版を回す)。
  macOS の Python の版でしか動かない領域を触る PR は、この dispatch の緑を Test Plan に書く。
- `tests/scripts/test_pr_macos_job_selection.py` (`MACOS_NIGHTLY_PYTHON`) が、PR と dev の push の
  macOS が 3.13 だけ、schedule と dispatch が全部の版、dev の push の Windows が全部の版であることを、
  `tests/scripts/test_pr_os_job_allowlist.py` (`NIGHTLY_ONLY`) が、外した 11 本が schedule と dispatch で
  回り、schedule が dev の push の job を全部回すことを検査する。

## Windows は Windows の入力が変わった PR だけで回す

macOS と同じ方式で、ランタイムのテストの Windows の要素も、PR では Windows に固有の入力が
変わったときだけ回します。2026-12-22〜24 の 3 日間に PR の Windows の job は 6,172 runner 分を
使い、そのうち `python-tests (windows-latest, 3.13)` 681 分、`rust-tests` の `tests (windows-latest)`
716 分と `piper-plus-python build (windows-latest, 3.13)` 548 分、`C# CI` の Windows 485 分、
`Test Japanese TTS` の Windows 402 分、`Go CI` の `unit-test (windows-latest)` 183 分、
`G2P Rust CI` の Windows 148 分でした。これらの Windows の失敗は、パス・`%APPDATA%`・ファイルの
ロック・CRLF・MSVC・依存の解決のように、Windows の分岐か依存を持つファイルの変更から来ていました。

Windows の入力は次のものです (macOS の入力と同じ考え方)。

- Windows の job が使う composite action と script。workflow 自身と reusable workflow は入れない
  (変更の多くは paths の一覧を足すだけ。Windows の部分を壊す変更は dev の push で見つかる)。
- 依存の宣言と lock (`pyproject.toml`・`uv.lock`・`requirements*.txt`、`Cargo.toml`・`Cargo.lock`、
  `*.csproj`・`packages.lock.json`・`Directory.Build.*`、`go.mod`・`go.sum`・`go.work`、`.go-version`)。
- Windows の build 設定 (`setup-msvc` の action、ONNX Runtime を NuGet から入れる `ort-cache` と
  `install_onnxruntime_nuget.sh`、`WIN32` / `MSVC` の条件やパスの扱いを持つ `cmake/*.cmake`)。
- Windows の分岐を持つソース (`sys.platform == "win32"`・`os.name == "nt"`・`"Windows"`、
  `target_os = "windows"`・`cfg(unix)`、`OSPlatform.Windows`、`GOOS == "windows"`、`_WIN32` /
  `_MSC_VER`) と、分岐は無いが Windows で挙動が変わるファイル (ORT の最適化済みモデルのキャッシュ
  のロック、C# の timing の改行、Go の serve のシグナル)。`tests/scripts/test_pr_windows_job_selection.py`
  が、分岐を持つファイルが filter に無いと落ちる。

| workflow | job | PR で Windows を回す入力 (`changes` job の filter) |
|---|---|---|
| `python-tests.yml` | `python-tests (windows-latest, 3.13)` | `windows`: Python の manifest と lock (macOS と同じ 8 つ)、`read_pyopenjtalk_locked_version.py`、`fetch_nltk_data.py` と `nltk-data` の action、skip の記録と検査 (`check_test_skips.py`・`scripts/pytest_plugins/**`)、`win32` / `Windows` の分岐を持つ `korean.py`・g2p の `conftest.py`・`_compat.py`・`model_manager.py`・`__main__.py` とテスト 3 つ、ORT のキャッシュの `ort_utils.py`・`voice.py` とそのテスト 4 つ、`test_spline_host_sync.py` (Windows の float32 の許容差) |
| `rust-tests.yml` | `tests (windows-latest)` | `windows`: `fetch-campplus`・`check-test-skips` の action、workspace と crate の `Cargo.toml`・`Cargo.lock`、`target_os = "windows"` / `cfg(unix)` の分岐を持つ `device.rs`・`dictionary_manager.rs`・`model_download.rs`・`test_embedding_dimensions.rs`・`test_model_download.rs` |
| `rust-tests.yml` | `piper-plus-python build (windows-latest, 3.13)` | `windows-bindings`: `Cargo.toml`・`Cargo.lock`、`piper-python/pyproject.toml`・`tests/check_installed_wheel.py`、上のうちライブラリの 3 ファイル |
| `csharp-ci.yml` | `build-and-test (windows-latest)` | `windows`: 2 つの action、`Directory.Build.{props,targets}`、`*.csproj`、`packages.lock.json`、`PiperPlus.runsettings`、`OSPlatform.Windows` の分岐を持つ `DictionaryManager.cs`・`ModelManager.cs` とテスト 4 つ、`SessionFactory.cs` (ORT のキャッシュ)、`TimingWriter.cs` (CRLF)、`FatalDiagnostics.cs`、`DotNetG2PEngineConcurrencyTests.cs` |
| `go-ci.yml` | `unit-test (windows-latest)` | `windows`: `go-cache`・`check-test-skips` の action、`.go-version`、`go.mod`・`go.sum`・`go.work`・`go.work.sum` と `phonemize` の `go.mod`・`go.sum`、`GOOS == "windows"` の分岐を持つ `model_manager.go`・`version_test.go`、`serve.go` |
| `g2p-rust-ci.yml` | `test (windows-latest, stable)` | `windows`: `src/rust/piper-plus-g2p/Cargo.toml` だけ (crate に Windows の分岐は無い。テストが検査する。workspace の `Cargo.lock` はこの workflow を起動しない) |
| `test-japanese-tts.yml` | `Build and test Japanese TTS (windows-latest)` | `windows`: `ort-cache`・`setup-msvc`・`tts-e2e-japanese` の action、`prefetch_cmake_deps.py`・`install_onnxruntime_nuget.sh`・`test_japanese_tts.py`・`organize_audio_artifacts.py`・`tools/build-openjtalk-dict-archive.sh`、`CMakeLists.txt` と Windows の条件・パスの扱いを持つ `cmake/*.cmake` 13 個、`_WIN32` / `_MSC_VER` の分岐を持つ `src/cpp` のソース 15 ファイル (`json.hpp` を含む)。C++ のテストはこの workflow では build しないので `src/cpp/tests/` は入れない |

変えていないもの:

- `ci.yml` の `cpp-tests / C++ Debug on windows-2022`: MSVC、Debug の CRT の assert、CMake 3.x、
  Debug の timeout が、Windows の分岐の無いファイルの変更でも起きた (#948、#1417、#1418、#1423)。
  C++ の変更のたびに PR で回す。
- `scripts-tests.yml` の `tests/scripts (windows-latest)`: PR の 74% が gate のコードを触り、
  CircleCI の経路の検査 (`scripts/check_circleci_required_route.py`) がこの job を名前で求める。
- 1 分前後の gate (`contract-gates-extended.yml` の `contract-checks`、`sync-gates.yml` の
  Windows など): `changes` job を足す費用で相殺される。

書き方 (macOS と同じ):

- `changes` job に `windows` の filter を足し (`rust-tests.yml` は job ごとに `windows` と
  `windows-bindings`)、出力は `github.event_name != 'pull_request' || <filter>`。matrix の
  `exclude` で Windows の要素を外す。`csharp-ci.yml` は `include` からも外す。
- 空の matrix: GitHub は要素の無い matrix の job を失敗にする。`rust-tests.yml` の `tests` は、
  同じリポジトリの PR では Ubuntu が CircleCI に移っているので、macOS と Windows を両方外すと空に
  なる。そのため job の `if:` で「macOS か Windows の入力が変わった、または CircleCI に移さない
  PR / dev の push」のときだけ回し、`build` は `tests` の skip を受け入れる (`!cancelled()` と
  `success` / `skipped`)。ほかの workflow の macOS / Windows の要素は Linux と別の job にあり
  (上の「Linux の要素は `changes` を待たせない」)、両方の入力が変わらないときはその job ごと
  `if:` で skip する。
  `tests/scripts/test_pr_windows_job_selection.py` が、PR で空の matrix のまま `if:` が真になる job
  が無いことを全 workflow について検査する。

直前にマージされた PR 89 件 (#1299〜#1434) の変更ファイルを `scripts/ci_job_matrix.py` の方法で
当てはめると、上の 7 つの job が PR で回す Windows の job は 186 本から 42 本になる
(`python-tests` 44→17、`C# CI` 31→9、`Go CI` 27→2、`piper-plus-python build` 26→2、
`rust-tests` の `tests` 26→1、`Test Japanese TTS` 24→11、`G2P Rust CI` 8→0。PR の Windows の job
全体は 425 本から 281 本)。3 日間の runner 分に回らなくなる割合を掛けると、1 日に約 830 runner 分の
削減になる。

`build-all-platforms.yml` の PR の Linux build は、同じ paths の `test-japanese-tts.yml` の
Ubuntu の build と同じものだったので、PR から外した (必須ゲートと `rerun-runner-cancels.yml` の workflow 一覧からも外した)。

## PR では回さない workflow

| workflow | PR | dev の push | 理由 |
|---|---|---|---|
| `clang-tidy.yml` / `cppcheck.yml` | 回さない | 全件を検査し、report を artifact に残す (dispatch も) | 検査の step が `continue-on-error` で、結果がマージを止めない。backlog を直して失敗できるようにしたら PR に戻す |
| `rtf-regression.yml` | 回さない | 計測と gh-pages の baseline との比較 | 警告だけ (`fail-on-alert: false`) で、baseline との比較は dev でしかしない。`fail-on-alert: true` にするときに PR に戻す |
| `android-build.yml` | 削除 | — | `kotlin-g2p-ci.yml` の `build-native` が同じ 3 ABI を PR と dev の push で build する。jniLibs の ZIP は同じ workflow の `package-android` が dev の push で、build-native の artifact から作る |
| `sbom.yml` | manifest か lockfile が変わったときだけ | 全部の generator (tag では attest も) | 依存の変更は generator を壊しうるが、ソースだけの変更は壊さない |
| `tsukuyomi-publication-ready.yml` | 削除 | — | `scripts-tests.yml` が同じ 2 つのテストを全 PR・全 OS で回す |
| `multi-runtime-rtf.yml` | 回さない (以前は変わったランタイムの benchmark) | 6 つのランタイム (schedule と dispatch も) | baseline との比較は警告だけで、マージを決めない。各ランタイムの CLI の build と実行は PR で `public-base-runtime.yml`・`consumer-contracts.yml`・`cli-help-extract.yml` が見る。2026-12-22〜24 の PR の Linux runner 分の 7.9% (約 813 分/日) を使っていた。`--fail-on-regression` にするときに PR に戻す |
| `build-all-platforms.yml` | 回さない (以前は Linux の build) | 3 OS | PR の Linux build は `test-japanese-tts.yml` と `test-multilingual-tts.yml` の Ubuntu と同じ `build-piper.yml` の Release build (同じ paths) |
| `g2p-cross-platform-ci.yml` | 削除 | — | Python の `pytest tests/` (3.13) は `g2p-python-ci.yml` の `test`、`cargo check -p piper-plus-g2p --all-features` は `g2p-rust-ci.yml` の `cargo test` (同じ features)、7 つの JS テストは `g2p-wasm-ci.yml` の `test`、`check_pua_consistency.py --verbose --check-version` は `sync-gates.yml` の pua の step が、それぞれ PR と dev の push で回す部分集合だった |

外した workflow が dev の push で失敗すると、`dev-failure-notifier` が Issue の表に載せる
(`clang-tidy` / `cppcheck` は検査の失敗では落ちず、install や設定の失敗で落ちる)。

## `needs` の段と、cancel の後の集約 job

PR の job は runner の割り当てまで中央値 45〜65 分待つ (2026-12-22〜24)。`needs` の段が 1 つ増えるたびに、
この待ちがもう一度かかる。数秒の job のために段を足さない。

- `security-audit.yml`: 各監査の結果を job summary に echo するだけで何も落とさなかった `Audit Summary`
  を削除し、`changes` → 監査の 2 段にした。監査は自分の job と run を落とす。
- `bundle-size-gate.yml`: Android の ONNX Runtime を 1 回だけ download して artifact で渡していた
  `download-ort-android` を削除し、build の各 ABI の job が `kotlin-g2p-ci.yml` と同じ
  `.github/actions/ort-cache` (dev で `cache-warm.yml` が保存する entry、miss のときは
  `download_ort_android.sh` の backoff と固定の fallback) で取る。3 段が 2 段になった。

結果を集めるだけの job (`test-japanese-tts.yml` の `generate_summary`、`public-base-runtime.yml` の
`summarize`、`runtime-parity-deep.yml` の `compare`、`multi-runtime-rtf.yml` の `aggregate`、
`license-check.yml` の `License Check Summary`) は `if: always()` ではなく `if: ${{ !cancelled() }}` にする。
新しい push で cancel された run でも `always()` の job は runner を取って動き、失敗した run の集約は
これまでどおり動く。`ci.yml` の `ci-required` は必須の集約なので `always()` のまま
(`tests/scripts/test_ci_required_contract.py`)。

## 書き方

axis の組み合わせ (`os: [...]` × `python: [...]`) は、PR のときだけ一致する `exclude` で外す。
PR 以外では式が `''` になり、どの組み合わせにも一致しない。axis の一覧はそのまま残るので、
matrix を読む既存のテスト (`test_python_version_matrix.py`、`test_g2p_rust_ci_matrix.py`) は
dev の push の組み合わせを見る。

```yaml
matrix:
  os: [ubuntu-latest, macos-latest, windows-latest]
  python-version: ['3.11', '3.13']
  exclude:
    - os: ${{ github.event_name == 'pull_request' && 'macos-latest' || '' }}
      python-version: '3.11'
```

`include` だけで書いた matrix は、`exclude` では外せない (GitHub は `exclude` の後に `include` を
足し、どの組み合わせにも合わない `include` は新しい組み合わせになる)。その場合は、`include` を
event で切り替える式にする。

```yaml
matrix:
  include: >-
    ${{ fromJSON(github.event_name == 'pull_request'
    && '[{"os": "ubuntu-24.04", "target": "x86_64-unknown-linux-gnu"}]'
    || '[{"os": "ubuntu-24.04", "target": "x86_64-unknown-linux-gnu"},
    {"os": "macos-latest", "target": "aarch64-apple-darwin"}]') }}
```

reusable workflow `_build-test-cpp.yml` は、`exclude-matrix` 入力 (JSON、既定 `[]`) で外す
組み合わせを受け取る。

## 検査

`tests/scripts/test_pr_linux_job_selection.py` が、変更したファイルの例ごとに、PR で回る job と
回らない job、回らない job が dev の push で回ることを検査します。変わったファイルで job を選ぶ
workflow (`docker-build` / `security-audit` / `public-base-runtime` /
`cli-help-extract` / `kotlin-g2p-ci`) は、
workflow を起動するすべての tracked ファイルで、少なくとも 1 つの job が選ばれることも検査します
(filter の一覧の漏れで、起動したのに何も回らない PR を防ぐ)。

`tests/scripts/test_pr_macos_job_selection.py` が、上の「macOS の短い job をまとめる」と
「macOS は macOS の入力が変わった PR だけで回す」の選び方 (変更したファイルの例ごとの回る /
回らない job、filter の path が tracked のファイルに当たり workflow を起動すること、macOS の分岐を
持つソースが filter に入っていること、`ci.yml` と `test-japanese-tts.yml` の C++ の一覧が同じこと、
`workflow_call` で呼ばれる workflow の filter が権限を求めないこと) を検査します。
`tests/scripts/test_pr_windows_job_selection.py` が、「Windows は Windows の入力が変わった PR だけで
回す」の選び方 (変更したファイルの例ごとの回る / 回らない Windows の job、dev の push で全部回ること、
Windows の filter に `.github/workflows/` が無いこと、filter の path が workflow を起動すること、
Windows の分岐を持つソースが filter に入っていること、空の matrix のまま回る job が無いこと) を
検査します。

`tests/scripts/test_workflow_dispatch_coverage.py` が、PR か branch の push で起動する
workflow に `workflow_dispatch` があること、feature branch の dispatch が (変更ファイルが無くても)
PR と dev の push の job を全部起動すること、`github.event_name == 'push'` の分岐が増えていない
ことを検査します (上の「PR ブランチで dev 限定の構成を回す」)。

`tests/scripts/test_pr_os_job_allowlist.py` が、`scripts/ci_job_matrix.py` で全 workflow を
静的に展開し (paths は無視)、次を検査します。

- PR で回る macOS / Windows の job が、許可リスト `PR_JOBS` と一致する。新しい workflow や
  matrix の要素が PR に macOS / Windows の job を足すと落ちる。PR では外して dev の push に
  回すか、理由を書いて `PR_JOBS` に足す。
- PR から外した job (`DEV_PUSH_ONLY`) が、dev の push で回る。
- PR で回る macOS / Windows の job が、dev の push でも回る (PR だけの workflow で、減らして
  いないものを除く)。

job 数は次で数えられます。`--changed-files` (1 行 1 パス) を渡すと、workflow の paths と
dorny/paths-filter の選択を当てはめます。

```bash
python scripts/ci_job_matrix.py --event pull_request --summary
python scripts/ci_job_matrix.py --event push --os macos
python scripts/ci_job_matrix.py --event workflow_dispatch --summary
python scripts/ci_job_matrix.py --changed-files changed.txt --summary
```

全部のランタイムに触る PR 1 件あたりの job 数 (paths を無視した静的展開):

| | 合計 | Linux | macOS | Windows |
|---|---|---|---|---|
| PR (変更前) | 339 | 249 | 50 | 40 |
| PR (変更後) | 275 | 234 | 22 | 19 |
| dev の push (変更前) | 246 | 182 | 34 | 30 |
| dev の push (変更後) | 286 | 196 | 50 | 40 |
| PR (2026-12-19、#1107 の前と後) | 226 | 194 | 18 | 14 |
| dev の push (2026-12-19、#1107 の前) | 252 | 177 | 41 | 34 |
| dev の push (#1107 の後) | 254 | 177 | 43 | 34 |
| PR (2026-12-22、dispatch と de-DE / API 24 の前) | 226 | 194 | 18 | 14 |
| PR (後) | 229 | 197 | 18 | 14 |
| dev の push (前) | 257 | 180 | 43 | 34 |
| dev の push (後) | 259 | 182 | 43 | 34 |
| dispatch (後、全 workflow を dispatch したとき) | 429 | 315 | 62 | 52 |

「変更前」「変更後」は、PR と dev で matrix を分けた変更のときの数です。2026-12-22 の行は、
C# の de-DE の job (PR と dev の push に 1 つ)、Android の `changes` job (1 つ) と、paths を無視した
ときに PR で回る API 24 (1 つ) の分です。dispatch の行は、手で全部の workflow を起動したときの数で、
実際には確かめたい workflow だけを起動します。2026-12-19 の行は、その後の
変更が入った origin/dev の数です。#1107 で、`swift-g2p-ci.yml` の Xcode 16.0 と 26.3 の 2 job を
dev の push に足しました。PR の数は変わりません。

PR の macOS 22 のうち 5 は Release Shared Library で、リリースのファイルが変わった PR だけで
回ります。それ以外の PR の macOS は 17 です。この表は全部のランタイムに触る PR なので、変わった
ファイルで選ぶ Linux の削減はほとんど出ません。

実際の PR 31 件 (2026-12-17 時点の open 10 件と、直前にマージされた 21 件) の変更ファイルを
当てはめた合計:

| | 合計 | Linux | macOS | Windows |
|---|---|---|---|---|
| PR 31 件 (変更前) | 3216 | 2294 | 510 | 412 |
| PR 31 件 (変更後) | 2077 | 1711 | 193 | 173 |

required check への影響はありません。`ci-required` は job 単位の結果 (`needs`) を見るので、
matrix の要素が減っても判定は変わりません。`required-gate/all-workflows` は workflow 単位で、
workflow 名を変えていません。

## Docker の build の重複を減らす

同じ Dockerfile を複数の workflow が PR ごとに build していたので、distroless の試験 image は PR と dev の push で
build する場所を 1 つにした (`tests/scripts/test_docker_pr_amd64_only.py` が検査する)。

- distroless の試験 image (`docker/*/Dockerfile*.distroless`) は `docker-build.yml` の
  `build-distroless-trial-*` の 3 job だけが build する。`docker-distroless-trial.yml` と
  `python-inference-distroless-trial.yml` は、試験 image に加えて正規の image をもう一度 build して
  サイズを比べていたので削除し、smoke test をこの job に移した。サイズは job summary に出す
  (正規の image との比較は、公開済みの `:dev` の image と比べる)。
  試験 image ごとに job を分け、job の `if:` で飛ばす。1 つの matrix job だったころは、`if:` が
  matrix を読めないので step を飛ばしていて、変わっていない試験 image にも PR ごとに runner を
  1 台ずつ取っていた (2026-12 の 3 日で 97 本)。3 job は env と steps を YAML の anchor で共有し、
  check 名は matrix job のころの `build-distroless-trials (<target>, <arch>)` のまま。
  PR では、その試験 image の Dockerfile・その image だけが copy するファイル・依存の manifest が
  変わったときだけ build する (smoke test が見る import は、同じ PR で python-inference / webui /
  cpp-inference の検査も見る)。`matrix.target` は Dockerfile を `test_docker_workflow_paths.py` が
  読めるように書き、architecture の axis (`arch`) だけを event で切り替える。
- `docker-build.yml` の PR の filter は image ごとにある (`changes` job)。PR の `paths` はその和で、
  起動して何も選ばないファイルは無い (`test_pr_linux_job_selection.py`)。PR で中身を検査する image
  (python-inference (GPU) / cpp-inference / cpp-dev) の filter が、その Dockerfile の copy する
  ファイルを全部拾うことは `test_docker_workflow_paths.py` が検査する。外したものと理由:
  - copy されるが使われないファイル: `src/python/tests/**` と `src/python/g2p/tests/**` (Python の
    image は `src/python/` を丸ごと copy するが、install するのは package だけで、テストは
    `python-tests.yml` / `g2p-python-ci.yml` が回す)。`docs/spec/test-trigger-map.toml` の
    `docker-copy` の例外。
  - `src/cpp/**` だけの変更: native の C++ CI (`ci.yml` の `cpp-tests`、`test-*-tts.yml`) が PR で
    build と test をする。dev の push は cpp-inference だけを build して公開する。
  - docker の script とそのテスト (`scripts/*docker*.py`、`tests/scripts/test_docker_*.py`)、
    `release-docker-signatures.yml`、root の `Dockerfile`、`docker/README.md` と `docker/ollama-stack/`、
    copy されない compose や test の file: PR ではどの image も読まない。テストは
    `scripts-tests.yml` が PR で回す。dev の push の `paths` と filter (`push_images`) には残す。
  - `docker-build.yml` 自身の変更: PR の検査の多い python-inference (GPU) と cpp-inference だけを
    build する。ほかの job の手順を変えた PR は、dev の push で初めて回る。
  - `Docker inference PUA regression` job: 消して、PR でも `build-python-inference` の step で回す
    (PR の検査の後、`!cancelled()`)。以前は docker-build が起動するたびに runner を 1 台取っていた。
    回すテストのうち `tests/scripts` の分は `scripts-tests.yml` も回す。
  - `trivy-image-scan` は 2 image の matrix をやめて 1 job にした (どちらかの image を build すると、
    数秒の job が 2 本立っていた)。check 名は `trivy-image-scan` になった。
  - `test-cpp-unit-tests` job は消した。`docker/cpp-inference/Dockerfile.test` は build と ctest の
    行を `; echo` で終えるので、何が落ちても通っていた。同じ ctest は `ci.yml` の `cpp-tests` が PR で
    回し、失敗で落ちる。
  - 2026-12 の直近の PR 117 run に当てると、docker-build の job は 1,536 本から 535 本、runner 分は
    5,186 分から 1,823 分 (どちらも 65% 減)。実際の 3 日分 (1,035 本・3,624 分) に直すと 1 日あたり
    約 225 本・約 780 runner 分減る。
- 正規の image (`python-inference` / `cpp-dev`) の Trivy scan は、`docker-build.yml` の build job が
  自分の build した image に対して行う (PR は docker に読み込んだ image、dev の push は公開した digest)。
  以前は `trivy-container-scan.yml` が PR で同じ image をもう一度 build していた
  (2026-12 の PR の中央値で python-inference 13.2 分、cpp-dev 7.3 分)。build job は
  `security-events: write` を持たず、SARIF を artifact で `trivy-image-scan` job に渡し、その job だけが
  code scanning への upload と CRITICAL の gate を行う。category (`trivy-python-inference` /
  `trivy-cpp-dev`) は以前と同じ。受け渡しの方法は次の理由で選んだ。
  - `docker save` の artifact: CUDA の python-inference は数 GB あり、upload と download が
    build し直すのと変わらない。
  - GHCR に PR 用の tag を push: fork の PR は `packages: write` を持てず、PR に書き込みの権限を足すことになる。
  - 同じ job で scan し、SARIF (数十 KB) だけを渡す: 転送が無く、fork の PR でも書き込みの権限が要らない。これを採った。
- `trivy-container-scan.yml` は、schedule と手動実行だけで動く。正規の image を新しく build して
  base image の新しい CVE を週 1 回追い、distroless の試験 image を `scan-trials` で scan する
  (公開しない image なので、週 1 回の CVE の追跡で足りる)。重い image は従来どおり `scan-heavy`。
  `gate-script-tests` job は、`scripts-tests.yml` が同じテストを全 PR で回すので削除した。
- `security-audit.yml` の `trivy-docker` は、cache なしの `docker build` で python-inference /
  wyoming / webui を dev の push のたびに作り直していた。image の build と scan
  (HIGH 以上で fail) は schedule と手動実行だけにし、build の要らない Dockerfile の config scan は
  全 event で回す。
- `docker-test.yml` は削除し、`docker-build.yml` に寄せた。cpp-inference の検査は
  `build-cpp-inference (amd64)` が PR で読み込んだ image に対して回す (`Dockerfile.test` を build する
  job は上のとおり消した)。PR の cpp-inference は、`cmake/**` や辞書のデータ、Dockerfile などが
  変わったときに build し、`src/cpp/**` だけでは build しない。dev の push は、C++ のソースだけの
  変更なら cpp-inference だけを build して公開する (以前は dev の `cpp-inference:dev` が C++ の
  ソースの変更を反映していなかった)。
- wyoming / webui / python-inference の CPU 版の arm64 は、QEMU のまま残す (2026-12 に測って見送った)。
  - dev の push の job 時間 (2026-10-16〜12-17、約 80 run、arm64 + amd64 を 1 job で build):
    `build-python-inference-cpu` 中央値 10 分 / 最大 14 分、`build-wyoming` 11 分 / 18 分、
    `build-webui` 9 分 / 13 分。`docker-v2.1.0` の tag の run も 4〜11 分。
    「QEMU で 90〜120 分」という見積もりは、今の cache なしの build では起きていない。
  - QEMU で増えているのは arm64 の `apt-get update && apt-get upgrade` (55〜197 秒) と
    `pip install` (20〜34 秒) などの段で、1 image あたり 3〜5 分 (run 50118061839 の build log)。
  - dev の push の長さを決めているのは amd64 だけの `build-python-train`
    (中央値 47 分、最大 87 分)。native にしても 1 job が 3〜5 分縮むだけで、run 全体はほぼ変わらない。
  - native にするには cpp-inference と同じく platform ごとの job と、digest をまとめる job に分け、
    署名・Docker Hub の mirror・attestation の確認をまとめる job に移す必要がある。release を壊す
    危険に見合わないので見送った。`build-python-train` が短くなるか、QEMU の build が不安定になったら
    見直す。
- `e2e-issue-426.yml` も python-inference の Dockerfile を build するが、残す (MB-iSTFT の fixture で
  server を起動する検査は、`docker-build.yml` の python-inference の検査に無い)。PR では、その image が
  copy するファイル (`docker/python-inference/{Dockerfile,inference.py,test.py}`、`docker/webui/app.py`、
  `src/python/` の package とその manifest、WebUI の requirements、文分割の `text_splitter.py` など)・
  fixture・workflow 自身が変わったときだけ起動する。`src/python_run/**` は、image が copy するのは
  `text_splitter.py` だけなので外した (残りは `python-tests.yml` が回す)。`scripts/check_onnx_inputs.py`
  は、この workflow が読まないので外した (同じ fixture で `integration-tests-issue-426.yml` が回す)。
  2026-12 の 3 日の PR で、79 本中 33 本 (234 runner 分) が起動しなくなる。

## Linux の job の一部を CircleCI で回す

GitHub Actions の同時実行の枠 (全体 20 本) はアカウントの全リポジトリで共有なので、PR が並ぶと
Linux の job が長く待ちます。CircleCI の公開リポジトリ向けの無料枠は Linux が大きく (月 400,000
credit、同時 30 本)、macOS / Windows は小さいので、Linux の job だけを分けます。

- 同じリポジトリから dev への PR では、対応表 [`.circleci/offload.toml`](../../.circleci/offload.toml)
  に載った Linux の job を CircleCI (`.circleci/pr-offload.yml`) で回す。CircleCI は GitHub App
  pipeline の trigger で PR ごとに自動で起動し、結果は commit status `ci/circleci: <job>` になる。
- repo 変数 `CIRCLECI_PR_OFFLOAD` が `false` でないあいだ (未設定を含む)、対応表の Actions の job は PR の run から外れる。
  fork の PR (CircleCI が起動しない) と dev への push では外れず、Actions で回る。
- `required-gate/all-workflows` は、対応表の job ごとに「Actions の job の success」か「CircleCI の
  status の success」のどちらかを求める (`scripts/check_circleci_offload.py`)。どちらも無ければ
  pending、CircleCI が失敗なら failure で、変数を途中で切り替えても緑にはならない。
- 今の対応表: `tests/scripts (ubuntu-latest)`、rust-tests の `tests (ubuntu-24.04)`、`Lint and gates`
  (`lint-gates.yml` の `lint`。token や PR の label が要る検査は `lint-github` に分けて Actions に残す)、
  `ABI diff (libpiper_plus.so head vs base)` (`cpp-abi-check.yml`)、Multilingual TTS の Ubuntu の build と
  E2E (`Build and test multilingual TTS (ubuntu-latest) / Build on ubuntu-latest`。PR ではこの 1 本しか回らない
  ので job の `if:` で外す)、Go CI の `unit-test (ubuntu-24.04)` と `openjtalk`。`python-tests` の Ubuntu、
  C# の Ubuntu、Go の `integration-test` は credit の予算で Actions に残した。
- 短い Linux の job は、道具ごとの 4 本の bundle (`bundle-python`・`bundle-go-dotnet-node`・`bundle-rust`・
  `bundle-cross-runtime`) にまとめて CircleCI で回す。1 本の CircleCI の job が、対応表の複数の entry
  (同じ `circleci_job`) の Actions の job を、PR が Actions で回すものだけ `needs` の順に同じ container で
  実行する (`scripts/run_offload_bundle.py`)。Runtime Parity Deep と Integration Tests (Issue #426) は
  artifact を後の job へ渡すので workflow の全 job を bundle に入れ、Actions の段が無くなる。job ごと外した
  job を `needs` に持つ Actions の job は、`!cancelled() && !contains(needs.*.result, 'failure')` の形の
  `if:` にして、skipped の need で止まらないようにする。一覧・外した job と理由・credit の見積もりは
  [`circleci-pilot.md`](circleci-pilot.md) の「移した job」と「bundle の見積もり」。
- `cpp-abi-check.yml` は PR では C ABI を決めるファイル (`src/cpp/piper_plus.h`、
  `src/cpp/piper_plus_c_api.cpp`、共有ライブラリの CMake) だけで起動し、dev への push では
  `src/cpp/**`・`cmake/**`・`CMakeLists.txt` の全部で起動する。
- job を対応表に足すとき、有効化・停止の手順、判定の細部、credit の見積もりは
  [circleci-pilot.md の「PR offload」](circleci-pilot.md#pr-offload) に従う。
