# GitHub Actions キャッシュの書き込み方針

GitHub Actions のキャッシュは、リポジトリ全体で 10 GB までです。上限を超えると、
古いものから追い出されます。この文書は、どの run がキャッシュを書いてよいかの決まりと、
workflow にキャッシュを足すときの書き方をまとめます (#1099)。

## 決まり: 保存は dev だけ、PR は復元だけ

キャッシュを保存してよいのは、`github.ref == 'refs/heads/dev'` の run だけです。
dev への push と、dev で動く schedule / workflow_dispatch が当たります。
PR、tag の push、ほかのブランチでの dispatch は、復元だけをします。
schedule で動く workflow の save を、`github.event_name == 'push'` で絞りません。dev の push に
paths があると push が何週間も来ないことがあり、schedule の run が保存しないと entry が消えます
(以前の security-audit の cargo-audit。`test_scheduled_workflows_save_on_their_dev_schedule_too`)。

- PR の ref (`refs/pull/N/merge`) で保存したキャッシュは、その PR でしか使えません。
  それでも 10 GB の枠を使うので、すべての PR が復元する dev のキャッシュを押し出していました。
  2026-12-17 の時点では、PR #1272 の uv-venv (3.7 GB) や NuGet (1 件 370〜500 MB) が、
  PR の ref に書かれていました。
- tag の ref で保存したキャッシュも、同じ tag の再実行でしか使えません。
- PR は dev のキャッシュを復元できます。そのため、key には ref / PR 番号 / run id を入れません。

保存は job の最後にあることが多いので、dev の run が次の push でキャンセルされると、
何も保存されません。キャッシュを保存する workflow は、dev の run をキャンセルしない
`cancel-in-progress: ${{ github.ref != 'refs/heads/dev' }}` にします
([dev-push-triggers.md](dev-push-triggers.md)、`tests/scripts/test_dev_push_triggers.py`)。

`tests/scripts/test_ci_cache_write_policy.py` が、すべての workflow と composite action
についてこの決まりを検査します。キャッシュを書く action を新しく使うと、
分類されるまでこのテストが落ちます。

## アクションごとの書き方

| 書き込み元 | 書き方 |
|---|---|
| `actions/cache` | 使わない。`actions/cache/restore` (`id` を付ける) と、`if: github.ref == 'refs/heads/dev' && steps.<id>.outputs.cache-hit != 'true'` を付けた `actions/cache/save` (`key: ${{ steps.<id>.outputs.cache-primary-key }}`) に分ける。restore に `if:` があるときは、save の `if:` にも同じ条件を入れる |
| `Swatinem/rust-cache` | 書くのは [決まった job だけ](#rust-の-entry-を書く-job-を絞る)。その job は `save-if: ${{ github.ref == 'refs/heads/dev' }}` (matrix は `&&` で 1 つに絞る)。ほかはすべて `save-if: false` で、`shared-key` で別の job の entry を読むか、何も読まない |
| `astral-sh/setup-uv` | `save-cache: ${{ github.ref == 'refs/heads/dev' }}` |
| `actions/setup-go` | `cache: false` にする。`./.github/actions/go-cache` の `mode: restore` を setup-go の直後に、`mode: save` を job の最後に置く |
| `actions/setup-node` | `cache:` は使わず、`package-manager-cache: false` にする。npm のキャッシュが要るなら `./.github/actions/npm-cache` を使う (置き方は go-cache と同じ) |
| `actions/setup-python` / `setup-java` / `setup-dotnet` | `cache:` は使わない。要るなら `actions/cache/restore` と `actions/cache/save` で扱う |
| `docker/build-push-action` の `cache-to` | `${{ github.ref == 'refs/heads/dev' && '<spec>' \|\| '' }}`。`cache-from` はそのまま |
| `docker/setup-qemu-action` | `cache-image: false` |
| `aquasecurity/trivy-action` | `cache: 'false'` と `cache-dir` を指定し、DB を日付 key の restore と dev 限定の save で扱う |
| `golangci/golangci-lint-action` | `skip-save-cache: ${{ github.ref != 'refs/heads/dev' }}` |
| `gradle/actions/setup-gradle` | 既定のまま (既定ブランチ = dev でだけ書く) |

`gitleaks/gitleaks-action` は gitleaks の binary (約 6 MB) をキャッシュし、
止める入力がありません。key が版で決まるので、dev に entry があれば PR は書きません。
このため、例外として扱います。

## PR だけで動く workflow のキャッシュ

push や schedule で dev に乗らない workflow (C++ ABI Check、
build-piper を呼ぶ workflow、tag で動く release 系など) では、dev 限定の save が一度も動きません。
キャッシュを使うなら、同じ key と path の entry を dev 側で保存しておく必要があります。
保存する側の条件は、schedule で動くか、paths の指定が無い dev の push で動くかのどちらかです。
paths 付きの push は、何週間も動かないことがあります。7 日読まれなかった entry は消えます。
2026-12 には、Android Build の PR が `ort-android-*` を見つけられませんでした。
Maven Central から毎回ダウンロードし、HTTP 429 で落ちました (run 49970286146)。

`test_restores_outside_dev_have_a_dev_provider` がこれを検査します。対象は、
dev で動かない workflow にある `actions/cache/restore` と、cache 用の composite
(`go-cache`、`npm-cache`、`ort-cache`、`fetch-campplus`、`nltk-data`) です。
理由があって dev 側に保存する run が無いものは、`NO_DEV_PROVIDER` に理由付きで載せます。

| 種類 | 扱い |
|---|---|
| 版で決まる外部のダウンロード物 (ONNX Runtime の Android AAR と NuGet パッケージ) | `./.github/actions/ort-cache` で読む。key と path はこの composite が決め、読む側すべてで共通にする。`.github/workflows/cache-warm.yml` が保存する。この workflow は、版を変えるファイルを触る dev の push と、週 2 回の schedule (7 日で消えるのを防ぐため) と、dispatch で動く。ダウンロードと save だけをして、build はしない。新しい版や platform を読む側に足したら、cache-warm.yml の matrix にも足す (足さないとテストが落ちる)。NuGet の entry には lib/ と include/ のほかに、パッケージの LICENSE と ThirdPartyNotices.txt も入る (`cmake --install` が同梱するため。key 末尾の `-v2` はこの中身の版)。build-piper.yml と _build-test-cpp.yml は、この directory を CMake に `-DONNXRUNTIME_DIR` で渡す (渡さないと `cmake/OnnxRuntime.cmake` が build ごとに NuGet から取り直す)。go-ci.yml と runtime-parity-deep.yml も、Go が読む ORT (1.24.4、linux-x64) をこの composite で取る。両方とも dev の push で動くので、cache-warm.yml には載せない |
| cpp-abi-check の ccache | Actions キャッシュは使わない。ccache は job の中だけで使う (dev への push でも回るようになったが、push 前の commit との比較で毎回 2 回 build するだけなので温めない)。同じリポジトリの PR は CircleCI の `cpp-abi-check` で回り、ccache は CircleCI の cache に持つ ([circleci-pilot.md](circleci-pilot.md#pr-offload)) |
| fuzz-smoke の cargo-fuzz の target、release-shared-lib の g2p-apple の cargo | Actions キャッシュをやめた。PR と tag でしか動かないため、保存しても使われない |
| build-linux-armv7 の `ort-armv7` | 例外。PR では、キャッシュが無いときに検証済みの ORT armv7 asset をダウンロードする。ソースからの build を保存するのは、paths に当たる dev への push と、dev で dev-build-all を dispatch したとき |
| release-shared-lib と swift-g2p-ci の cbindgen | Actions キャッシュをやめた。`cargo binstall` でビルド済みを入れる ([cargo のツール](#cargo-のツールはビルド済みを入れる)) |
| g2p-go-publish の go-cache | 例外。Linux の entry は codeql.yml (schedule) が保存する。無いときは、module proxy からダウンロードするだけ |
| 英語 G2P の NLTK データ (cmudict と perceptron tagger の zip) | `./.github/actions/nltk-data` で読む。`$RUNNER_TEMP/nltk_data` を復元してから `scripts/fetch_nltk_data.py` を回し、`NLTK_DATA` を export する。key は `nltk-data-<runner.os>-<hashFiles(script, action)>` で、固定した nltk_data の commit と sha256 の表は script にあるので、固定を変えれば別の entry になる。script は hit のときも復元した zip の sha256 と大きさを確かめ、欠けたものと違うものだけを取り直す。save は dev だけで、script が通った後。保存する側は scripts-tests.yml (paths の無い dev の push、3 OS) など。2026-12-25 に raw.githubusercontent.com の HTTP 503 が 6 回の再試行を超えて python-tests と Public Base Runtime Verification を落としたため。CircleCI の `scripts-tests-ubuntu` は同じ考え方で `~/nltk_data` を `restore_cache` / `save_cache` に持つ |

`Swatinem/rust-cache` の key には job id が入ります。このため、PR だけで動く
public-api-diff と、tag や dispatch で動く release 系の job (release-rust、g2p-rust-publish)
は、dev の entry を見つけられません。これらは `save-if: false` で保存もしないので、
キャッシュは効いていません (容量も使いません)。PR だけで動く integration-tests-issue-426 は、
`shared-key: test` で rust-tests.yml の `test` が保存する Linux の entry を読みます。

例外として、`piper-plus-cli` の release build (`cargo build --release -p piper-plus-cli`) は、
`shared-key: piper-plus-cli-release` と `workspaces: src/rust -> target` で 1 つの entry を使います。
この build は `./.github/actions/build-cli` の中だけにあり、`multi-runtime-rtf.yml`、
`public-base-runtime.yml`、`cli-help-extract.yml` の 3 本から呼ばれます。shared-key を付けると
key から job id が外れるので、呼ぶ job が違っても同じ entry を読みます。以前は 3 本が
別々の key (`multi-runtime-rtf-rust-*`、`cargo-cli-help-*`、rust-cache の既定) で同じ build を
保存していました。`tests/scripts/test_build_cli_action.py` が、呼ぶ 3 本の workflow に rust-cache が無いことと、composite の中の rust-cache が 1 つであることを検査します。
`runtime-parity-deep.yml` の `dump-rust` も同じ `cargo build --release -p piper-plus-cli` をするので、
この entry を `save-if: false` で読みます。
`setup-uv` の key には workflow や job が入らないので、同じ Python の版であれば、
PR だけで動く job も dev の entry を読めます。
`setup-gradle` の Gradle User Home の key (`gradle-home-v2|<OS>|<job id>[...]`) には
job id が入ります。dev で動かない job (bundle-size-gate の `bundle-size` など) は、
毎回空のキャッシュから依存を解決します。

## ビルド済みの CLI を workflow の間で使い回す

`multi-runtime-rtf.yml`、`public-base-runtime.yml`、`cli-help-extract.yml` は、
Rust / Go / C# / C++ の CLI をそれぞれ自前でビルドしていました。2026-12-17 の run では、
1 回のビルドに Rust 24〜27 秒 (rust-cache が当たったとき。外れると 100〜139 秒)、
C++ 59〜131 秒 (別に apt が 10〜35 秒)、C# 26〜41 秒、Go 15〜30 秒かかっていました。
3 本は同じソースから同じ CLI を作ります。dev の push では RTF と public base が同時に動き、
変わっていないランタイムの CLI も毎回作り直していました。

`./.github/actions/build-cli` (composite) は、ビルド済みの CLI を
`$RUNNER_TEMP/piper-cli/<runtime>` に置きます。key は次のものから作ります。

- OS、ディストリビューション (`ImageOS`、例: `ubuntu24`)、CPU アーキテクチャ。
  `ImageOS` は OS の版が変わるときだけ変わり、週ごとのイメージ更新 (`ImageVersion`) では変わりません
- ツールチェーンの版 (`rustc -vV`、`go version`、`dotnet --version`、gcc と cmake と ORT の版)
- コンパイラやビルドツールが読む環境変数 (`RUSTFLAGS`、`CARGO_*`、`CFLAGS`、`GOFLAGS`、
  `CGO_*`、`DOTNET_*` など)。呼ぶ側がこれを変えると、別の entry になります
- ビルドが読むファイルすべての `hashFiles` (lock ファイルを含む。Rust は
  `src/python/g2p/.../pua.json` も `include_str!` で読む)
- composite 自身 (ビルドのフラグはここに書く)

key が完全に一致したときだけ復元し、`restore-keys` は付けません (別のソースのバイナリを
渡さないため)。外れたときはビルドし、dev では保存します。保存の決まりはほかの
キャッシュと同じです。C# は全 RID の ONNX Runtime を出力に含める (約 170 MB) ので、
runner の RID 以外の `runtimes/` と、実行に要らない `*.pdb` を消してから保存します。
1 entry の大きさは、Rust 約 95 MB (ORT を静的にリンク、macOS での実測)、C# 約 40 MB、
C++ 約 2 MB、Go 約 12 MB です (いずれも圧縮前)。

reusable workflow (`workflow_call`) と artifact にはしませんでした。reusable workflow の
job と artifact は呼んだ側の run に属します。3 本はそれぞれ別の run なので、ビルドは
3 回のままになります。さらに、ランタイムごとに job が 1 つ増えます。Free プランでは同時に
動ける job の数に上限があり、待つ段も 1 つ増えます。

使い回したバイナリには、ビルドした run のコミットが入っていることがあります
(Go の VCS 情報、C# の SourceLink)。この CLI からコミットを読まないでください。

public-base-runtime の infer job が回していた Go の `TestLoadConfig_*` と C++ の
`test_phonemize_config` は、ここでやめました。同じテストを `go-ci.yml` (`go test ./...`) と
`CI / cpp-tests` (ctest) が、`src/go` と `src/cpp` の変更のたびに回しています。

## Gradle の依存解決と Maven Central の HTTP 429

repo.maven.apache.org は、GitHub の runner に HTTP 429 を返します。
Gradle Plugin Portal も Maven Central にある artifact はこの host へ redirect するので、
`mavenCentral()` と `gradlePluginPortal()` は同時に落ちます。
Gradle は 429 のときに次の repository を試さず、plugin では
`Plugin [id: ...] was not found` とだけ出します。同じ runner からの再試行も、
`--refresh-dependencies` を付けても通りません。
2026-12-10〜17 の 8 日で、bundle-size-gate と kotlin-g2p-ci の Gradle の job は 48 回落ちました。ログを読めた 47 回は、すべてこの依存解決の失敗でした。

`./.github/actions/gradle-resolve` は、最初の Gradle の実行の前に
`maven-central-mirror.gradle` を `$GRADLE_USER_HOME/init.d/` に置きます。
この init script は、Google の Maven Central の mirror
(`maven-central.storage-download.googleapis.com`) を、settings が宣言する repository の前に足します。
中身は Maven Central と同じです。mirror に無いものは 404 になり、従来の repository へ進みます。
CI だけの設定で、`android/settings.gradle.kts` は変えません。

## Android NDK はキャッシュしない

Android の build (kotlin-g2p-ci、release-kotlin-g2p、bundle-size-gate、release-shared-lib の
build-android) は、`./.github/actions/android-ndk` で NDK を用意します。版は
`27.3.13750724` (r27d) の 1 つで、`android/*/build.gradle.kts` の `ndkVersion` と同じです。
`tests/scripts/test_android_ndk_pin.py` が、版のずれと、この action を通らない NDK の取得
(`nttld/setup-ndk`、job の中の `sdkmanager "ndk;..."`) を落とします。

- ubuntu-24.04 の image には、この版が `$ANDROID_HOME/ndk/27.3.13750724` に入っています
  (image 20261129: 27.3.13750724 が既定、ほかに 29.0 と 30.0)。action はその場所を
  `ANDROID_NDK_HOME` に入れるだけで、ダウンロードしません。
- image から消えたときは、同じ版を image の `sdkmanager` で入れます (license は image で
  承認済み)。別の版に切り替えることはしません。`$ANDROID_NDK_LATEST_HOME` は image の
  更新で版が変わるので、使いません。
- Actions のキャッシュには入れません。2026-12-17 の run 50118060185 では、
  `sdkmanager "ndk;26.1.10909125"` が 1 回 12〜32 秒 (ダウンロード約 2 秒、展開約 10 秒) でした。
  展開後に約 2 GB ある NDK を復元しても速くならず、10 GB の枠の大きな部分を使います。

以前は、Android の job ごとに `android-actions/setup-android` (license の承認で約 10 秒) と
NDK 26.1 のダウンロードをしていました。さらに Gradle の job は、`ndkVersion` の無い
`:piper-plus` module のために AGP の既定の NDK 27.0.12077973 も取っていました (約 22 秒)。
setup-android は、emulator の system image を取る L3 (instrumented-tests) の job にだけ残します。
android-build.yml は、kotlin-g2p-ci の build-native と同じ 3 ABI の `.so` を dev の push で
もう一度 build していたので、削除しました。jniLibs の ZIP (`piper-plus-android`) は、
kotlin-g2p-ci の `package-android` が build-native の artifact から作ります。

## cargo のツールはビルド済みを入れる

CI で使う cargo のツールは、`cargo install` でソースから build せず、ビルド済みの
バイナリを版を固定して入れます。build した binary を Actions キャッシュに置く方法は、
PR が dev の entry を見つけられないことが多く (cbindgen は直近 5 run、cargo-audit は
直近 6 run 中 4 run で miss)、miss のたびに build していました。

| ツール | 入れ方 | 以前の `cargo install` (2026-12 の run) |
|---|---|---|
| wasm-pack、cargo-deny、cargo-mutants、cargo-audit、cargo-cyclonedx | `taiki-e/install-action` (各ツールの release の binary。sha256 は install-action の manifest が固定) | cargo-audit 126〜181 秒 (キャッシュ miss 時)、cargo-cyclonedx 40〜60 秒 (毎回) |
| cargo-public-api (public-api-diff)、cbindgen (swift-g2p-ci、release-shared-lib) | `taiki-e/install-action` で cargo-binstall 1.29.0 を入れ、`cargo binstall --only-signed --disable-strategies compile` | cargo-public-api 54〜82 秒 (毎回)、cbindgen 38〜63 秒 (キャッシュ miss 時) |

cargo-public-api は release に binary を出さず、cbindgen は Linux 向けしか出しません。
install-action にも manifest が無いので、cargo-binstall が QuickInstall
(`cargo-bins/cargo-quickinstall` の release) の build を取ります。`--only-signed` で
QuickInstall の署名を確かめ、`--disable-strategies compile` でソースからの build に
黙って戻ることを防ぎます。ビルド済みが取れないときだけ、警告を出して `cargo install` で
build します。どの経路でも、入れた後に `--version` で版を確かめます。
cargo-public-api の版 (0.52.0) は rustdoc JSON を読む nightly (`RUSTDOC_NIGHTLY`) と
組で固定しているので、片方だけを上げないでください。
`tests/scripts/test_cargo_tool_install.py` が、`cargo install` が fallback 以外で
使われていないことと、版の固定を検査します。

## CMake が取得する archive

C++ の build (build-piper.yml、_build-test-cpp.yml) は、configure の前に
`scripts/prefetch_cmake_deps.py --best-effort "$RUNNER_TEMP/cmake-deps"` を実行し、
googletest、fmt、spdlog、pyopenjtalk-plus (Windows の build-piper では ORT の NuGet
パッケージも) を取得します。取得は urllib で行い、HTTP 408/429/5xx と通信エラーは
間隔を倍にしながら (5、10、20、40 秒) 5 回まで再試行し、mirror も順に試し、hash を確かめます。
CMake には `-DPIPER_DOWNLOAD_CACHE_DIR` で渡します。`cmake/DownloadCache.cmake` が各
archive を ExternalProject / FetchContent の DOWNLOAD_DIR に置き、download step は
URL_HASH が合えば network を使いません。合わなければ削除して、これまでどおり network
から取ります。取得に失敗しても警告だけを出し、CMake 自身の取得に任せます。

理由: CMake の download は、一部の curl のエラー (接続、DNS、timeout、TLS) を
合計 85 秒ほどしか再試行しません。Windows では証明書の失効確認を省けないため、
googletest の取得が CRYPT_E_REVOCATION_OFFLINE で落ちました。
ExternalProject_Add に `DOWNLOAD_TRIES` という option はありません
(書くと直前の `TLS_VERIFY` の値に混ざり、TLS の検証が無効になっていました)。

## Rust の entry を書く job を絞る

dev だけが書くようにしても、dev 自身が書く量が 10 GB を超えていました。2026-12-25 の
内訳 (`gh api repos/<owner>/<repo>/actions/caches`) は次のとおりです。50 本、10.48 GB で、
すべて `refs/heads/dev` の entry でした。一番古い entry も前日 (2026-12-24) に作られたもので、
1 日もたたずに入れ替わっていました。

| 接頭辞 | 本数 | 大きさ |
|---|---|---|
| `v0-rust-` (rust-cache) | 9 | 6.91 GB |
| `*-nuget-` (csharp-ci) | 2 | 1.10 GB |
| `pip-` (scripts-tests) | 3 | 0.60 GB |
| `setup-uv-` | 8 | 0.41 GB |
| `buildkit-blob-` / `index-` (docker-build) | 12 | 0.35 GB |
| `uv-venv-precommit-` | 1 | 0.29 GB |
| `wavlm-base-plus-` (python-tests) | 1 | 0.22 GB |
| `go-` / `npm-` / `pre-commit-` / campplus / ORT / gitleaks / lychee | 14 | 0.61 GB |

Rust の 9 本は、`test` の Linux (1.60 GB) と Windows (1.09 GB)、`python-bindings` の
Windows / Linux / macOS (0.96 / 0.88 / 0.88 GB)、`coverage` (0.55 GB)、
`workspace-all-features-check` (0.37 GB)、`msrv` (0.36 GB)、`wasm-test` (0.22 GB) でした。
`test` の macOS、`build` の 3 target、wasm の 4 variant、build-cli の release build、
ccache の entry は、どれも追い出されて残っていませんでした。

PR は dev の entry を読むだけです。PR が読まない dev の entry は、次の dev の run にしか
効かないのに、PR が読む entry を押し出します。このため、rust-cache を書くのは、PR が
同じ entry を読む job だけにします。書く job と式は `test_ci_cache_write_policy.py` の
`RUST_CACHE_WRITERS` に固定し、ほかの rust-cache はすべて `save-if: false` にします。

| job | 扱い | 理由 |
|---|---|---|
| `rust-tests.yml` の `test` (3 OS)、`clippy` | 書く | PR が同じ OS で回す。Linux の `test` は shared-key `test` で 4 つの job が読む |
| `rust-tests.yml` の `python-bindings` | Ubuntu の 3.13 だけが書く | PR は Ubuntu で 3 つの版、macOS と Windows で 1 つずつを回す。macOS / Windows の 2 本 (1.84 GB) をやめる |
| `rust-tests.yml` の `build` | Linux だけが書く | PR は Linux の target だけを build する |
| `rust-tests.yml` の `msrv`、`coverage`、`wasm-test`、`wasm-build.yml` の `wasm-test` | 書かない | ほかの job が読まない entry (合わせて 1.13 GB と wasm-build の分)。PR では毎回 cold build になる |
| `build-wasm-reusable.yml` の `build` | multilingual だけが書く (shared-key `wasm-release`) | 4 variant が 4 本書いていた |
| `consumer-contracts.yml`、`integration-tests-issue-426.yml` | 書かない。shared-key `test` を読む | 依存の大半が `test` の build と同じ |
| `runtime-parity-deep.yml` の `dump-rust` | 書かない。shared-key `piper-plus-cli-release` を読む | build-cli と同じ build |
| `public-api-diff.yml`、`mutation-testing.yml`、`release-rust.yml`、`g2p-rust-publish.yml` | 書かない | dev で動かないか、週 1 回の schedule だけが読む (7 日読まれない entry は消える) |

これで dev が書く Rust の entry は、`test` 3 本、`python-bindings` 1 本、`clippy` 1 本、
`build` 1 本、g2p-rust-ci の 2 本、wasm 1 本、build-cli 1 本の 10 本になります。
2026-12-25 に残っていた 9 本のうち 2.97 GB (python-bindings の macOS / Windows、coverage、msrv、wasm-test)
は書かれなくなります。

### ccache の上限

ccache は既定で 5 GB まで溜めます。`_build-test-cpp.yml` の ccache は `restore-keys` で
前の entry を復元し、key (CMakeLists.txt の hash) が変わると保存し直すので、entry が
少しずつ大きくなります。job の `env:` に `CCACHE_MAXSIZE: 500M` を置き、古い object から
捨てさせます (2026-12-25 には ccache の entry が追い出されていて、実際の大きさは測れていません)。`test_saved_ccache_has_a_size_limit`
が、ccache を保存する job に 1G 以下の `CCACHE_MAXSIZE` があることを検査します。
build-linux-armv7 と pre-commit は、ccache を Actions キャッシュに保存していません
(armv7 は job の中で使うだけ)。

## Rust と NuGet の entry を job の間で共有する

`Swatinem/rust-cache` は、既定では job ごとに別の entry を作ります。2026-12-17 には
約 25 の job が別々に書き、10 GB の枠に押されて Rust の entry が 0 件になっていました。
同じ target と同じ種類の build をする job は、`shared-key` で 1 つの entry を共有し、
書くのは代表の job だけにします。ほかの job は `save-if: false` で読むだけにします。

| shared-key | 書く job (dev だけ) | 読むだけの job |
|---|---|---|
| `test` (debug の test build、OS ごと) | `rust-tests.yml` の `test` | `g2p-rust-ci.yml` の `test` (stable) と `test-features`、`consumer-contracts.yml` の `cli` (rust)、`integration-tests-issue-426.yml` の `rust-integration` |
| `workspace-all-features-check` (`--workspace --all-features` の check / clippy) | `rust-tests.yml` の `clippy` | `rust-tests.yml` の `check` |
| `piper-plus-cli-release` (`cargo build --release -p piper-plus-cli`) | `./.github/actions/build-cli` | `runtime-parity-deep.yml` の `dump-rust` |
| `wasm-release` (wasm-pack の release build) | `build-wasm-reusable.yml` の `build` (variant `multilingual`) | 同じ job のほかの 3 variant、`runtime-parity-deep.yml` の `dump-wasm` (multilingual の Rust WASM G2P) |

- key には OS、CPU、rustc の版、`CARGO*` などの環境変数が入ります。このため、
  共有する workflow どうしで `CARGO_TERM_COLOR` などをそろえます。workflow の `env:` に
  無いときは、rust-cache の step の `env:` に書きます (consumer-contracts、integration-tests-issue-426)。
  `test_shared_key_readers_have_a_writer_with_the_same_key_env` が、読む job ごとに同じ
  shared-key と同じ環境変数で書く job があることを検査します。
  `g2p-rust-ci.yml` の MSRV (1.88) は rustc が違うので別の entry になります。
  書くのは PR でも回る Ubuntu の 1.88 だけです。
- wasm の 4 variant は、以前は variant ごとの key (`wasm-<name>`) で 4 本を書いていました。
  今は multilingual の依存を復元し、feature が違う crate だけを build します。
  書く job が 1 つなので、variant 間で target が混ざった entry は保存されません。
- NuGet (`~/.nuget/packages`) の key は `packages.lock.json` のハッシュです
  (`RestorePackagesWithLockFile`)。`csharp-ci.yml` と `mutation-testing.yml` は
  同じ key を使います。`csharp-ci.yml` は CLI の publish の後に保存するので、
  entry には publish が使う runtime pack も入ります。

## pre-commit の uv venv

`pre-commit.yml` は、hook が `uv run --no-sync` で使う `.venv` をキャッシュします
(key は `uv-venv-precommit-<os>-py3.13-<uv.lock と pyproject.toml の hash>`)。

- venv に入れるのは、`pyproject.toml` の dependency group `precommit` だけです。
  `.pre-commit-config.yaml` の local hook の script が import するものを並べています。
- torch は checkpoint-compat-contract のために入れます。lock は Linux で CUDA 版
  (cu128) に解決するので、CUDA 版とそれが引く `nvidia-*` / `cuda-*` / `triton` を外し、
  lock と同じ版の CPU 版を入れます。
- 以前は workspace 全体を `uv sync --frozen` で入れていて、CUDA 版の torch を含む
  3.7 GB の venv でした。Rust、ccache、ORT、Gradle のキャッシュが 10 GB の枠から
  追い出されていました。今は disk で約 1.1 GB、キャッシュでは約 0.3 GB です。
- `astral-sh/setup-uv` のパッケージキャッシュ (`~/.cache/uv`) は使いません (`enable-cache: false`)。
  2026-12-25 には、venv (289 MB) とは別に 303 MB の entry を dev に書いていました。
  setup-uv は `uv.lock` の hash の key と完全に一致する entry しか復元しません。
  `uv.lock` が変わると両方が外れ、変わらなければ venv が当たって `uv sync` は何も取りに行きません。
  どちらの場合も、パッケージキャッシュは読まれません。`.venv` をキャッシュする job で
  setup-uv のキャッシュを有効にすると、`test_jobs_caching_a_venv_do_not_also_cache_uv_packages` が落ちます。
- hook は `UV_NO_SYNC=1` で動かします。`--no-sync` を付けずに `uv run` する hook
  (pre-push-contract-gates) が、workspace 全体を同期しないようにするためです。
  `src/python/g2p` は自分の `uv.lock` を持つので、その `.venv` も sync step で作ります。
- hook の script が新しい third-party module を import したら、`precommit` group に足します。
  足さないと、CI の pre-commit だけが `ModuleNotFoundError` で落ちます。

## docker の build キャッシュ

`docker-build.yml` では、C++ 系の image (`build-cpp-dev`、`build-cpp-inference-*`、
cpp distroless) だけが、dev で `mode=max` の build キャッシュを書きます。
Python 系の image (python-inference、python-inference-cpu、webui、wyoming、
python-train、Python 系 distroless) には build キャッシュを使いません。

- Python 系の Dockerfile は、重い `uv pip install` を `COPY src/python/` の後に置いています。
  `src/python/**` が変わるたびに、その層が作り直されます。
- 2026-12 の dev の連続 5 run では、Python 系のキャッシュから再利用された step はありませんでした。
  一方、export には 1 run あたり 30 分以上かかりました (python-train は 1 回で 4.2 GB)。
- 依存のインストールを `COPY src/python/` より前に置くように Dockerfile を並べ替えれば、
  Python 系にもキャッシュを戻せます。

`trivy-container-scan.yml` (schedule と手動実行だけ) は、同じ Dockerfile を build する
`docker-build.yml` の scope を読むだけで、書きません。PR と dev の push の Trivy scan と
cpp-inference の検査は、`docker-build.yml` の build job が自分の build した image に対して行います。
