# macOS の job を外部の macOS runner に振り分ける

GitHub Actions の無料プランで同時に動く macOS の job は 5 本までで、PR の macOS の job が
runner を長く待っていました ([pr-vs-dev-matrix.md](pr-vs-dev-matrix.md))。macOS の分を補うため、
一部の macOS の job は外部の macOS runner でも回せるようにしてあります。

- GetMac: ラベル `getmac-sequoia` (macOS 15.6.1、Apple Silicon、Xcode 16.4)。
- Groundbox: ラベル `groundbox-macos-6vcpu` (macOS 26、Apple Silicon、Xcode 27.2、6 vCPU / 7 GB)。

**既定では何も変わりません。** リポジトリ変数を `true` にしたときだけ、その runner に振ります。

## 切り替える変数

| 変数 | `true` のとき | それ以外 (未設定・`false`・ほかの値) |
|---|---|---|
| `MACOS_GETMAC_ENABLED` | 下の GetMac の job を `getmac-sequoia` で回す | 今の GitHub-hosted のラベルで回す |
| `MACOS_GROUNDBOX_ENABLED` | 下の Groundbox の job を `groundbox-macos-6vcpu` で回す | 今の GitHub-hosted のラベルで回す |

- 変数を `true` にしても、外部に振るのは「同じリポジトリから dev への pull request」と「dev への
  push」だけです。fork の PR、dev 以外への PR、tag の push、release、workflow_dispatch、schedule は、
  変数にかかわらず GitHub-hosted で回ります。
- 式は `vars.X == 'true'` の形です (`!= 'false'` の形にすると、未設定で外部が選ばれる)。
- job の表示名と `matrix.os` の値は変わりません。変わるのは `runs-on` だけです。PR / dev の
  job の一覧、matrix の `exclude`、CircleCI の経路の検査 (`tests/scripts (macos-latest)` を名前で
  探す) は、名前と `matrix.os` で job を見つけるためです。

## 振り分ける job

| workflow | job | 外部 runner | 外部で使う道具の入れ方 |
|---|---|---|---|
| `swift-g2p-ci.yml` | `swift test (..., Xcode 16.4)` | GetMac | Xcode 16.4 は image にある (`xcode-select` の固定は残す)。Rust は `dtolnay/rust-toolchain`、`cargo-binstall` は `taiki-e/install-action`、cbindgen は `cargo binstall` |
| `g2p-python-ci.yml` | `test (macos-latest, *)` | Groundbox | `astral-sh/setup-uv` が uv と Python を入れる |
| `g2p-rust-ci.yml` | `test (macos-latest, *)` | Groundbox | `dtolnay/rust-toolchain` |
| `go-ci.yml` | `unit-test (macos-latest)` | Groundbox | `actions/setup-go` (版は `src/go/.go-version`) |
| `test-japanese-tts.yml` | `Build and test Japanese TTS (macos-latest)` | Groundbox | `build-piper.yml` の `runner` input。cmake / ninja / wget は Homebrew、ONNX Runtime は `sudo` で `/usr/local` に置く。e2e は `actions/setup-python` |
| `ci.yml` | `cpp-tests / C++ Release on macos-latest` (dev は Debug も) | Groundbox | `_build-test-cpp.yml` の `macos-runner` input。cmake / ccache / wget は Homebrew、ONNX Runtime は `sudo` で `/usr/local` に置く |
| `scripts-tests.yml` | `tests/scripts (macos-latest)` | Groundbox | `actions/setup-python` (3.13)。bash 3.2 と BSD の道具の検査は macOS 26 でも成り立つ |

GetMac には Go と Rust が入っていません。Rust は action で入るので Swift の job は振れますが、
Go が要る job は GetMac に振りません。

振らない job:

- Xcode を固定する job のうち Xcode 16.4 以外 (`swift-g2p-ci.yml` の 16.0 / 26.3) と、
  `release-shared-lib.yml` の job。GetMac は Xcode 16.4 だけ、Groundbox は Xcode 27.2 だけです。
- 配布物を作る job (`release-*.yml`、`dev-build-all.yml`、`build-all-platforms.yml`、`csharp-ci.yml`
  の `macos-15` の CLI、`rust-tests.yml` / `go-ci.yml` の dev の `build`)。macOS のデスクトップ向けの
  build は deployment target を指定していないので、macOS 26 で作ると配布物の最低 OS が 26 に
  上がりえます。`build-piper.yml` と `_build-test-cpp.yml` は、`runner` / `macos-runner` を渡さない
  呼び出し (release 系を含む) では今のラベルのままです。
- 署名・公開・tag・release に関わる job。`pull_request_target` は使いません。

## fork と release を振らない理由

- fork の PR は、外部 runner の上で第三者のコードを動かすことになります。外部 runner は
  self-hosted として登録されるので、GitHub-hosted のような使い捨ての保証をこのリポジトリからは
  確かめられません。fork の判定は `runs-on` を決める式 (各 workflow の `changes` job の出力
  `macos-runner`、`swift-g2p-ci.yml` は matrix の `runner`) に書きます。job の `if:` で
  `head.repo` を読むと `scripts/check_fork_pr_comment_guard.py` が落ちます。
- tag・release・dispatch・schedule は、外部 runner が止まっているとリリースや定期の検査が止まります
  (`g2p-python-ci.yml` の `build` は `test-macos` を、`g2p-rust-ci.yml` の `build` は
  `test-macos-windows` を待つ)。これらは GitHub-hosted のままにします。

## 無料枠と月の目安

| runner | 枠 | 月の目安 |
|---|---|---|
| GetMac | OSS 向け: VM 2 台、月 2,000 分 | 1,600 分 (20% を残す) |
| Groundbox | 通常枠: 3,000 credit。6 vCPU は 1 分 7 credit で、約 428 分。スポンサー枠は未確認 | 4,000 分 (20% を残す)。通常枠だけのときは約 340 分 |

### 何を振るかの根拠 (2026-12-25〜28 の実測)

- macOS の job が runner を得るまでの待ちは p50 29 分 / p90 95 分でした (Windows 2.9 / 16.6 分、
  Linux 11 / 43 分)。runner が付かないまま取り消された macOS の job は、走った macOS の job の 31% です。
- 待っていた時間の 99% は、このリポジトリで走っていた macOS の job が 4 本以下でした。待ちの主な
  原因は、このリポジトリの 5 本の枠ではなく、アカウント全体か GitHub 側の macOS の供給です。
- required gate が緑になった PR のうち 81% は、最後に終わった job が macOS (か、それを待つ job)
  でした。macOS の待ちが 0 なら、gate は PR 1 件あたり平均 48 分早く緑になります。
- macOS の消費は月およそ 6 万分 (PR 2.2 万分、dev push 3.5 万分) で、外部の無料枠には全部は
  収まりません。そこで、実行が短く待ちが長い job (G2P Python・Rust、tests/scripts、日本語 TTS の
  build) から振ります。python-tests の macOS (PR だけで月約 8,800 分) は 1 本で Groundbox の枠を
  超えるので振りません。
- C++ Release の macOS (上の表の `ci.yml`) も PR だけで月約 6,800 分あり、Groundbox の 4,000 分の
  目安を 1 本で超えます。Groundbox の変数を `true` にする前に、枠 (スポンサー枠の有無) を確かめ、
  足りなければ `ci.yml` の振り分けを外してから有効にします。
- 上の数字は年末の 2.5 日からの外挿なので、ぶれが大きいです。有効にした後は各社の管理画面の
  使用量で見直します。

外部 runner の同時実行は台数で決まります (GetMac は 2 台)。PR の macOS の job が並ぶと、外部の
runner の空きを待ちます。使った分は各社の管理画面で月に一度確かめ、目安を超えそうなら変数を
`false` に戻します。

## 有効にする手順

1. 手動のスモークを dev で回す: GetMac は `gh workflow run getmac-macos-g2p.yml --ref dev`、
   Groundbox は `gh workflow run groundbox-macos-g2p.yml --ref dev`。どちらも required の検査の
   外にあり、次を確かめます。
   - toolchain の版 (`sw_vers`、`xcodebuild -version`、`rustc -Vv`)。
   - パスワード無しの `sudo`。GetMac は `/Applications/Xcode_16.4.app` と iOS simulator の
     runtime、Groundbox は Homebrew。
   - G2P の `cargo test`。
2. 緑なら、リポジトリ変数を `true` にする。次に始まる run から外部で回ります。
3. 最初の数回の run で、振った job が緑か、待ち時間が減ったかを見ます。

## 止める・切り戻す

- 変数を `false` にする (または削除する) と、次に始まる run から GitHub-hosted に戻ります。
  workflow の変更は要りません。
- 変数を変える前に queue に入った job は、外部のラベルのまま待ち続けます。外部 runner が
  止まっているときは、その run を cancel してから re-run し、job が GitHub-hosted の runner で
  始まったかを job の画面の runner 名で確かめます。
- 外部 runner が job を取らないと、job は queue に残り、`required-gate/all-workflows` は
  pending のままです。`timeout-minutes` は job が始まってからしか効きません。
- `rerun-runner-cancels.yml` が自動で re-run するのは、GitHub が「runner が取らなかった」と
  annotation を付けた cancel だけです。外部 runner の待ち切れは自動では re-run されません。
  required gate の診断と dev-failure-notifier の表は、どちらの場合も「runner が付かなかった」と
  表示します。

## cache

外部 runner の cache の entry は GitHub-hosted のものと分けます。macOS 26 / Xcode 27 で作った
build の cache は macOS 15 のものではないためです。振る job は job の `env.MACOS_RUNNER` に
外部のラベル (GitHub-hosted では空) を持ち、cache の key の先頭に付けます (setup-uv は
`cache-suffix`、`go-cache` は `key-prefix`)。GitHub-hosted の key は変わりません。

分けない entry: `ort-cache` (検証済みの ONNX Runtime のダウンロード) と `nltk-data` (固定した
nltk_data) は、どの macOS でも中身が同じです。`g2p-rust-ci.yml` の `Swatinem/rust-cache` は
Ubuntu でだけ保存するので、外部 runner は読むだけです。

## 検査

- `tests/scripts/test_macos_external_runner_routing.py`: 変数の組み合わせ (未設定 / GetMac だけ /
  Groundbox だけ / 両方 / `false` / ほかの値) と、fork の PR・main への PR・tag・main への push・
  release・schedule・dev での dispatch で全 workflow を展開し、振る job だけが外部のラベルに
  変わること、名前が変わらないこと、reusable workflow の input、cache の key を確かめます。
- `scripts/ci_job_matrix.py` の `EXTERNAL_RUNNER_OS` が外部のラベルを macOS と見なします
  (`.github/actionlint.yaml` の self-hosted の labels と一致することをテストが確かめる)。
  使ってよいラベルは `getmac-sequoia` と `groundbox-macos-6vcpu` だけです。
- actionlint は式の中のラベルを検査しないので、ラベルの綴りは上のテストが見ます。

## 前提 (外部 runner の側で確かめること)

- 使い捨てか、持続か。C++ の build は `brew uninstall cmake` / `brew install` と `sudo cp` で
  ホストを書き換え、Swift の job は `sudo xcode-select -s` で Xcode を選びます。持続型の runner
  では、前の job の状態が次の job に残ります。
- パスワード無しの `sudo` と Homebrew があること (スモークが確かめる)。
- 同時に動ける job の数。
