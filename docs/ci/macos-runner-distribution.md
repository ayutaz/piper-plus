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
| `MACOS_GETMAC_ENABLED` | 下の GetMac の job を、同じリポジトリから dev への PR と dev への push で `getmac-sequoia` で回す | 今の GitHub-hosted のラベルで回す |
| `MACOS_GROUNDBOX_ENABLED` | 下の Groundbox の job を、同じリポジトリから dev への PR だけ `groundbox-macos-6vcpu` で回す (dev への push は GitHub-hosted のまま) | 今の GitHub-hosted のラベルで回す |

- 変数を `true` にしても、外部に振るのは GetMac は「同じリポジトリから dev への pull request」と
  「dev への push」、Groundbox は「同じリポジトリから dev への pull request」だけです。fork の PR、
  dev 以外への PR、tag の push、release、workflow_dispatch、schedule は、変数にかかわらず
  GitHub-hosted で回ります。
- Groundbox を PR だけにするのは、月の枠に収めるためです (下の「無料枠と月の目安」)。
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
| `scripts-tests.yml` | `tests/scripts (macos-latest)` | Groundbox | `actions/setup-python` (3.13)。bash 3.2 と BSD の道具の検査は macOS 26 でも成り立つ |

GetMac には Go と Rust が入っていません。Rust は action で入るので Swift の job は振れますが、
Go が要る job は GetMac に振りません。

振らない job:

- Xcode を固定する job のうち Xcode 16.4 以外 (`swift-g2p-ci.yml` の 16.0 / 26.3) と、
  `release-shared-lib.yml` の job。GetMac は Xcode 16.4 だけ、Groundbox は Xcode 27.2 だけです。
- `ci.yml` の `cpp-tests` (C++ の macOS)。C++ Release の macOS は PR だけで月約 6,800 分あり、
  1 本で Groundbox の目安を超えるので振りません。
- `test-japanese-tts.yml` の `Build and test Japanese TTS (macos-latest)`。PR だけで月約 1,170 分あり、
  入れると Groundbox の見込みが月約 3,800 分になって、20% を残した目安 (約 3,300 分) を超えます。
  使用額を見て余裕があれば戻します (戻すときは `build-piper.yml` に `runner` input を足す)。
- 配布物を作る job (`release-*.yml`、`dev-build-all.yml`、`build-all-platforms.yml`、`csharp-ci.yml`
  の `macos-15` の CLI、`rust-tests.yml` / `go-ci.yml` の dev の `build`)。macOS のデスクトップ向けの
  build は deployment target を指定していないので、macOS 26 で作ると配布物の最低 OS が 26 に
  上がりえます。reusable の build (`build-piper.yml`、`_build-test-cpp.yml`) は runner を
  受け取らず、呼び出し側のラベルで走ります (テストが確かめる)。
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
| Groundbox | スポンサー: 月 $125 のクレジット (macOS 6 vCPU は $0.03/分で約 4,160 分。Billing の画面は $0.025/分、Runner labels の画面は $0.03/分と書いているので、高いほうで見積もる) | 約 3,300 分 (20% を残す) |

振る job の今の消費 (GitHub-hosted での実測からの外挿。月あたり):

| runner | 振る範囲 | 月の分数 |
|---|---|---|
| GetMac | `swift test (..., Xcode 16.4)` の PR と dev push | 約 1,470 分 (PR 約 790 + push 約 670) |
| Groundbox | 上の表の Groundbox の job の PR だけ | 約 2,650 分、約 $80 (tests/scripts 約 2,430、G2P Rust 約 200、G2P Python 約 20、Go はほぼ 0) |

Groundbox の job (日本語 TTS の build を含めて) を dev への push でも振ると月約 6,500 分、さらに C++ の macOS (PR の Release、dev の
Release と Debug) も振ると月約 1.9 万分になり、どちらも目安を超えます。

### 何を振るかの根拠 (2026-12-25〜28 の実測)

- macOS の job が runner を得るまでの待ちは p50 29 分 / p90 95 分でした (Windows 2.9 / 16.6 分、
  Linux 11 / 43 分)。runner が付かないまま取り消された macOS の job は、走った macOS の job の 31% です。
- 待っていた時間の 99% は、このリポジトリで走っていた macOS の job が 4 本以下でした。待ちの主な
  原因は、このリポジトリの 5 本の枠ではなく、アカウント全体か GitHub 側の macOS の供給です。
- required gate が緑になった PR のうち 81% は、最後に終わった job が macOS (か、それを待つ job)
  でした。macOS の待ちが 0 なら、gate は PR 1 件あたり平均 48 分早く緑になります。
- macOS の消費は月およそ 6 万分 (PR 2.2 万分、dev push 3.5 万分) で、外部の枠には全部は
  収まりません。そこで、実行が短く待ちが長い job (G2P Python・Rust、tests/scripts) から、
  PR の待ちに効く分だけ振ります。python-tests の macOS (PR だけで月約 8,800 分) は
  1 本で Groundbox の目安を超えるので振りません。
- C++ Release の macOS は PR だけで月約 6,800 分あり、1 本で目安を超えるので振りません。
- dev への push の macOS を外に振っても、PR の待ちはほとんど縮みませんでした (dev push の job は
  PR の required gate を待たせない)。Groundbox の枠は PR に使います。GetMac は Swift の 1 本だけで
  push を含めても目安に収まるので、PR と push の両方で振ります。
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

振る job が書く cache は、どれも dev への push のときだけ保存します (PR は読むだけ)。

- GetMac (`swift-g2p-ci.yml`) は dev への push でも振るので、外部 runner の上で cache を保存します。
  macOS 15 / Xcode 16.4 の GetMac と GitHub-hosted の entry を分けるため、job の
  `env.MACOS_RUNNER` に外部のラベル (GitHub-hosted では空) を持ち、cache の key の先頭に付けます。
  GitHub-hosted の key は変わりません。
- Groundbox は PR だけに振るので、Groundbox の上で保存される cache はありません。Groundbox の job
  は `MACOS_RUNNER` を持たず、GitHub-hosted と同じ key で、dev の GitHub-hosted の run が保存した
  entry を読むだけです (Groundbox 用の key を作っても、誰も保存しないので毎回外れる)。読むのは
  uv / pip / Go のダウンロードと build の cache で、macOS 15 で作った entry を macOS 26 で読んでも
  壊れません (uv と pip は platform tag を、Go は compiler の版を見て選び直す)。

分けない entry: `ort-cache` (検証済みの ONNX Runtime のダウンロード) と `nltk-data` (固定した
nltk_data) は、どの macOS でも中身が同じです。`g2p-rust-ci.yml` の `Swatinem/rust-cache` は
Ubuntu でだけ保存するので、外部 runner は読むだけです。

## 検査

- `tests/scripts/test_macos_external_runner_routing.py`: 変数の組み合わせ (未設定 / GetMac だけ /
  Groundbox だけ / 両方 / `false` / ほかの値) と、fork の PR・main への PR・tag・main への push・
  release・schedule・dev での dispatch で全 workflow を展開し、振る job だけが外部のラベルに
  変わること、dev への push では Groundbox の job が GitHub-hosted のままなこと、`ci.yml` の
  `cpp-tests` が変数にかかわらず GitHub-hosted なこと、名前が変わらないこと、reusable workflow の
  input を確かめます。cache は、GetMac の job の key が `MACOS_RUNNER` で分かれること、Groundbox の
  job が `MACOS_RUNNER` を持たず、dev でしか保存しない cache だけを使うことを確かめます。
- `scripts/ci_job_matrix.py` の `EXTERNAL_RUNNER_OS` が外部のラベルを macOS と見なします
  (`.github/actionlint.yaml` の self-hosted の labels と一致することをテストが確かめる)。
  使ってよいラベルは `getmac-sequoia` と `groundbox-macos-6vcpu` だけです。
- actionlint は式の中のラベルを検査しないので、ラベルの綴りは上のテストが見ます。

## 前提 (外部 runner の側で確かめること)

- 使い捨てか、持続か。Swift の job は `sudo xcode-select -s` で Xcode を選びます (日本語 TTS の
  build を戻すなら、Homebrew と `sudo` で `/usr/local` に ONNX Runtime を置く処理もホストを書き換えます)。持続型の runner
  では、前の job の状態が次の job に残ります。
- パスワード無しの `sudo` と Homebrew があること (スモークが確かめる)。
- 同時に動ける job の数。
