# PR と dev で回す matrix

GitHub Actions の無料プランで同時に動く job は、全体で約 20、うち macOS は 5 までです。
2026-12-17 05:00Z には、open PR 10 件で未完了の job が 578 個あり (Linux 417、macOS 92、
Windows 52)、動いていたのは 17 個でした。待ちが長いと、macOS の job が runner の割り当て前に
cancel され、PR の CI が赤くなっていました。

そのため、PR (pull_request event) では macOS と Windows を代表の 1 構成だけにし、全部の
組み合わせは dev への push で回します。dev の push で回る組み合わせが失敗すると、
[dev-failure-notifier](dev-failure-notifier.md) が `[ci-failure] <workflow 名> failed on dev`
の Issue にまとめます。PR で見えなかった組み合わせの失敗は、マージ後にこの Issue で気づく、
という前提です。

## 決まり

- PR では、matrix の macOS / Windows を代表の 1 構成だけにする。代表は、プロジェクトの
  基準版 (Python は 3.13、Rust は stable) か、リリースが使う runner (C# は `macos-15`) にする。
- Linux は、版の違いを見るための組み合わせ (Python 3.11〜3.15、Rust MSRV など) を PR でも
  全部残す。Linux で減らすのは、cross compile のように OS をまたいで同じものを作る構成だけ。
- OS に依存するコード (ネイティブ build、macOS の依存解決など) を持つランタイムは、PR でも
  各 OS の代表を最低 1 つ残す。例: #1263 の「macOS で韓国語 G2P が動かない」は、macOS の
  Python テストでしか見つからない。
- リポジトリのファイルを読んで比べるだけの gate は、PR では Ubuntu と Windows で回す。Windows は
  CRLF の checkout、既定の文字コード (cp1252)、パス区切りが違う。macOS は Ubuntu と同じ POSIX / LF
  なので、dev の push だけにする。
- PR で減らした組み合わせは、dev の push (同じ paths) で必ず回す。PR でしか動かない workflow の
  matrix を減らすときは、同じ paths の `push: branches: [dev]` を足す。足したら
  `dev-failure-notifier.yml` の一覧にも workflow 名を足す (`tests/scripts/test_dev_failure_notification_policy.py`
  が導出した一覧との一致を検査する)。
- リリース用のビルド (Release Shared Library) は、PR ではリリースが持つファイル (C API、
  shared / iOS 用の CMake、G2P の FFI、パッケージ用の script) が変わったときだけ回す。
  ほかの C++ / CMake / G2P の変更は、dev の push で回す。

## workflow ごとの対応

「PR」は 1 件の PR が全部のランタイムに触ったときに回る macOS / Windows の job です。

| workflow | job | PR | dev の push |
|---|---|---|---|
| `python-tests.yml` | `test` | Ubuntu 3.11〜3.14、macOS / Windows 3.13 | 3 OS × 3.11〜3.14 (以前は Ubuntu 3.13 だけだった) |
| `g2p-python-ci.yml` | `test` | Ubuntu 3.11〜3.15、macOS / Windows 3.13 | 3 OS × 3.11〜3.15 |
| `rust-tests.yml` | `python-bindings` | Ubuntu 3.11〜3.15、macOS / Windows 3.13 | 3 OS × 3.11〜3.15 |
| `rust-tests.yml` | `build` (CLI) | Linux だけ (`test` が macOS / Windows を回す) | 3 target |
| `g2p-rust-ci.yml` | `test` | Ubuntu stable / 1.88、macOS / Windows stable | 3 OS × 2 toolchain |
| `python-license.yml` | `wheel-consumer` | Ubuntu 3.11 / 3.13、macOS / Windows 3.13 | 3 OS × 2 版 (release の workflow_call も全部) |
| `csharp-ci.yml` | `build-and-test` | Ubuntu、Windows、`macos-15` | `macos-latest` も足す |
| `ci.yml` | `cpp-tests` | Ubuntu Release / Debug、macOS Release、Windows Debug | 3 OS × 2 build type |
| `ci.yml` | `csharp-build` | native RID 3 つ (`linux-x64` / `osx-arm64` / `win-x64`) | cross RID 3 つも足す |
| `go-ci.yml` | `build` | Linux だけ (`unit-test` が macOS / Windows を回す) | 3 OS |
| `build-all-platforms.yml` | `build-matrix` | Linux だけ (下記) | 3 OS (push を新設) |
| `test-multilingual-tts.yml` | 全 job | Ubuntu だけ (下記) | 全 OS (push を新設) |
| `release-shared-lib.yml` | `build-shared` ほか | Linux + macOS、リリースのファイルが変わったときだけ | Windows も足す (push を新設、paths は以前の PR と同じ) |
| `contract-gates-extended.yml` ほか 4 つ (`dictionary-consistency` / `pua-consistency` / `swedish-lid-sync` / `zh-en-loanword-sync`) | 比較 job | Ubuntu、Windows | macOS も足す |

変えていないもの:

- `test-japanese-tts.yml` (PR だけ): `build-piper.yml` の build と合成の E2E を macOS / Windows で
  回す代表として残す。`build-all-platforms.yml` と `test-multilingual-tts.yml` の macOS /
  Windows を PR から外せるのは、この workflow と `ci.yml` の `cpp-tests` が残るため。
- `cpp-tests.yml` の iOS toolchain smoke、`swift-g2p-ci.yml` (macOS の 2 job)、
  `scripts-tests.yml` (macOS の bash 3.2 で hook を検査する)、`g2p-wasm-ci.yml`:
  もともと OS ごとに 1 job。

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

`tests/scripts/test_pr_os_job_allowlist.py` が、`scripts/ci_job_matrix.py` で全 workflow を
静的に展開し (paths は無視)、次を検査します。

- PR で回る macOS / Windows の job が、許可リスト `PR_JOBS` と一致する。新しい workflow や
  matrix の要素が PR に macOS / Windows の job を足すと落ちる。PR では外して dev の push に
  回すか、理由を書いて `PR_JOBS` に足す。
- PR から外した job (`DEV_PUSH_ONLY`) が、dev の push で回る。
- PR で回る macOS / Windows の job が、dev の push でも回る (PR だけの workflow で、減らして
  いないものを除く)。

job 数は次で数えられます。

```bash
python scripts/ci_job_matrix.py --event pull_request --summary
python scripts/ci_job_matrix.py --event push --os macos
```

全部のランタイムに触る PR 1 件あたりの job 数 (paths を無視した静的展開):

| | 合計 | Linux | macOS | Windows |
|---|---|---|---|---|
| PR (変更前) | 339 | 249 | 50 | 40 |
| PR (変更後) | 289 | 248 | 22 | 19 |
| dev の push (変更前) | 246 | 182 | 34 | 30 |
| dev の push (変更後) | 278 | 192 | 48 | 38 |

PR の macOS 22 のうち 5 は Release Shared Library で、リリースのファイルが変わった PR だけで
回ります。それ以外の PR の macOS は 17 です。

required check への影響はありません。`ci-required` は job 単位の結果 (`needs`) を見るので、
matrix の要素が減っても判定は変わりません。`required-gate/all-workflows` は workflow 単位で、
workflow 名を変えていません。
