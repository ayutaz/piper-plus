---
name: implement-cross-runtime
description: 新機能・振る舞いの変更・バグ修正で、 変える規則 (G2P / 文分割 / SSML / CLI フラグ / 公開 API / 出力形式 / データ形式) が 2 つ以上のランタイムにあるときに、 コードを書く前に呼ぶ実装手順。 全ランタイムと入口・変えた出力の読み手・同じ種類の処理を grep で列挙し、 機能×ランタイムの台帳と契約・共通 fixture を先に用意し、 ランタイムごとの担当を並列に起動して本番の入口を通るテストで RED → GREEN を取り、 結果を PR 本文のランタイム別の表に残す。 後回しの follow-up issue は作らない。
allowed-tools: Agent Read Grep Glob Edit Write Bash(git *) Bash(grep *) Bash(ls *) Bash(uv run *) Bash(python3 scripts/dev_change_scope.py *) Bash(gh workflow run *) Bash(gh run *)
---

<!-- editorconfig-checker-disable-file -->

# 複数ランタイムにまたがる変更の実装手順

piper-plus は同じ規則を最大 10 のランタイム (Python G2P / Python runtime / Rust G2P /
Rust core / Go / C# / C++ と C API / WASM-npm / Kotlin / Swift) が別々に実装している。
1 ランタイムだけ直して終えると、残りのランタイムに同じバグが残り、あとから Issue になる。
この skill は「どこを直すか」を先に全部決め、全ランタイムを同じ PR で直すための手順。

## いつ使うか

- 新機能・振る舞いの変更・バグ修正のうち、手順 ① の grep で **2 つ以上のランタイム** に
  同じ規則が見つかったもの。迷ったら使う (grep だけなら数分で済む)。
- 使わなくてよいもの: 1 ランタイムに閉じた変更 (例: Gradle の設定、C# の csproj)、docs だけ、
  CI の workflow だけ、テストの追加だけ。

## 原則

1. **全ランタイムを同じ PR で直す。** 直せないランタイムは、`docs/spec/feature-matrix.toml` の
   その機能の行で `gap` にし、理由を書く。「残りは follow-up issue」で後回しにしない。
2. **契約と共通 fixture を先に作る。** 期待値は正本 (学習側 Python:
   `src/python/g2p/piper_plus_g2p/`、`src/python/piper_train/`) を動かして作る。
   どれかのランタイムの実装の出力を写さない (写すと、そのランタイムのバグが正解になる)。
3. **RED は全ランタイムで、本番の入口を通るテストで取る。** 部品 (クラス・関数・定数) を
   直接呼ぶテストだけでは、入口が新しい部品を呼んでいないことに気づけない。
4. **変えた出力の読み手と、同じ種類の処理を全部列挙する。** 直した場所の下流と、
   同じことを別の場所でしているコード (ライブラリの暗黙の処理を含む) が漏れやすい。
5. **未確認のまま merge しない。** ローカルで回せないものは、どの CI job で確かめるかを書き、
   緑を見てから merge する。

## 過去の漏れ

| 事例 | 漏れたもの | この skill の手順 |
|---|---|---|
| #1352 → #1363 | 文分割を変えたら、文末を見る疑問マーカーの判定が壊れた | ① 変えた出力の読み手 |
| C# SSML のロケール | SSML の数値はカルチャ非依存にしたが、CLI の数値の解析が残った | ① 同じ種類の処理 |
| pt-PT #1399 | 部品のテストは通ったが、言語コード → 処理の分岐が `pt-PT` を通していなかった | ① 入口 / ③ 入口を通るテスト |
| WASM warmup | 部品は実装済みだが、公開 API の経路で呼ばれていなかった | ③ 入口を通るテスト |
| #391 → #443 | Python だけ `speaker_embedding` を直し、5 ランタイム + docker 2 つが古いまま | 原則 1 |

## 手順

### ① 範囲を確定する

コードを書く前に、次の 4 つを表にする。

**a. 同じ規則を持つランタイム。** 規則の関数名・定数・設定キー・言語コード・エラーメッセージで
全ランタイムを grep する (テストを除く)。`scripts/cross_runtime_check.py` の `FEATURES` にある
機能なら、実装ファイルの表も出せる。

```bash
PATTERN='<関数名|定数|キー|言語コード>'   # 例: 'split_sentences|SplitSentences|sentence_split'
for root in src/python/g2p/piper_plus_g2p src/python/piper_train src/python_run/piper_plus \
  src/rust/piper-plus-g2p src/rust/piper-core src/rust/piper-cli src/rust/piper-wasm \
  src/go src/csharp src/cpp src/wasm/g2p/src src/wasm/openjtalk-web/src \
  android/piper-plus-g2p Sources docker/python-inference docker/webui; do
  hits=$(grep -rlE "$PATTERN" "$root" 2>/dev/null | grep -vE '(/tests?/|_test\.go$|Tests/|\.test\.|/test_)' | head -5)
  if [ -n "$hits" ]; then echo "== $root"; printf '%s\n' "$hits"; else echo "-- $root (なし)"; fi
done
# 既知の機能 (ssml / text_splitter / streaming / phoneme_timing / cli_language 等) なら
uv run --no-sync python scripts/cross_runtime_check.py features
```

「なし」のランタイムも、名前が違うだけで同じことをしていないかを確かめる
(例: Python / Rust の `split_sentences` は Go / C# では `SplitSentences`、C++ では
`src/cpp/sentence_split.hpp`)。Kotlin (`android/piper-plus-g2p/`) は C API (`src/cpp/piper_plus_c_api.cpp`)
を JNI で、Swift G2P (`Sources/PiperPlusG2P/`) は Rust の `src/rust/piper-plus-g2p/src/ffi.rs` を
呼ぶラッパーなので、言語コードや引数が下の層まで通っているかを見る。

**b. 入口。** 利用者のデータがその規則に届くまでの経路を、ランタイムごとに全部書く。

- CLI: `src/python_run/piper_plus/__main__.py` / `src/rust/piper-cli/src/` / `src/go/cmd/piper-plus/main.go` /
  `src/csharp/PiperPlus.Cli/Program.cs` / `src/cpp/main.cpp`
- 公開 API: Python `PiperVoice` / `PiperPlus`、Rust `PiperVoice`、Go `Voice`、C# `PiperSession`、
  WASM の export、C API `src/cpp/piper_plus.h`、HTTP (`src/python_run/piper_plus/http_server.py`、Go `serve.go`)
- 言語コード → 処理の分岐: 各ランタイムの言語の登録表・`switch` / `match` (別名 `pt-PT` / `pt-BR` のように
  コードが複数あるものは全部)

**c. 変えた出力の読み手 (下流)。** 変える関数・出力・データ形式の呼び出し元を grep し、
その出力の形 (文の区切り、末尾の記号、空白、順序、型) に頼っている処理を挙げる。

```bash
SYMBOL='<変える関数名>'
grep -rnE "$SYMBOL" src android Sources docker --include='*.py' --include='*.rs' --include='*.go' \
  --include='*.cs' --include='*.cpp' --include='*.hpp' --include='*.js' --include='*.ts' \
  --include='*.kt' --include='*.swift' | grep -vE '(/tests?/|_test\.go:|Tests/)' | head -50
```

**d. 同じ種類の処理。** 直す処理と同じことを、別の場所・別の入口でしているコードを探す。
ライブラリの暗黙の処理も含める:

- 数値・日付の書式と解析 (C# `double.Parse` / `ToString()` の `CultureInfo`、C++ `std::stod` / `printf` の
  locale、Python `locale`、JS `toLocaleString`)
- 文字列の大文字小文字・正規化 (`str.lower` / `ToLower()` / `toLowerCase()` の Turkish-I、NFC / NFKC)
- 文字の数え方 (UTF-16 の code unit と code point、Rust の `len()` はバイト数)
- 既定値・引数の省略時の値 (CLI と API で違う既定値になっていないか)

**e. 台帳の行を足す。** `docs/spec/feature-matrix.toml` (機能 × ランタイムの台帳) にこの機能の
行を足すか更新し、全ランタイムのセルに `implemented` / `n/a` / `gap` を書く (`gap` と `n/a` には理由)。
台帳の検査は `scripts/` の `check_feature_matrix.py` (lint-gates で回る) が行う。台帳か検査が
まだ dev に無いときは、同じ内容を PR 本文の `## Runtime Coverage` に書き、台帳が入った後で行を足す。

① の結果は、次の表にして親 (自分) の作業メモと PR 本文に残す:

| ランタイム | 実装ファイル | 入口 | 読み手 (下流) | 同じ種類の処理 | 台帳 |
|---|---|---|---|---|---|

### ② 契約と共通 fixture を先に作る

1. 既存の契約 (`docs/spec/*-contract.toml`) があれば更新する。無ければ
   `docs/spec/_template-contract.toml` (雛形。`[[consumers]]` に `runtime` / `test` / `entry_points` /
   `status` / `reason`) をコピーして作る。`entry_points` には ① b の入口を書く。
2. 共通 fixture (`tests/fixtures/...`) の期待値は、正本の学習側 Python を実行して作る。
   作り方 (コマンドか生成スクリプト) を fixture の横か契約に書き、再生成できるようにする。
3. fixture を読む workflow の `paths:` に fixture を足す
   (`uv run --no-sync python scripts/check_helper_fixture_triggers.py` で確かめる)。
4. 新しいデータファイル (JSON / TOML / TSV) を足すときは `/check-new-runtime-asset` の手順で
   各ランタイムの配布物に入れる。

共有ファイル (契約・fixture・台帳・`changelog.d/` の断片) は親が書き、③ の担当には触らせない
(同じファイルを 2 人で書き換えると衝突する)。

### ③ ランタイムごとの担当を並列に起動する

① の表で「直す」ランタイムごとに担当 (subagent) を 1 つ、**1 つのメッセージでまとめて** 起動する。

- 分け方: 1 担当 = 1 ランタイム。ラッパーは依存先と同じ担当にする (Kotlin は C++ / C API と、
  Swift G2P は Rust G2P と)。同じファイルを 2 人に渡さない。
- 担当は自分のランタイムのディレクトリだけを編集し、commit しない (同じ worktree で並列に
  commit すると index が衝突する)。親が全員の結果を確かめてから、ファイルを指定して commit する。
- 担当には次の型で指示を渡す。`<...>` を埋める。

<!-- runtime-agent-template:begin -->
```text
あなたは piper-plus の <ランタイム名> の担当です。worktree: <パス>。編集してよいのは <ディレクトリ> だけです。
commit・push・Issue の起票はしません。報告は日本語。

## 変える規則
<規則の説明。正本の Python の関数と、契約 docs/spec/<name>-contract.toml、共通 fixture tests/fixtures/<...> のパス>

## あなたのランタイムの範囲 (親が ① で調べたもの)
- 実装: <ファイル>
- 入口: <CLI / 公開 API / 言語コードの分岐>
- 読み手 (下流): <呼び出し元>
- 同じ種類の処理: <ファイル:行>

## 手順
1. 本番の入口 (<CLI / 公開 API>) を通るテストを書き、共通 fixture の期待値と比べる。
   部品を直接呼ぶテストを足してもよいが、入口を通るテストを最低 1 つ含める。
   期待値は fixture から読む。自分の実装の出力を写さない。
2. 今のコードでそのテストが落ちること (RED) を確かめ、実行コマンドと失敗の出力を控える。
   落ちないなら、テストが規則を捉えていないか、すでに直っている。どちらかを調べて報告する。
3. 直して GREEN にする。テストの削除・skip・期待値の緩めはしない。
4. 自分のランタイムで「同じ種類の処理」を grep し直し、上の一覧に無い箇所があれば同じ規則で直す
   (ライブラリの暗黙の処理 — カルチャ・ロケール・大文字小文字・UTF-16 — を含む)。
5. 変えた出力の読み手のテストも回す。

## 範囲の外
範囲の外で見つけた不具合は Issue にせず、直しもせず、報告に書く。
自分のランタイムで直せないもの (依存先の未対応、ローカルで動かせない等) は、理由と
どの CI job で確かめられるかを報告に書く。

## 報告
- 変えたファイル
- RED: コマンドと失敗の出力 (要点)
- GREEN: コマンドと結果
- 追加で見つけた同じ種類の箇所と、その扱い
- 直せなかったもの・ローカルで回せなかったものと理由
```
<!-- runtime-agent-template:end -->

担当を待つあいだに、親は ④ の表の枠と PR 本文の下書きを作る。

### ④ 全ランタイムの結果を PR 本文に記録する

PR 本文の `## Runtime Coverage` (`.github/pull_request_template.md` の表。9 ランタイムの行) を、
全ランタイムについて埋める。行を省かない。Status は次の 4 つ:

| Runtime | Status | Test / Reason |
|---------|--------|---------------|
| Python G2P (`src/python/g2p`) | changed | `src/python/tests/test_x.py` (RED: `AssertionError ...` → GREEN) |
| Go (`src/go`) | unaffected | 同じ規則を持つが、入口の `SplitSentences` はこの経路を通らない (① c で確認) |
| Kotlin (`android`) | gap | C API に `pt-PT` が未登録。台帳の `gap` に理由を記載 |
| Swift (`Sources`) | n/a | この規則を持たない (① a の grep で 0 件) |

- `changed`: この PR で変えた。テストファイルと、RED / GREEN の記録 (RED の失敗の要点) を書く。
- `unaffected`: 規則はあるが、この変更の影響を受けないと確かめた。確かめた方法を書く。
- `gap`: 規則はあるが、この PR で直さない差。理由を書き、台帳でも `gap` にする。
- `n/a`: そのランタイムに規則が無い。① の grep で確かめたことを書く。
- ランタイムの振る舞いを変えない PR (CI・docs・学習・テストだけ) は、表の代わりに
  `- [x] No runtime behavior change` にする。PR の `pr-body-validate` は、差分がランタイムの製品コードを
  変えているのにこの印があるとき、`n/a` / `unaffected` の行のランタイムを差分が触っているときに落ちる。

### ⑤ dev だけで回る CI の組み合わせを PR ブランチで確かめる

PR の CI は matrix の代表の構成だけを回す。全部の組み合わせ (Android の最低 API 24、
Node 26 のような新しい版、Go の `stable` など) は dev への push で回る
(一覧は `docs/ci/pr-vs-dev-matrix.md`)。変更がその組み合わせに影響するなら、merge の前に確かめる。

- `workflow_dispatch` を持つ workflow は、PR ブランチで全部の組み合わせを回せる:

  ```bash
  WF=kotlin-g2p-ci.yml          # 影響する workflow
  BRANCH=$(git rev-parse --abbrev-ref HEAD)
  grep -q 'workflow_dispatch' ".github/workflows/$WF" && gh workflow run "$WF" --ref "$BRANCH"
  gh run list --workflow "$WF" --branch "$BRANCH" --limit 1
  ```

  run が緑になってから merge する。run の URL を PR 本文の Test Plan に書く。
- `workflow_dispatch` を持たない workflow (例: `go-ci.yml`、`csharp-ci.yml`) の dev だけの組み合わせは、
  同じ条件 (版) をローカルで再現して確かめ、Test Plan に「ローカルで確認」と書く。再現できなければ
  その旨を PR 本文に書き、利用者に判断を仰ぐ。
- ロケール・カルチャに依存する処理を変えたなら、`LANG` / `LC_ALL` や C# の `CultureInfo` を
  変えたテストをローカルで回す (固定のロケールで回る CI job は無い)。

### ⑥ 最後に `/check-cross-runtime` を回す

`/check-cross-runtime` で、触ったランタイム (`touched`)、機能の表 (`features`)、
契約テスト (`contract-tests --run`)、この変更で動く gate (`gates --run`) を確かめる。
ONNX の入出力を変えたなら `/check-runtime-parity` も回す。

## 完了の条件

- [ ] ① の表 (ランタイム / 入口 / 読み手 / 同じ種類の処理) がある
- [ ] `docs/spec/feature-matrix.toml` の行が全ランタイムのセルを持つ (`gap` / `n/a` は理由つき)
- [ ] 契約と共通 fixture があり、期待値は正本の Python から作った
- [ ] 直す全ランタイムで、入口を通るテストの RED と GREEN を記録した
- [ ] `## Runtime Coverage` に全ランタイムの行がある
- [ ] dev だけで回る組み合わせに影響するなら、PR ブランチの dispatch かローカルで緑を確かめた
- [ ] `/check-cross-runtime` の gate と契約テストが通った
- [ ] follow-up issue に回したランタイムが無い (直せないものは台帳の `gap`)

## 関連

- `/check-cross-runtime` — 触ったランタイム・機能の表・契約テスト・gate
- `/check-runtime-parity` — ONNX グラフの入出力
- `/check-new-runtime-asset` — 新しいデータファイルの配布
- `/add-language` — 新しい言語の追加 (この skill の手順を言語向けに詳しくしたもの)
