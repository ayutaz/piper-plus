---
name: release-prep
description: release-versions.toml の全 manifest と、そこに載っていない manifest の version 一覧表示、CHANGELOG `[Unreleased]` → `[X.Y.Z]` 移行支援、公開 registry の最新公開 version 確認を 1 コマンドで実行する read-mostly skill。`docs/spec/release-versions.toml` を canonical source として参照。
argument-hint: "[runtime] [--target-version X.Y.Z]"
disable-model-invocation: true
allowed-tools: Bash(uv run *) Bash(cat *) Bash(grep *) Bash(jq *) Bash(curl -s *) Bash(npm view *) Bash(git diff *) Bash(git log *) Bash(git status *) Bash(rg *) Read Edit Grep
---

# Release Preparation Helper

リリース作業の **forensic check** と **CHANGELOG 移行支援** を 1 つにまとめた skill。手動でやると忘れがちな以下 4 段階を 1 コマンドで通す:

1. 各 manifest の **現在の version** を一覧化 (`docs/spec/release-versions.toml` に載る全 manifest と、載っていない manifest)
2. `release-versions.toml` の `expected_prefix` との照合
3. CHANGELOG.md `[Unreleased]` の内容と、リリース時に必要な **昇格作業** の提案
4. 公開 registry (PyPI / crates.io / NuGet / npm / Maven Central) の **最新公開 version** 取得

実装は **read-mostly** — 変更提案は markdown diff 形式でユーザに提示し、 ユーザが明示的に承認するまで適用しない (確認なしにファイルを書き換えたりマージしたりしない)。

## 引数

- `$ARGUMENTS` 空: 全 runtime を一覧
- `python` / `rust` / `csharp` / `npm` / `swift` / `kotlin`: 特定 runtime のみ
- `--target-version X.Y.Z`: 次回リリース予定 version (CHANGELOG 移行提案に使う)

## 現在の状態

- ブランチ: !`git rev-parse --abbrev-ref HEAD`
- 引数: $ARGUMENTS
- canonical truth: !`grep -A1 "^\\[meta\\]" docs/spec/release-versions.toml | head -5`

## フェーズ 1: Manifest version 一覧

表は手書きせず、 `docs/spec/release-versions.toml` から機械的に作る。 `scripts/release_versions_table.py` は toml を `.github/workflows/lint-gates.yml` の version-consistency step と同じ規則で読み (`[meta]` 以外の表と、その直下の子の表のうち `manifest` を持つもの / manifest 種別ごとの version の取り方 / `dynamic` / `field`)、 manifest ごとに実際の version・`expected_prefix`・判定を出す。 toml に載った Rust workspace の `version.workspace = true` を使う crate は `(継承)` 行として出る。

!`uv run --no-sync python scripts/release_versions_table.py`

`--format json` で機械可読な形でも取れる。 `$ARGUMENTS` で runtime を指定されたときは、 上の表から該当する行だけを報告する。

## フェーズ 2: Expected prefix との照合

フェーズ 1 の表の「判定」列を読む:

- `OK`: 実際の version が `expected_prefix` で始まる (`dynamic` の行は `dynamic = ["version"]` の宣言がある)
- `MISS`: prefix と合わない。 `mode = "fail"` (現在の設定) なので CI の version-consistency step も落ちる。 report 上で強調表示する
- `ERROR`: manifest が無い / version を取り出せない (CI の version-consistency step も `mode = "fail"` で落ちる)
- `INFO`: toml に `expected_prefix` が無い

「uncovered」の表は、 repo 内の pyproject.toml / package.json / *.csproj (テスト・ベンチ用を除く) / Cargo.toml (`[package]` を持つもの) / go.mod のうち release-versions.toml に載っていないもの。 CI の version-consistency step はこれらを検査しないので、 report に「release-versions.toml へ足す候補」として一覧で書く (公開しないもの、 例えば `publish = false` や version `0.0.0` の環境用 manifest は、 足さない理由を添える)。 toml への追加は提案に留め、 ユーザの承認なしに編集しない。

## フェーズ 3: CHANGELOG.md 状況

PR は `CHANGELOG.md` を直接編集せず `changelog.d/<name>.<category>.md` の断片を足す (`changelog.d/README.md`)。 リリースの `[Unreleased]` は「`CHANGELOG.md` に既にある項目 + 断片」で、 次で見る:

```bash
# 断片の検査と一覧
uv run --no-sync python scripts/check_changelog_fragments.py
ls changelog.d/
# 断片を畳み込んだ後の [Unreleased] を表示 (書き込まない)
uv run --no-sync python scripts/build_changelog.py preview | head -80
```

集計:

- 断片の数 (category 別) と、 畳み込み後の `[Unreleased]` 直下の sub-section 数 (h3 見出しの個数)
- 既存 release tag (`## [X.Y.Z]`) の最新 5 件
- `--target-version` 指定時は、 移行 markdown を提示:

```bash
uv run --no-sync python scripts/build_changelog.py collect          # 断片を [Unreleased] に畳み込み、断片を消す
uv run --no-sync python scripts/promote_changelog.py --version X.Y.Z  # [Unreleased] → [X.Y.Z] - YYYY-MM-DD
```

(`promote_changelog.py` は断片が残っていると止まる。 `--dry-run` で書き換え前に確認できる。)

ユーザに「これを CHANGELOG.md に適用していいか」明示的に確認し、 承認されるまで適用しない。

## フェーズ 4: 公開 registry の最新 version

オプションで以下を取得 (rate limit を考慮し並列実行):

```bash
# PyPI
curl -s https://pypi.org/pypi/piper-plus/json | jq -r '.info.version'
curl -s https://pypi.org/pypi/piper-plus-g2p/json | jq -r '.info.version'

# crates.io
curl -s https://crates.io/api/v1/crates/piper-plus | jq -r '.crate.max_version'
curl -s https://crates.io/api/v1/crates/piper-plus-cli | jq -r '.crate.max_version'
curl -s https://crates.io/api/v1/crates/piper-plus-g2p | jq -r '.crate.max_version'

# NuGet
curl -s "https://api.nuget.org/v3-flatcontainer/piperplus.core/index.json" | jq -r '.versions[-1]'
curl -s "https://api.nuget.org/v3-flatcontainer/piperplus.cli/index.json" | jq -r '.versions[-1]'

# npm
npm view piper-plus version
npm view @piper-plus/g2p version

# Maven Central (search.maven.org)
curl -s "https://search.maven.org/solrsearch/select?q=g:io.github.ayutaz+AND+a:piper-plus-g2p-android&rows=1&wt=json" | \
    jq -r '.response.docs[0].latestVersion'
```

各 registry で取得失敗 (404 / timeout) は `<未公開>` として表示し fail にしない。

## フェーズ 5: ローカル vs 公開 vs canonical の 3-way 差分

```text
## Release Status

| Runtime | Local | Published | Canonical (.toml) | Verdict |
|---------|-------|-----------|-------------------|---------|
| Python  | `<local>` | `<published>` | `<expected_prefix>` | Local ahead → publish required |
| Rust    | `<local>` | `<published>` | `<expected_prefix>` | In sync |
| C# Core | `<local>` | `<published>` | `<expected_prefix>` | 判定 |
| ...     | ...   | ...       | ...               | ...     |
```

Verdict 例:

- `In sync`: local == published == canonical prefix
- `Local ahead → publish required`: local が published より新しい
- `Canonical drift`: local が canonical prefix に該当せず → release-versions.toml 更新が必要
- `Published ahead → local bump needed`: published が新しい (hot fix されたケース等)
- `<未公開>`: registry に存在しない (initial release 直前)

## フェーズ 6: 推奨アクション

verdict に応じて推奨 next action を表示:

| Verdict | 推奨 |
|---------|------|
| `Local ahead → publish required` | `.github/workflows/release-*.yml` の trigger を確認、 dispatch |
| `Canonical drift` | `docs/spec/release-versions.toml` の expected_prefix を更新、 CI gate flip 可否を判断 |
| `Published ahead → local bump needed` | 当該 manifest の version を bump、CHANGELOG に記録 |

## 注意事項

- **本 skill は変更を勝手に適用しない**: フェーズ 3 の CHANGELOG 移行は markdown 出力のみ。ユーザ承認後に Edit で適用
- **rate limit**: 5 registry で計 ~10 req、 GitHub API は無関係なので 5000/h 制限内
- **オフラインモード**: registry 取得失敗時はフェーズ 4 をスキップして report 生成
- **release-versions.toml は canonical truth**: 実 version との不一致は drift として明示
- **マイルストーンは付けない**: report や推奨アクションにマイルストーンの付与・作成の提案を含めない

## 使用例

```text
# 全 runtime の current / published / canonical を一覧
/release-prep

# Python だけに絞って詳細表示
/release-prep python

# 次回リリース予定での CHANGELOG 移行案を生成
/release-prep --target-version <target-version>

# Rust だけ + target version
/release-prep rust --target-version <target-version>
```

## 期待効果

- リリース時の **manifest 一括確認** を 1 コマンドに集約 (表は toml から生成するので、 manifest の追加で古くならない)
- 「local では bump 済みだが publish されてない」のような状態を即発見
- CHANGELOG `[Unreleased]` の昇格作業: `build_changelog.py collect` → `promote_changelog.py` で規定化済み
- `release-versions.toml` は `mode = "fail"` のため、 manifest の bump と `expected_prefix` の更新を同じ変更に入れる判断材料と、 toml に足すべき manifest (uncovered) を提供

`/sync-docs` Agent 7 (version drift 監査) と相補的: `/sync-docs` は drift 検出、`/release-prep` は drift 解消支援。
