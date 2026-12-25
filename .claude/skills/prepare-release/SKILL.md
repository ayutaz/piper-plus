---
name: prepare-release
description: 9 パッケージ × 5 レジストリの version bump と関連ファイル更新 (Cargo.lock / package-lock.json / Swift checksum / CHANGELOG 昇格) を 1 コマンドで適用案にする read-mostly skill。`release-prep` (確認用) の続きに呼び、 実 bump 差分の markdown 提案 + 順序付き publish ガイドを生成する。
argument-hint: "<runtime|all> --target-version X.Y.Z [--dry-run]"
disable-model-invocation: true
allowed-tools: Bash(cat *) Bash(grep *) Bash(jq *) Bash(rg *) Bash(awk *) Bash(curl -s *) Bash(npm view *) Bash(git diff *) Bash(git log *) Bash(git status *) Bash(swift package compute-checksum *) Read Edit Grep
---

# Release Preparation Skill (Bump 適用版)

`release-prep` (read-mostly な確認) の続きとして、 **実際の version bump 差分** を全 manifest にわたり生成する skill。

適用は利用者の明示の確認を取ってから行う。 デフォルトは dry-run で、 markdown diff を示すだけにする。

## カバー範囲

| 段階 | 対応 |
|------|------|
| Version 散在検出 | 9 manifest を一括 bump 案として markdown 出力 |
| Lockfile 再生成 | uv.lock / Cargo.lock / package-lock.json の更新コマンド提示 |
| Swift checksum | xcframework artifact 取得後の `swift package compute-checksum` 手順 |
| CHANGELOG 昇格 | `changelog.d/` の断片を畳み込み (`build_changelog.py collect`)、 `[Unreleased]` → `[X.Y.Z] - YYYY-MM-DD` (`promote_changelog.py`) |
| Tag 順序ガイド | 独立パッケージ tag (npm は g2p 先行) → `docker-v` → `v` tag → Manual Release dispatch の順序 |
| 公開後検証 | 各 registry で publish 完了確認の手順 |

## 引数

- `$ARGUMENTS` 1 つ目: `all` / `python` / `rust` / `csharp` / `npm` / `swift` / `kotlin`
- `--target-version X.Y.Z`: 次回リリース version (必須)
- `--dry-run` (default): markdown 出力のみ、 ファイル変更しない
- `--apply`: dry-run の確認後にユーザが追加で渡す flag。 これがある時のみ Edit を実行

## 現在の状態

- ブランチ: !`git rev-parse --abbrev-ref HEAD`
- 引数: $ARGUMENTS
- 直近 tag: !`git tag --sort=-v:refname | head -3`

## フェーズ 1: 現 manifest version 読み出し (9 ファイル)

並列で Read し、 各 manifest の現 version を抽出:

| Runtime | Manifest | 抽出キー |
|---------|----------|---------|
| Python | `VERSION` | ファイル全体 |
| Python (g2p) | `src/python/g2p/pyproject.toml` | `[project].version` |
| Rust | `src/rust/Cargo.toml` | `[workspace.package].version` |
| C# Core | `src/csharp/PiperPlus.Core/PiperPlus.Core.csproj` | `<Version>` |
| C# Cli | `src/csharp/PiperPlus.Cli/PiperPlus.Cli.csproj` | `<Version>` |
| npm synth | `src/wasm/openjtalk-web/package.json` | `.version` |
| npm g2p | `src/wasm/g2p/package.json` | `.version` |
| Swift | `Package.swift` | `let version =` 行 + `let g2pVersion =` 行 |
| Kotlin | `android/gradle.properties` | `VERSION_NAME=` |

## フェーズ 2: 既存 sync gate との交差確認

```bash
uv run python scripts/check_voice_catalog_parity.py 2>&1 | tail -3
uv run python scripts/check_ort_versions.py 2>&1 | tail -3
uv run python scripts/check_openjtalk_version_sync.py 2>&1 | tail -3
uv run python scripts/check_ruff_version_sync.py 2>&1 | tail -3
uv run python scripts/check_migration_changelog_parity.py 2>&1 | tail -3
```

drift があれば bump 前に修復するよう警告。

## フェーズ 3: Bump diff の markdown 提示

`--target-version` を基準に、 該当 runtime の manifest 全てに対する diff を markdown 出力:

出力例 (markdown):

- Python (`VERSION`): `<current>` → `<target-version>`
- Rust (`src/rust/Cargo.toml` `[workspace.package].version`): `<current>` → `<target-version>`
- npm synth (`src/wasm/openjtalk-web/package.json`): `<current>` → `<target-version>`

`all` の場合は 9 manifest 全てを順次出力する。

## フェーズ 4: Lockfile 再生成手順

```bash
# Python
uv lock --upgrade-package piper-plus
# Rust
(cd src/rust && cargo update -p piper-plus)
# npm synth
(cd src/wasm/openjtalk-web && npm install --package-lock-only)
# npm g2p
(cd src/wasm/g2p && npm install --package-lock-only)
```

`--apply` 時は順次実行、 そうでなければコマンドのみ表示。

## フェーズ 5: Swift checksum 計算ガイド

Package.swift の `checksum` / `g2pChecksum` は **tag commit に存在していなければならない** (SwiftPM は tag の git ref の manifest を解決し、checksum 不一致なら `artifact has changed checksum` で fail。release-shared-lib.yml の release job も tag push 時に placeholder / 不一致を hard-fail させる)。よって **tag push 前** に実施する (`gh release download` は release がまだ無いので使えない):

```bash
# 1. release-shared-lib.yml を tag 無しで workflow_dispatch 実行し artifact を生成
gh workflow run release-shared-lib.yml --ref dev
# 完了後、run の workflow artifact を取得 (release ではない)
gh run download <run-id> --name libpiper_plus-ios-xcframework
# g2pChecksum は g2pVersion が今回 tag と一致する時のみ取得・更新
gh run download <run-id> --name libpiper_plus_g2p-apple-xcframework

# 2. swift package compute-checksum (workflow artifact のファイル名は version 無し)
swift package compute-checksum libpiper_plus-ios.xcframework.zip
swift package compute-checksum libpiper_plus_g2p-apple.xcframework.zip   # g2pVersion == TARGET のみ

# 3. Package.swift の `let checksum` (synthesis) を更新。
#    `let g2pChecksum` は g2pVersion が今回 tag と一致する時のみ更新
#    (異なる場合 release-shared-lib.yml が g2p checksum 検証を自動 skip する)。

# 4. PR で dev に入れ、その commit に v<TARGET_VERSION> tag を push (フェーズ 7 の順序)
```

workflow_dispatch build と tag build は deterministic なので checksum は一致する。**この手順は tag push の直前** (フェーズ 7)。 dry-run でも手順を出力する。

## フェーズ 6: CHANGELOG 昇格 markdown diff

PR は `changelog.d/<name>.<category>.md` の断片で CHANGELOG を書く (`changelog.d/README.md`)。 昇格は 2 段:

```bash
uv run --no-sync python scripts/check_changelog_fragments.py                     # 断片の形を検査
uv run --no-sync python scripts/build_changelog.py preview                       # 畳み込み後の [Unreleased] を表示
uv run --no-sync python scripts/build_changelog.py collect                       # 断片を [Unreleased] へ、断片を削除
uv run --no-sync python scripts/promote_changelog.py --version <TARGET_VERSION>  # [Unreleased] → [<TARGET_VERSION>] - <YYYY-MM-DD>
```

`promote_changelog.py` は断片が残っていると止まる。 `--apply` で上を実行、 そうでなければ `preview` と `promote_changelog.py --dry-run` の出力だけを示す。 `collect` と `promote` は同じ release PR に入れる (`collect` だけを入れると `[Unreleased]` の項目が増え、 `check_changelog_fragments.py --base` が落とす)。

## フェーズ 7: Publish 順序ガイド

`CONTRIBUTING.md` の「Release order」「`v<X.Y.Z>` tag push の注意点」と各 release workflow の `on:` トリガーを正とする。 推奨順序:

1. **タグなしで native / Apple 成果物を生成・検証**: `release-shared-lib.yml` を workflow_dispatch (フェーズ 5)
2. **Package.swift の版番号・URL・checksum を PR で更新** → merge と CI 確認 (この commit が以降すべてのタグの対象)
3. **必要な独立パッケージを公開** (既公開なら skip、 再 tag 不要):
   - npm: `wasm-g2p-v<X.Y.Z>` (`g2p-wasm-ci.yml`、 `@piper-plus/g2p`) の公開完了を待ってから `npm-v<X.Y.Z>` (`npm-publish.yml`、 `piper-plus`)。 逆順だと `piper-plus` の fresh install が `notarget` で失敗する
   - crates.io: `rust-v<X.Y.Z>` tag を push し、 その tag を選んで `release-rust.yml` を **workflow_dispatch** (`piper-plus-g2p` → `piper-plus` → `piper-plus-cli` の順に publish)
   - NuGet: `csharp-v<X.Y.Z>` tag を push し、 その tag を選んで `release-csharp.yml` を **workflow_dispatch**。 公開は nuget.org の Trusted Publishing (`NuGet/login`) で、 API キーは使わない。 workflow はタグの時点のものが動き、 公開後の証明書検査もタグと workflow のコミットの一致を求めるので、 workflow を直したらタグを付け直す (dev から別のタグを公開する入口は作らない)
   - PyPI (G2P): `python-g2p-v<X.Y.Z>` (`g2p-python-ci.yml`)
   - Maven Central: `kotlin-g2p-v<X.Y.Z>` (`release-kotlin-g2p.yml`)
4. **Docker**: 同じ検証済み commit に `docker-v<X.Y.Z>` を push → `docker-build.yml` が build・署名・公開 (`<X.Y.Z>` / `latest`)。 consumer 検証まで行う。 `v<X.Y.Z>` だけでは Docker は公開されない
5. **`v<X.Y.Z>`**: 同じ commit に push → `release-shared-lib.yml` (libpiper_plus + iOS/Android xcframework、 Package.swift checksum 検証) と `sbom.yml` が発火
6. **PyPI (Python runtime)**: 同じ `v<X.Y.Z>` tag を選んで `dev-create-release.yml` (Manual Release) を **workflow_dispatch** (version 入力)。 PyPI へ公開し、 NuGet / crates.io は**既存パッケージの検証のみ** (ここでは publish しないので手順 3 を先に済ませる)

> **重要 (フェーズ 5 参照):** Swift checksum 更新は `v<X.Y.Z>` tag の **前** (手順 2)。 placeholder のまま tag を push すると release-shared-lib.yml の release job が hard-fail し、 post-tag の後追い PR では SwiftPM 解決を救済できない (tag の git ref が解決対象のため)。
>
> GitHub Release は `dev-create-release.yml` (draft + 自動 note) と `release-shared-lib.yml` (asset 添付) の 2 workflow から作られ、 どちらも CHANGELOG `[X.Y.Z]` 本文を使わない。 draft の本文を CHANGELOG `[X.Y.Z]` で手動置換してから publish する。

## フェーズ 8: 公開後検証コマンド

```bash
# 各 registry で publish 完了を確認
curl -s https://pypi.org/pypi/piper-plus/json | jq -r '.info.version'
curl -s https://crates.io/api/v1/crates/piper-plus | jq -r '.crate.max_version'
npm view piper-plus version
npm view @piper-plus/g2p version
curl -s "https://api.nuget.org/v3-flatcontainer/piperplus.core/index.json" | jq -r '.versions[-1]'
curl -s "https://search.maven.org/solrsearch/select?q=g:io.github.ayutaz+AND+a:piper-plus-g2p-android&rows=1&wt=json" | jq -r '.response.docs[0].latestVersion'
```

target version と一致するまで sleep 30 で polling、 30 分以内に揃わなければエラー報告。

## 注意

- **既存 release-prep skill との関係**: `release-prep` は「現状の version 散在確認」、 本 skill は「次回 version へ bump する適用案生成」。 先に `release-prep` で drift を解消してから本 skill を使う流れが推奨。
- **tag push / publish はしない**: tag push / publish に類する操作は本 skill では実行しない。 手順表示のみ。
- **マイルストーンを付けない**: PR・Issue・コミットにマイルストーン番号を付与しない。
- **data asset の配布先**: data asset を追加したときに更新が要る配布先 (正本は `/check-new-runtime-asset` のチェックリスト) も、 本 skill では確認のみ。
- **`--dry-run` がデフォルト** で、 `--apply` は明示指定が必要。

## 使用例

```text
# 全 runtime の次回リリース bump 案を生成 (dry-run)
/prepare-release all --target-version <target-version>

# Python だけ確定、 適用
/prepare-release python --target-version <target-version> --apply

# Rust の次回リリース、 lockfile 再生成手順のみ表示
/prepare-release rust --target-version <target-version>
```

## 期待効果

- リリース時の **9 manifest 同時 bump** を 1 skill に集約 (現状: 手動 Read + Edit + Lock 再生成 + tag 順序記憶)
- **npm tag 順序違反** (g2p 先行必須) を強制チェック
- **Swift checksum 漏れ** の防止 (release-shared-lib.yml で fail する前にガイド)
- **CHANGELOG `[Unreleased]` 昇格**: `build_changelog.py collect` → `promote_changelog.py` で規定化済み
- **publish 後検証** の自動化 (target version が registry に届くまで polling)
