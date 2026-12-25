# Migration guides

`piper-plus` の version-to-version migration guide はすべてこのディレクトリに置きます。 ユーザー視点で **既存コードがそのままでは動かなくなる変更** (= breaking change) を解説するのが目的です。 内部リファクタや非互換ではない API 追加はここではなく `CHANGELOG.md` の `### Added` / `### Changed` 節で扱います。

> v1.11 → v1.12 と v1.12 → v2.0 は移行時点の履歴アンカーを保った資料です。現行の新規導入は [v2.0.2 release](https://github.com/ayutaz/piper-plus/releases) とリポジトリの Quick Start を起点にし、履歴資料にある旧コマンドや旧資産を現行公開物の互換性保証と解釈しないでください。

## ファイル命名規則

`v<X>-to-v<Y>.md` の形 (例: `v1.11-to-v1.12.md`)。 hot-fix を伴う場合も major.minor 単位で 1 ファイルに集約し、 patch-level の細分化はしません (`v1.12.0-to-v1.12.1.md` 等は作らない)。

例外として、 patch release 内の 1 つの話題だけを扱う移行資料は話題名のファイルにします (例: `provider-environments.md`、 `python-g2p-license.md`)。 `scripts/check_migration_xref.py` は `v*-to-v*.md` へのリンクだけを数えるため、 `### Breaking` の entry には話題名ファイルに加えて `v<X>-to-v<Y>.md` へのリンクも 1 つ含めてください。

## 見出し規約

各 migration guide のトップ見出しは `# vX → vY migration guide`。 そのほかの構造は自由ですが、 個別の breaking change には **`## <change-id>` の H2 見出し** を 1 つずつ用意してください。 H2 見出しのテキストは GitHub Markdown anchor として CHANGELOG から `[label](docs/migration/vX-to-vY.md#change-id)` で参照されるので、 一度公開した H2 はリネームしないでください (anchor が壊れます)。

H2 anchor slug の算出:

1. lower-case にする
2. `[^\w\s-]` (`\w` = alphanum + underscore) に該当する文字を削除
3. 空白 1 文字ごとに `-` へ置換 (**連続空白は潰さない**、 **underscore もそのまま残す**)
4. 先頭・末尾の `-` を trim

例:

| 見出し | anchor |
|--------|--------|
| `## foo removal` | `#foo-removal` |
| ``## `Generator` class removal`` | `#generator-class-removal` |
| `## config schema v2` | `#config-schema-v2` |
| ``## `piper` → `piper_plus` 改名`` | `#piper--piper_plus-改名` |
| `## v1.12 → v2.0 migration guide` | `#v112--v20-migration-guide` |

> underscore は **dash に潰さない**。 GitHub の実アンカーを実測して確認済み:
> `docs/migration/v1.12-to-v2.0.md` の Issue #590 見出しは GitHub 上で
> `id="user-content-piper--piper_plus--piper-plus-改名-issue-590"` になる。
> 連続空白も同様に潰さない — 矢印などを除去した跡の 2 つの空白が `--` として
> 残る (`# v1.12 → v2.0 migration guide` → `#v112--v20-migration-guide`)。
> 以前はどちらも潰す規則だったため、 規則どおりに書いたリンクが GitHub で
> 壊れるという逆転が起きていた。

絵文字や日本語を含む見出しは、 上記アルゴリズム後に空になる可能性があります。 その場合は ASCII subset の代替見出しを併設するか、 CHANGELOG 側から anchor を省略してください (anchor なしのファイル link は許可されます)。

## CHANGELOG との cross-ref

破壊的変更の CHANGELOG 項目は `changelog.d/<name>.breaking.md` の断片に書きます ([changelog.d/README.md](../../changelog.d/README.md))。 断片の各 entry (と、 既に `CHANGELOG.md` の `## [Unreleased]` > `### Breaking` にある entry) には **少なくとも 1 つ** の `docs/migration/v*-to-v*.md` リンクを含めてください。 `scripts/check_migration_xref.py` (CI `lint-gates.yml` の `migration-guide-lint` step + pre-commit `migration-guide-lint`) が自動検査します。 リリース時に断片は `### Breaking` に畳み込まれます。

書式例:

```markdown
### Breaking

- Docker base image を CUDA 12.8.1 + Ubuntu 24.04 にアップグレードしました。 host driver R570+ が必要です。 ([移行ガイド](docs/migration/v1.12-to-v2.0.md#docker-base-image-upgrade))
- TF32 が default で有効化されました。 ([移行ガイド](docs/migration/v1.12-to-v2.0.md#tf32-default-on))
```

`### Breaking` という見出しテキストは厳密に一致する必要があります。 `### Changed (Breaking)` のような変則は検査対象外になるため、 ユーザー向け migration 情報は **必ず `### Breaking` 節に集約**してください。

## anchor を省略してよい場合

- migration guide の全体概要 link (`[v2.0 migration overview](docs/migration/v1.12-to-v2.0.md)`)
- 同じ breaking change を別 entry が anchor 付きで参照済みで、 こちらは context link

CI は anchor なしを fail にはしません。 ただし strict CI で `--strict-anchor` flag を指定するとき (release branch 等で運用予定) は anchor 必須になります。

## 利用可能な migration guide

- [v1.11 → v1.12](v1.11-to-v1.12.md) — HiFi-GAN `Generator` 削除 + `phonemize()` 戻り値変更 + streaming/SSML 関連
- [v1.12 → v2.0](v1.12-to-v2.0.md) — Issue #527 Python 3.13 + CUDA 12.8 + Ubuntu 24.04 統一 + 新 GPU 最適化 (TF32 / bf16-mixed default)
- [Python 2.0.2 の provider と WebUI 環境](provider-environments.md) — v2.0.2 から CPU/GPU の ORT を `[cpu]` / `[gpu]` extra で明示的に選ぶ
- [Python 英語G2Pのライセンス対応](python-g2p-license.md) — `piper-plus==2.0.2` / `piper-plus-g2p==0.3.1` での Distance 依存の除去と既存配布物との差
- [v2.1 → v2.2](v2.1-to-v2.2.md) (仮称、リリース時に確定) — 学習用前処理 `piper_train.preprocess` の eSpeak / codepoint 経路の廃止と単言語 native 前処理 (Issue #995)
- [piper-phonemize の廃止](piper-phonemize-retirement.md) — 同梱 `piper-phonemize` と wheel CI の削除 (#996)。公開済みの配布物は変更しない

## 関連 doc

- [CHANGELOG.md](../../CHANGELOG.md) — release notes
- [docs/spec/release-versions.toml](../spec/release-versions.toml) — release version pin
