# changelog.d — CHANGELOG の断片

利用者に見える変更 (機能・振る舞い・CLI・API・配布物・CI の gate など) をする PR は、
`CHANGELOG.md` を直接編集せず、このディレクトリに **新しいファイルを 1 つ足す**。
全 PR が `CHANGELOG.md` の `## [Unreleased]` の同じ節に追記すると、dev を取り込むたびに
GitHub 上で衝突するため (`merge=union` は GitHub では効かない)。

## ファイル名

`changelog.d/<name>.<category>.md`

- `<name>`: PR 番号 (例 `1435`) か、ほかの PR と重ならない短い名前 (例 `ci-changelog-fragments`)。
  `[A-Za-z0-9_-]` のみ。
- `<category>`: 次のどれか。リリース時に `CHANGELOG.md` の同名の節 (`### Breaking` など) に入る。

  | category | 節 |
  |---|---|
  | `breaking` | `### Breaking` (移行ガイドへのリンクが必須、下記) |
  | `added` | `### Added` |
  | `changed` | `### Changed` |
  | `deprecated` | `### Deprecated` |
  | `removed` | `### Removed` |
  | `fixed` | `### Fixed` |
  | `security` | `### Security` |

1 つの PR で複数の節に書くときは、節ごとにファイルを分ける (例 `1435.added.md` と `1435.fixed.md`)。

## 中身

今の `CHANGELOG.md` の 1 項目と同じ形の Markdown の箇条書き。見出し (`#`) は書かない。

```markdown
- CLI (`--foo`, #1435): what changed, in the same English style as CHANGELOG.md.
  Continuation lines are indented by two spaces.
```

- `breaking` の各項目には `docs/migration/v*-to-v*.md` へのリンクを 1 つ以上入れる
  (`scripts/check_migration_xref.py` が検査する。規則は [docs/migration/README.md](../docs/migration/README.md))。
- 相対リンクは、断片が畳み込まれる先の `CHANGELOG.md` (リポジトリのルート) から見た形で書く
  (例: `docs/ci/pr-vs-dev-matrix.md`。`../docs/...` ではない)。link-check (lychee) は `changelog.d/` を見ず、
  `scripts/check_changelog_fragments.py` がルートから見てリンク先があるかを検査する。
- パッケージ別の changelog (`src/python/g2p/CHANGELOG.md`、`src/wasm/g2p/CHANGELOG.md`、
  `src/wasm/openjtalk-web/CHANGELOG.md`) は、これまでどおり直接編集する。

## 検査

- `scripts/check_changelog_fragments.py` (pre-commit `changelog-fragments`、CI `lint-gates.yml`):
  ファイル名・category・中身の形を検査する。PR では、`CHANGELOG.md` の `## [Unreleased]` の
  項目数が base より増えていたら落とす (新しい項目は断片に書く。既存項目の修正・削除は可)。

## リリース時

```bash
python scripts/build_changelog.py preview          # [Unreleased] がどうなるかを表示
python scripts/build_changelog.py collect          # 断片を [Unreleased] に畳み込み、断片を消す
python scripts/promote_changelog.py --version X.Y.Z  # [Unreleased] → [X.Y.Z] - YYYY-MM-DD
```

`promote_changelog.py` は断片が残っていると止まる。同じ節の中では、PR 番号の断片が番号順に、
そのほかが名前順に並ぶ。
