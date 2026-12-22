---
name: skill-health
description: `.claude/skills/*/SKILL.md` の frontmatter / referenced script 実在 / trigger 衝突 / `.claude/hooks/*.sh` の executable+shebang を検査する meta-skill。 メタワークフロー監査で「hook script rot が最高リスク」と判明したため、 commit 前または skill 編集後に呼んで health check を行う。
disable-model-invocation: false
allowed-tools: Bash(uv run *) Bash(ls *) Bash(test *) Bash(file *) Bash(stat *) Read Grep
---

# Skill / Hook Health Check

このプロジェクトの自動化資産 (skills / tracked hook scripts / `.pre-commit-config.yaml` の hook 定義) を実体から数えて meta-level で健全性検証する。

read-only で、 検査結果を report として返すのみ。 修正は別 skill / 手動で。

## カバー範囲

| 検証対象 | 内容 |
|---------|------|
| SKILL.md frontmatter | name / description / allowed-tools の必須 key、 description 長 |
| name ↔ directory 一致 | `.claude/skills/foo/SKILL.md` の `name: foo` であること |
| scripts/*.py 参照 | SKILL.md 内で参照されるスクリプトが repo 内に実在 |
| trigger 衝突 | 複数 skill の description で同じ 「...」 が使われていないか |
| hook 実行可能性 | `.claude/hooks/*.sh` の executable bit + shebang |
| settings.json の hook 参照 | `.claude/settings.json` が読め、 参照する hook script が実在し +x と shebang を持つ。 `.claude/hooks/*.sh` (`test-*.sh` を除く) がすべて登録されている。 `guard-bash.sh` が `Bash` の `PreToolUse` hook として登録されている |

## 実行ステップ

### 1. 検査スクリプト実行

```bash
uv run python scripts/check_skill_health.py --verbose
```

期待出力例:

```text
inspected <N> skills, <M> hooks
OK skill-health: <N> skill(s), <M> hook(s) inspected
```

### 2. 失敗時の対応

| エラー種別 | 修正案 |
|----------|------|
| `frontmatter not parseable` | YAML 構文エラー。 `---` 行 + key: value を見直す |
| `missing frontmatter key: name` | SKILL.md 冒頭に name 追加 |
| `name does not match directory` | ディレクトリ名と SKILL.md の name を揃える |
| `references <path> but file does not exist` | 参照されるスクリプトを作るか SKILL.md から消す |
| `trigger fragment used by: [...]` | 複数 skill で同じ trigger 文言 → どちらかを書き換えて曖昧性除去 |
| `not executable` | `chmod +x .claude/hooks/*.sh` |
| `no shebang on line 1` | `#!/usr/bin/env bash` を 1 行目に追加 |
| `hook <path> does not exist` | settings.json の `command` を実在する script 名に直す (改名・削除の追従漏れ) |
| `not registered in .claude/settings.json` | settings.json に hook を登録するか、 不要なら script を消す |
| `guard-bash.sh must be registered as a PreToolUse hook matching Bash` | `PreToolUse` の `"matcher": "Bash"` に `guard-bash.sh` を戻す (`gh pr create` などを止める guard) |

### 3. CI 連携

`.github/workflows/lint-gates.yml` の `skill-health` step が毎 PR と dev への push で実行し、 エラーがあれば落とす。 `.pre-commit-config.yaml` の `skill-health` hook も、 `.claude/settings.json` / `.claude/hooks/` / `.claude/skills/` / `scripts/` の変更を含む commit で同じ検査を回す (削除だけの commit は pre-commit が走らないので CI が受け持つ)。 trigger 衝突は警告だけで exit code に影響しない。 gate 自身のテスト (`tests/scripts/test_check_skill_health.py`) は `scripts-tests.yml` で回る。

## 注意

- **自動修復しない**: 検査結果のみ。
- **trigger 衝突**: 「コミット前」 のような短い fragment は多数 skill に出現しても問題ないが、 「7 エージェント並列レビュー」 のような特定 skill 専用文言が他に漏れていたら衝突。
- **frontmatter 長さ警告**: description は 80-400 chars が推奨。 800 chars 超は単一文を超えており指針違反。

## 使用例

```text
# 全 skill / hook の health check
/skill-health

# verbose で全 skill / hook を一覧
/skill-health verbose
```

## 期待効果

- skill / hook の **script reference rot** を CI (lint-gates) で毎 PR 検査
- settings.json と `.claude/hooks/` のずれ (改名・登録漏れで guard が黙って無効になる) の検出
- `name ↔ directory` ミスマッチ (skill 追加時の rename 忘れ) の早期発見
- **trigger 衝突** の検出 (どの skill が呼ばれるべきか LLM に曖昧)
- `.claude/hooks/*.sh` の **shebang 漏れ / executable 漏れ** 防止
