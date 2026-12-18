# pyopenjtalk-plus の版を上げる手順

日本語 G2P は pyopenjtalk-plus（OpenJTalk と NAIST-JDIC の同梱版）で文を読みます。pyopenjtalk-plus は post 版でも読み・無声化・アクセントが変わります（#1021）。

| 文 | 0.4.1.post8 | 0.4.1.post9 | 0.4.1.post10 以降 |
|----|-------------|-------------|-------------------|
| 一直 | `i [ ch i ] j i k i`（いちじき） | `k a [ z u ] n a o`（かずなお） | post9 と同じ |
| 一二三 | `h i [ f u m i`（ひふみ） | `hy a [ k u n i ] [ j u u s a [ N_uvular`（ひゃくにじゅうさん） | `i [ ch i n i ] i s a [ N_uvular`（いちにいさん） |
| ごちそうさま | `g o [ ch I s o o s a m a` | post8 と同じ | `g o [ ch i s o o s a m a`（`I` の無声化がなくなる） |

モデルは学習した時の音素列で話します。推論するときの版が学習時と違うと、同じ文でも別の音素列がモデルに入ります。そのため、版は次の方針で扱います。

## 方針

- 学習・配布・lock のすべてで、pyopenjtalk-plus を 1 つの版に完全に固定します（`==`）。現在の版は `0.4.1.post9` です。辞書の取得元（#1075）と、学習に使った版に合わせています。
- 範囲指定（`>=` や `<1`）は使いません。範囲にすると、PyPI から入れた利用者には、その時点の最新版が入ります。その場合、学習時と異なる音素列で推論することになります。
- 版を上げるのは、新しい版の差分を確かめて、それを受け入れると決めたときだけです。版を上げる PR では、固定している全箇所、lock、golden を同時に変えます。

固定している場所と、ずれを検出する仕組みは次のとおりです。

| 場所 | 内容 | 検査 |
|------|------|------|
| `pyproject.toml`（4 箇所）、`src/python/pyproject.toml`、`src/python/g2p/pyproject.toml`（`ja` と `all`）、`src/python_run/requirements.txt`、`huggingface-space/requirements.txt` | `pyopenjtalk-plus==<版>` | `scripts/check_pyopenjtalk_post9_sync.py`（pre-commit `pyopenjtalk-post9-sync`、`python-tests`） |
| `uv.lock`、`src/python/g2p/uv.lock`、`environments/webui/uv.lock` | 解決された版 | 上と同じ。cmake の版とは `scripts/check_openjtalk_version_sync.py` で比べる |
| `docs/spec/dictionary-versions.toml` の `[japanese.pyopenjtalk_plus]` | `version`、`pypi_constraint`、`sdist_url`、`sdist_sha256` | `scripts/check_pyopenjtalk_post9_sync.py` |
| `tests/fixtures/g2p/ja_golden.json` | 364 文（`phoneme_test_cases.json` の ja 53 件を含む）の音素列と A1/A2/A3 prosody、生成した版 | `src/python/g2p/tests/test_ja_golden.py`（`g2p-python-ci`、`python-tests`） |
| `cmake/ExternalDeps.cmake`、`src/go/scripts/build-openjtalk.sh`、各ランタイムの辞書の自動取得、Dockerfile | sdist の URL と SHA-256 | `scripts/check_openjtalk_version_sync.py`、`tests/scripts/test_openjtalk_post9_download_contract.py` |

`test_ja_golden.py` は、入っている版が golden を作った版と違うだけでも失敗します。文の出力が 1 つも変わらない版でも、golden を作り直さずに版だけを上げることはできません。

## 版を上げる手順

### 1. 差分を見る

固定を変える前に、新しい版を一時的な環境に入れます。その環境で golden と比べると、変わる文の一覧が出ます。この確認では、リポジトリのファイルは変わりません。

```bash
uv venv /tmp/pyopenjtalk-next
VIRTUAL_ENV=/tmp/pyopenjtalk-next uv pip install "pyopenjtalk-plus==<新しい版>" -e src/python/g2p
/tmp/pyopenjtalk-next/bin/python scripts/regenerate_ja_g2p_golden.py --check
```

`--check` は、変わる文ごとに古い版と新しい版の音素列を出し、最後に件数を出します。音素は同じで prosody だけが変わった文には、`(prosody only)` と付きます。差分の例として、post9 から post10 では 364 文のうち 58 文が変わります（`シープラスプラス`、`ギットハブ`、`ごちそうさま` など）。

### 2. 受け入れるかを決める

変わった文を、次の観点で確かめます。

- 読みが正しくなったのか、悪くなったのか。
- 無声化（`I`、`U`）とアクセント（`[`、`]`）の変化が、話し方として自然か。
- 学習済みモデルへの影響。モデルは古い版の音素列で学習しています。差が大きい場合は、新しい版で再学習またはファインチューニングするかを決めます。

受け入れない場合は、版を上げません。上げない理由と差分を Issue に残します。

### 3. 固定している全箇所を変える

上の表の pyproject.toml と requirements.txt の `==<版>` をすべて変えます。`docs/spec/dictionary-versions.toml` の `version`、`pypi_constraint`、`sdist_url`、`sdist_sha256` も変えます。

C++、Go、各ランタイムの辞書の自動取得も、同じ sdist にそろえます。対象のファイルは `/bump-deps openjtalk --target <新しい版>` の案と、`.claude/skills/bump-deps/SKILL.md` の「openjtalk bump 案」に従います。

### 4. lock を作り直す

3 つの lock で、pyopenjtalk-plus だけを上げます。

```bash
uv lock --upgrade-package pyopenjtalk-plus
(cd src/python/g2p && uv lock --upgrade-package pyopenjtalk-plus)
(cd environments/webui && uv lock --upgrade-package pyopenjtalk-plus)
git diff --stat -- '*uv.lock'
```

pyopenjtalk-plus に関係ない行が変わったら、その差分は混ぜません。lock の先頭にある `revision` が変わるのは、作った uv の版が違うためです。各 lock を作ったときと同じ uv の版で作り直します。

### 5. golden を作り直す

lock の版を入れた G2P の環境で、golden を作り直します。

```bash
(cd src/python/g2p && uv sync --extra all --extra dev)
uv run --project src/python/g2p --no-sync python scripts/regenerate_ja_g2p_golden.py
uv run --project src/python/g2p --no-sync python scripts/regenerate_ja_g2p_golden.py --check
```

日本語の他の fixture も、同じ版で作り直します。

- `scripts/regenerate_ja_openjtalk_runtime_ids.py`（`tests/fixtures/g2p/ja_openjtalk_runtime_ids.json`）
- `tests/fixtures/g2p/phoneme_test_cases_golden.json` の ja（`tools/generate_g2p_golden.py --include-ja`）

### 6. 検査を通す

```bash
uv run --no-sync python scripts/check_pyopenjtalk_post9_sync.py
uv run --no-sync python scripts/check_openjtalk_version_sync.py
(cd src/python/g2p && uv run --no-sync pytest tests/test_ja_golden.py --no-cov)
```

### 7. PR に差分を書く

手順 1 の `--check` の出力（変わった文と、古い版・新しい版の音素列）を PR 本文に載せます。手順 2 の判断と、学習済みモデルへの対応も書きます。

## golden に文を足す

`tests/fixtures/g2p/ja_golden.json` の `cases` に、`text` と `notes` だけを書いた項目を足します。そのあと、手順 5 の `regenerate_ja_g2p_golden.py` を実行します。期待値は、入っている版で埋まります。

版によって出力が変わった文は、`test_ja_golden.py` の `VERSION_SENSITIVE` にも入れます。これで、golden からその文を消すとテストが失敗します。

## 注意

- Python 3.15 向けの wheel は、0.4.1.post9 にはありません（post11 から提供）。そのため、Python 3.15 では sdist からビルドします。ビルドには C/C++ コンパイラと CMake が必要です。
- 「何」の読みを推定する機能（`predict_nani`）は、onnxruntime があるときに有効になります。piper-plus の G2P はこれを常に無効にしています（#1075）。そのため、onnxruntime の有無で golden の結果は変わりません。
