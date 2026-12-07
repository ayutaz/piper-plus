# piper-phonemize の廃止

piper-plus は、すべてのランタイム (Python / Rust / C# / Go / WASM / C++ / Kotlin / Swift) で独自の G2P を使って音素化します。eSpeak-ng と、それを包む `piper-phonemize` は、推論にも学習の前処理 (#995 以降) にも使っていません。そのため、リポジトリに同梱していた `piper-phonemize` と、その wheel を作る CI を廃止しました (#996、親 Issue #993)。

## 削除したもの

| 削除したもの | 役割 |
|---|---|
| `src/piper_phonemize_bundled/` | eSpeak-ng を同梱した `piper-phonemize` 1.2.0 のソース (pybind11 拡張) |
| `.github/workflows/build-phonemize-wheels.yml` | 上記の Windows wheel のビルドと、`phonemize-v*` タグからの PyPI 公開 |
| `src/python/tests/test_piper_phonemize_debug_env.py` | 上記パッケージの `PIPER_PLUS_PHONEMIZE_DEBUG` を検証するテスト。対象のパッケージごと削除した |
| `cmake/copy_dlls.cmake`、`cmake/apply_piper_phonemize_patch.cmake` | 旧 C++ ビルドで piper-phonemize / eSpeak-ng の DLL とデータをコピーするための補助。どこからも呼ばれていなかった |
| `cmake/find_onnxruntime_windows.cmake` の旧検索パス | piper-phonemize のビルドツリーから ONNX Runtime を探すパス。現在は NuGet 版を取得する |
| root `pyproject.toml` の `preprocess` extra と `uv.lock` の `piper-phonemize` | 学習の前処理の eSpeak 経路のために PyPI の `piper-phonemize` を入れていた (macOS x86_64 + CPython 3.11 / 3.12 のみ)。#995 でその経路が無くなった |

あわせて、Python CI の path filter、CodeQL の除外、ruff と mypy の個別設定、`scripts/check_no_legacy_piper_imports.py` の除外パス、typosquatting 監視の allowlist から、削除したものへの参照を消しました。`import piper` の再侵入を防ぐ gate は残し、`piper_phonemize` の import も検出するようにしました。

環境変数 `PIPER_PLUS_PHONEMIZE_DEBUG` と `ESPEAK_DATA_PATH` は、どのランタイムや学習スクリプトからも読まれなくなりました ([環境変数一覧](../getting-started/environment-variables.md))。設定しても何も起きません。

## 公開済みの配布物は変更しない

- PyPI の `piper-phonemize` (1.0.0 / 1.1.0) は上流 [rhasspy/piper-phonemize](https://github.com/rhasspy/piper-phonemize) のプロジェクトです。削除も yank もしません。本リポジトリの workflow から同梱版 1.2.0 が PyPI に公開されたことはありません。
- `phonemize-v*` の Git タグと GitHub Releases は、作られたことがありません。既存のほかのタグ・Releases・PyPI / npm / crates.io / NuGet の公開物も、削除や yank の対象にしません。
- piper-plus 本体のパッケージ (`piper-plus`、`piper-plus-g2p` など) は、もともと `piper-phonemize` に依存していません。推論の利用者が対応する必要はありません。

## 学習の前処理と `preprocess` extra

`src/python/piper_train/preprocess.py` は #995 で独自 G2P だけを使うようになり、`piper_phonemize` を import しなくなりました。`--phoneme-type espeak` / `text` の廃止と移行手順は [v2.1 → v2.2](v2.1-to-v2.2.md) を参照してください。

これに合わせて、PyPI の `piper-phonemize` を入れるだけだった root `pyproject.toml` の `preprocess` extra と、`uv.lock` の該当行も削除しました。root の `piper-plus-workspace` は公開していないパッケージなので、公開済みパッケージの利用者には影響しません。

- `uv sync --extra preprocess` は、extra が無いためエラーになります。前処理に追加の extra は不要なので、`--extra preprocess` を外してください。
- `.py` ファイルに `import piper_phonemize` / `from piper_phonemize import ...` を書くと、`scripts/check_no_legacy_piper_imports.py` (pre-commit の `no-legacy-piper-imports`) が失敗します。音素化には `piper_plus_g2p` を使ってください。
- 旧 eSpeak のデータセットやモデルを続けて使う場合は、上流 Piper か piper-plus v2.1.0 以前の環境を使ってください ([v2.1 → v2.2](v2.1-to-v2.2.md#旧-espeak-のデータセットモデル))。

## 同梱版を自分でビルドしていた場合

`src/piper_phonemize_bundled/` から wheel を自分でビルドしていた場合は、削除前のコミットから取り出せます。

```bash
git checkout 120c7ede -- src/piper_phonemize_bundled
```

ただし、このソースは今後保守しません。eSpeak-ng は GPL-3.0 のため、配布物に含める場合はそのライセンス条件に従ってください。
