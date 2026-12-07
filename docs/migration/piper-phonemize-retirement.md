# piper-phonemize の廃止

piper-plus は、すべてのランタイム (Python / Rust / C# / Go / WASM / C++ / Kotlin / Swift) で独自の G2P を使って音素化します。eSpeak-ng と、それを包む `piper-phonemize` は推論に使っていません。そのため、リポジトリに同梱していた `piper-phonemize` と、その wheel を作る CI を廃止しました (#996、親 Issue #993)。

## 削除したもの

| 削除したもの | 役割 |
|---|---|
| `src/piper_phonemize_bundled/` | eSpeak-ng を同梱した `piper-phonemize` 1.2.0 のソース (pybind11 拡張) |
| `.github/workflows/build-phonemize-wheels.yml` | 上記の Windows wheel のビルドと、`phonemize-v*` タグからの PyPI 公開 |
| `src/python/tests/test_piper_phonemize_debug_env.py` | 上記パッケージの `PIPER_PLUS_PHONEMIZE_DEBUG` を検証するテスト。対象のパッケージごと削除した |
| `cmake/copy_dlls.cmake`、`cmake/apply_piper_phonemize_patch.cmake` | 旧 C++ ビルドで piper-phonemize / eSpeak-ng の DLL とデータをコピーするための補助。どこからも呼ばれていなかった |
| `cmake/find_onnxruntime_windows.cmake` の旧検索パス | piper-phonemize のビルドツリーから ONNX Runtime を探すパス。現在は NuGet 版を取得する |

あわせて、Python CI の path filter、CodeQL の除外、ruff と mypy の個別設定、`scripts/check_no_legacy_piper_imports.py` の除外パスから、削除したツリーへの参照を消しました。`import piper` の再侵入を防ぐ gate そのものは残しています。

環境変数 `PIPER_PLUS_PHONEMIZE_DEBUG` と `ESPEAK_DATA_PATH` は、どのランタイムや学習スクリプトからも読まれなくなりました ([環境変数一覧](../getting-started/environment-variables.md))。設定しても何も起きません。

## 公開済みの配布物は変更しない

- PyPI の `piper-phonemize` (1.0.0 / 1.1.0) は上流 [rhasspy/piper-phonemize](https://github.com/rhasspy/piper-phonemize) のプロジェクトです。削除も yank もしません。本リポジトリの workflow から同梱版 1.2.0 が PyPI に公開されたことはありません。
- `phonemize-v*` の Git タグと GitHub Releases は、作られたことがありません。既存のほかのタグ・Releases・PyPI / npm / crates.io / NuGet の公開物も、削除や yank の対象にしません。
- piper-plus 本体のパッケージ (`piper-plus`、`piper-plus-g2p` など) は、もともと `piper-phonemize` に依存していません。推論の利用者が対応する必要はありません。

## 学習の前処理

`src/python/piper_train/preprocess.py` の `--phoneme-type espeak` / `text` は、今も root `pyproject.toml` の `preprocess` extra から入る PyPI の `piper-phonemize` を使います。この経路は #995 で独自 G2P に移します。`preprocess` extra と `uv.lock` からの `piper-phonemize` の削除は、#995 の完了後に別の変更として行います。それまでは、eSpeak 系の前処理に関する手順は変わりません。

新しく前処理を行う場合は、独自 G2P を使う音素タイプ (`openjtalk` / `multilingual` など。`--language` に `ja` や `ja-en-zh-es-fr-pt` を渡すと自動で選ばれる) を使ってください。手順は[学習ガイド](../guides/training/training-guide.md)を参照してください。

## 同梱版を自分でビルドしていた場合

`src/piper_phonemize_bundled/` から wheel を自分でビルドしていた場合は、削除前のコミットから取り出せます。

```bash
git checkout 120c7ede -- src/piper_phonemize_bundled
```

ただし、このソースは今後保守しません。eSpeak-ng は GPL-3.0 のため、配布物に含める場合はそのライセンス条件に従ってください。
