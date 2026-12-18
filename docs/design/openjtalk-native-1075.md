# OpenJTalk native pin boundaries (#1075)

## Version decision

The version every runtime aligns on is `pyopenjtalk-plus` 0.4.1.post9 (not
post10), the version the training data and the three `uv.lock` files already
resolve. The onnxruntime-based reading of 「何」 that post9 can add
(`predict_nani`) stays off: the Python G2P and runtime call OpenJTalk with
`predict_nani=False`, so training and inference read 「何」 from the
dictionary alone and no runtime needs onnxruntime for G2P. Moving to another
version later goes through `/bump-deps` and the Japanese golden of #1021.

This note records the native part of the `pyopenjtalk-plus` 0.4.1.post9
upgrade. The Python dependency floor, the `predict_nani`/ONNX behavior, and
the canonical `docs/spec/dictionary-versions.toml` row remain with the
separate Python slice of #1075; changing those here would make the native PR
temporarily disagree with the Python requirements.

## Native build source

The CMake and Go OpenJTalk builds now use the same official PyPI sdist:

- URL: `https://files.pythonhosted.org/packages/1a/e7/03cc1d971260ae90cc35370965d6d8e612cc8b8588d2f81db7cd2accf9ad/pyopenjtalk_plus-0.4.1.post9.tar.gz`
- SHA-256: `cdcb0746659857554c6dad23956cad77e21f76c9f3dfa000ea2f8d4f0ba11d99`
- size: 25,023,543 bytes

The archive was downloaded from PyPI and hashed locally. It contains the
expected `lib/open_jtalk/src/CMakeLists.txt` and the
`pyopenjtalk/dictionary/{sys.dic,unk.dic,matrix.bin,char.bin,rewrite.def}`
files used by the two native build paths. No generated dictionary binary was
regenerated.

## Deliberately separate dictionary identities

When this build-source slice landed, the native C++ runtime and C#
`DictionaryManager` auto-download still used the r9y9 OpenJTalk release
archive:

- URL: `https://github.com/r9y9/open_jtalk/releases/download/v1.11.1/open_jtalk_dic_utf_8-1.11.tar.gz`
- SHA-256: `fe6ba0e43542cef98339abdffd903e062008ea170b04e7e2a35da805902f382a`
- verified size: 23,646,843 bytes

The follow-up runtime slice (#1163) moved both auto-downloads to the post9
sdist above: they verify the same SHA-256, extract only the eight dictionary
files plus `COPYING`, and publish them to the versioned cache
`<data_dir>/pyopenjtalk_plus-0.4.1.post9` by rename. The old
`<data_dir>/open_jtalk_dic_utf_8-1.11` cache is neither read nor deleted, and
explicit paths (`OPENJTALK_DICTIONARY_PATH`, executable-relative and system
paths) keep their priority. The Linux/Windows `build-piper` packages bundle
the same post9 dictionary. With post9, some Japanese text yields different
phoneme IDs (`桜の花が満開になりました。`: 40 IDs with r9y9, 39 with post9).

A later slice (#1075 remainder, with #1224) moved the last two downloaders:
the Rust `piper-core` dictionary manager (feature `dict-download`, used only
when `naist-jdic` is off) now downloads the same post9 sdist into
`<data_dir>/pyopenjtalk_plus-0.4.1.post9` the way C++ and C# do, and the npm
`@piper-plus/g2p` `DictLoader` default takes the eight files from the sdist's
`pyopenjtalk/dictionary/` directory. The Rust/WASM G2P route still embeds
`jpreprocess` with `naist-jdic`. The Pages legacy C-WASM bundle is staged by
`prepare-dictionary.sh` from the post9 sdist, and its `assets.json` now names
that source and hash.

The repository used to track the r9y9 1.11 dictionary as
`src/wasm/openjtalk-web/assets/dict/` with `dict.tar.gz` and `assets.json`.
Replacing it with post9 would add another ~100 MB `sys.dic` and a ~24 MB
archive to the history, and nothing read the tracked copy: Pages
regenerates it with `prepare-dictionary.sh`, the npm package does not ship
it, and only manual diagnostic scripts under `test/` load it. The #1075
cleanup removed the three paths from the repository and ignores them;
`prepare-dictionary.sh` creates them (`TESTING.md`), and the old
`prepare-assets.sh`, which copied a 1.11 dictionary out of a
`wasm_open_jtalk` clone, now runs it.

The `docker/cpp-inference` images install the dictionary cmake extracts;
their fallback, used only when the install prefix lacks it, downloaded the
r9y9 archive and now downloads the same post9 sdist and checks its
SHA-256.

The C++ CI jobs (`.github/workflows/_build-test-cpp.yml`) fetched the r9y9
1.11 dictionary from SourceForge for `OPENJTALK_DICTIONARY_PATH` until the
CI slice of #1075. With it, the Japanese ID checks of
`src/cpp/tests/test_phoneme_ids_layout.cpp` fell back to a layout check.
The jobs now copy the post9 dictionary cmake extracts from the pinned sdist
(`build/share/open_jtalk/dic`, `URL_HASH` in `cmake/ExternalDeps.cmake`)
and set `PIPER_PLUS_EXPECT_POST9_DICTIONARY=1`, which makes that fallback a
test failure. `tests/scripts/test_openjtalk_post9_download_contract.py`
pins the copy and rejects an r9y9 or SourceForge dictionary URL in the
workflow.
C# Core does not bundle dictionary bytes; the active CLI `DotNetG2PEngine` uses the
external `DotNetG2P`/`DotNetG2P.MeCab` NuGet engine with the dictionary that
`DictionaryManager` resolves.
