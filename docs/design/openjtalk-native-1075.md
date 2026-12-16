# OpenJTalk native pin boundaries (#1075)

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

The Rust runtime's dictionary download manager still uses the r9y9 archive
above, not the pyopenjtalk-plus sdist. The Rust/WASM G2P route embeds `jpreprocess` with `naist-jdic`, while
the browser OpenJTalk helper can receive an external dictionary and verifies a
caller-supplied SHA-256. The browser's prepared dictionary script still uses
its existing OpenJTalk 1.11 source and no large asset was regenerated.
C# Core does not bundle dictionary bytes; the active CLI `DotNetG2PEngine` uses the
external `DotNetG2P`/`DotNetG2P.MeCab` NuGet engine with the dictionary that
`DictionaryManager` resolves.
