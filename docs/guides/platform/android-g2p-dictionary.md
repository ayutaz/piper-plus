# Android G2P — OpenJTalk 辞書配布ガイド (Issue #388)

`piper-plus-g2p-android` の AAR には **OpenJTalk 辞書 (~102MB) は同梱しません**。
他の 7 言語 (en / zh / ko / es / fr / pt / sv) はすべて `libpiper_plus.so`
内のデータと規則ベース実装で完結するため、辞書ハンドル無しで動作します。
日本語のみが OpenJTalk の辞書を必要とするため、利用するアプリ側で 3 つの
配布パターンから選んでください。

> 関連: [要件定義書 §6.4](../../reference/kotlin-g2p-requirements.md)、
> [`OpenJTalkDictionary`](../../../android/piper-plus-g2p/src/main/java/com/piperplus/g2p/OpenJTalkDictionary.kt)、
> [`DictionaryDownloader`](../../../android/piper-plus-g2p/src/main/java/com/piperplus/g2p/DictionaryDownloader.kt)

---

## 1. 辞書ハンドルの種類

`OpenJTalkDictionary.fromAssets(context)` を呼ぶ前に、辞書がどこにあるか
を決めます。`PiperPlusG2p.create(context, dictionary = …)` 時に
`null` を渡せば日本語以外の 7 言語のみで動作します。`fromAssets` と
`fromPath` はパスを遅延検証するため、辞書を渡す場合は
`dictionary.exists()` を確認してから `create` することを推奨します。

| パターン | API | 配布物のサイズ影響 | F-Droid 互換 | UX |
|--------|-----|----------------|--------------|----|
| A. App assets バンドル | `OpenJTalkDictionary.fromAssets(context)` | APK +102MB | ◎ | ◎ (オフライン可) |
| B. Play Asset Delivery | `OpenJTalkDictionary.fromPath(packPath)` | install-time pack | ✕ (F-Droid 非対応) | ◎ |
| C. Runtime DL | `DictionaryDownloader.download(context)` | APK 同程度 | △ (Anti-Feature 申告) | △ (初回のみ DL) |

---

## 2. パターン A: App assets

最もシンプル。APK に辞書を同梱し、初回起動時に `filesDir` へ展開します。

```text
my-app/
└── src/main/assets/open_jtalk_dic/
    ├── COPYING
    ├── char.bin
    ├── left-id.def
    ├── matrix.bin
    ├── pos-id.def
    ├── rewrite.def
    ├── right-id.def
    ├── sys.dic
    └── unk.dic
```

**手順:**

1. 他のランタイムと同じ pyopenjtalk-plus 0.4.1.post9 の sdist を取得し、SHA-256 を確かめる
   (URL と値は [`docs/spec/dictionary-versions.toml`](../../spec/dictionary-versions.toml) の
   `[japanese.pyopenjtalk_plus]`):

   ```bash
   curl -fLO https://files.pythonhosted.org/packages/1a/e7/03cc1d971260ae90cc35370965d6d8e612cc8b8588d2f81db7cd2accf9ad/pyopenjtalk_plus-0.4.1.post9.tar.gz
   echo "cdcb0746659857554c6dad23956cad77e21f76c9f3dfa000ea2f8d4f0ba11d99  pyopenjtalk_plus-0.4.1.post9.tar.gz" | shasum -a 256 -c
   ```

2. 辞書の 9 ファイルだけを取り出す:

   ```bash
   mkdir -p app/src/main/assets/open_jtalk_dic
   tar -xzf pyopenjtalk_plus-0.4.1.post9.tar.gz --strip-components=3 \
       -C app/src/main/assets/open_jtalk_dic \
       pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary
   ```

3. `aaptOptions { noCompress 'bin', 'dic' }` を `android { }` ブロックに追加 (任意 — 既に圧縮するメリットは薄い)
4. Kotlin:

```kotlin
val dict = OpenJTalkDictionary.fromAssets(context)
val g2p = PiperPlusG2p.create(context, dict)
```

`fromAssets` は `filesDir/open_jtalk_dic/` が空の場合だけ展開を行うので、
2 回目以降の起動はノーオペで済みます。指定した asset path が APK に
存在しない場合もハンドル自体は返すため、`exists()` の結果を確認してください。

---

## 3. パターン B: Play Asset Delivery (install-time pack)

Google Play 配布専用。アプリ APK サイズを抑えつつ install 時に DL を完結
させたい場合に有効。

```kotlin
// AssetPackManager 経由でパック保存先を取得した後、
val packPath = "/data/.../assets/open_jtalk_dic_pack/open_jtalk_dic"
val dict = OpenJTalkDictionary.fromPath(packPath)
val g2p  = PiperPlusG2p.create(context, dict)
```

詳細は Android 公式ドキュメント
[Play Asset Delivery](https://developer.android.com/guide/playcore/asset-delivery)
を参照。

> **F-Droid との両立**: F-Droid フレーバーには PAD が存在しないため、
> `productFlavors` で flavors を分け、F-Droid フレーバーは A または C を選ぶ。

---

## 4. パターン C: 実行時 DL

`DictionaryDownloader.download(context)` は、C++・C#・Rust・npm と同じ
pyopenjtalk-plus 0.4.1.post9 の sdist (PyPI、約 25 MB) を取得します。
これは `suspend` 関数なので coroutine から呼び出します。処理は以下のとおりです:

1. `files.pythonhosted.org` から sdist を `cacheDir` にダウンロード
2. ライブラリに固定した SHA-256 と照合 (NFR-SEC-2)。違えば何も展開しない
3. `pyopenjtalk_plus-0.4.1.post9/pyopenjtalk/dictionary/` の辞書 8 ファイルと
   `COPYING` だけを staging directory に展開し、全部そろってから
   `filesDir/pyopenjtalk_plus-0.4.1.post9/` へ rename
4. [OpenJTalkDictionary] を返す。2 回目以降は、そろった展開先があれば通信しない

```kotlin
lifecycleScope.launch {
    val dict = DictionaryDownloader.download(context) { read, total ->
        // UI 進捗バー更新
    }
    val g2p = PiperPlusG2p.create(context, dict)
}
```

### 自分の Hugging Face repo から取る

`DictionaryDownloader.downloadFromHuggingFace(context, repo = ...)` は、
指定した repo の tar と `.sha256` sidecar を取得します。許可済みの
`https://huggingface.co` または `https://hf-mirror.com` 以外の host を拒否します。
引数の既定値 (`ayousanz/piper-plus-base` の `open_jtalk_dic.tar`) は公開されて
いない (HTTP 404) ため、既定値のままで呼ぶと `download(context)` と同じ
post9 の辞書を取得します (#1083)。repo を指定したときの処理は以下のとおりです:

1. `https://huggingface.co/<repo>/resolve/main/open_jtalk_dic.tar.sha256` から SHA-256 sidecar 取得
2. `https://huggingface.co/<repo>/resolve/main/open_jtalk_dic.tar` を `cacheDir` にダウンロード
3. SHA-256 を検証 (NFR-SEC-2)
4. tar を staging directory に展開し、成功後に `filesDir/open_jtalk_dic/` へ rename
5. [OpenJTalkDictionary] を返す

アーカイブは `char.bin`、`sys.dic`、`unk.dic` などの辞書ファイルを
アーカイブ直下に置く形式が、現在の downloader の戻り値パスと一致します。
tar 内にもう一段 `open_jtalk_dic/` ディレクトリを含めると、返却される
`filesDir/open_jtalk_dic/` の下に二重ディレクトリができるため使用できません。
公開アーカイブを利用する前に、`tar -tf open_jtalk_dic.tar` でこの構造を確認してください。

```kotlin
lifecycleScope.launch {
    val dict = DictionaryDownloader.downloadFromHuggingFace(context, repo = "you/your-dictionary")
    val g2p = PiperPlusG2p.create(context, dict)
}
```

### F-Droid 注意

F-Droid で配布するアプリでこの API を露出する場合、**Anti-Feature**
"Non-Free Network Services" を `metadata/<package>/en-US/short_description.txt`
の Antifeatures フィールドに明記してください。

---

## 5. 辞書を使わない構成 (7 言語のみ)

日本語以外で十分なら辞書ハンドル不要:

```kotlin
val g2p = PiperPlusG2p.create(context)  // dictionary = null
val r = g2p.phonemize("hola mundo", "es")  // OK
```

`g2p.phonemize("こんにちは", "ja")` は OpenJTalk が初期化されていない
ため空または "unknown" 言語の結果を返します (例外ではなく劣化動作)。

---

## 6. チェックサム配布 (自分の HF repo に置く場合)

`downloadFromHuggingFace` で自分の repo から配るときに配置するファイル名:

| ファイル | 内容 |
|---------|-----|
| `open_jtalk_dic.tar` | naist-jdic の辞書ファイルをアーカイブ直下に置いた tar (~102MB) |
| `open_jtalk_dic.tar.sha256` | 1 行の sha256sum 出力形式 (`<sha>  open_jtalk_dic.tar`) |

リリース時は [`tools/build-openjtalk-dict-archive.sh`](../../../tools/build-openjtalk-dict-archive.sh)
で両ファイルを生成し、HF Hub の repo にアップロードします。ただし現行スクリプトは
入力ディレクトリ名を tar の先頭ディレクトリとして保存するため、出力を downloader
へ直接渡す前に `tar -tf` で上記の直下配置を確認してください。先頭ディレクトリを
含む出力は、flat archive に再梱包するか downloader 側の展開先を調整するまで
runtime download 用の成果物として扱わないでください。

```bash
# OpenJTalk 辞書 (naist-jdic) を解凍済みディレクトリから tar + sha256 を作る例
tools/build-openjtalk-dict-archive.sh /data/openjtalk_dic ./dist/open_jtalk_dic
ls dist/open_jtalk_dic/
# open_jtalk_dic.tar  open_jtalk_dic.tar.sha256
```

---

## 7. 関連ドキュメント

- [要件定義書 §6.4 (FR-DICT-*)](../../reference/kotlin-g2p-requirements.md)
- [既存 TTS フル AAR の辞書展開ロジック (`PiperPlus.kt:80-146`)](../../../android/piper-plus/src/main/java/com/piperplus/PiperPlus.kt)
- [`OpenJTalkDictionary` Kotlin source](../../../android/piper-plus-g2p/src/main/java/com/piperplus/g2p/OpenJTalkDictionary.kt)
- [`DictionaryDownloader` Kotlin source](../../../android/piper-plus-g2p/src/main/java/com/piperplus/g2p/DictionaryDownloader.kt)
