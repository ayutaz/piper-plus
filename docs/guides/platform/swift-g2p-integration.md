# Swift G2P Integration Guide

> **Status:** Implemented and published (current release v2.0.2) — Swift wrapper, FFI, CI, and Apple xcframework pipeline are available through the public SPM tag and GitHub Release assets.
> **Spec:** [docs/reference/swift-g2p.md](../../reference/swift-g2p.md)
> **対象バージョン:** v2.0.2+
> **動作確認サンプル:** [`examples/swift-g2p/HelloG2P/`](../../../examples/swift-g2p/HelloG2P/) (CLI demo, macOS)

iOS / Swift プロジェクトから piper-plus の **G2P (Grapheme-to-Phoneme) を単独で利用する**ための統合ガイド。
合成エンジン (`PiperPlus`) と独立した Swift Package product `PiperPlusG2P` を提供する。

> **合成エンジンと組み合わせて TTS をフルパイプラインで使いたい場合は** → [iOS Integration Guide (合成エンジン)](./ios-integration.md) を参照。本ガイドは **G2P のみ** が必要な consumer 向け。

---

## When to use `PiperPlusG2P`

| Your situation | Use |
|----------------|-----|
| ONNX 合成までフルで使う | `PiperPlus` (合成 + 内部 G2P + ORT) — [iOS Integration Guide](./ios-integration.md) |
| **テキスト → IPA トークンのみ必要** | **`PiperPlusG2P`** (本ガイド) |
| AVSpeechSynthesizer / 別 TTS の前処理に発音記号がほしい | `PiperPlusG2P` |
| 単語にフリガナ・発音記号を付与したい | `PiperPlusG2P` |
| 多言語ローカライズのオフライン補助ツール | `PiperPlusG2P` |

`PiperPlusG2P` は **ONNX Runtime に依存しない** ため、Embed & Sign 不要、バイナリサイズも軽量 (142.6 MiB (v2.0.2: 149,573,742 bytes) zip)。

---

## Prerequisites

| Requirement | Version |
|-------------|---------|
| Xcode | 16+ (CI は Xcode 16.0・16.4・26.3 で build・test) |
| iOS Deployment Target | 15.0+ |
| Swift | 6.0+ (`swift-tools-version: 6.0`。package 自体は Swift 5 の language mode で build) |
| Bitcode | Disabled (deprecated since Xcode 14) |

> **Xcode 15 では SwiftPM で解決できなくなります。** 次のリリースから、`Package.swift` は `swift-tools-version: 6.0` (Xcode 16.0 の Swift) を宣言します。GitHub が macos-14 runner (Xcode 15.x) を 2026-11-02 に廃止し、Xcode 15 を CI で確かめられなくなったため、確かめられる最も古い Xcode 16.0 に下限を合わせました (#1107)。Xcode 15 のままの場合は、v2.1.0 までの tag に固定してください。

---

## Supported Languages

| Language | Code | 実装 | 辞書同梱 | バイナリ寄与 (※) |
|----------|------|------|---------|----------------|
| 日本語 | `ja` | jpreprocess (Rust port of OpenJTalk) | NAIST-JDIC 埋込 | ~20 MB |
| 英語 | `en` | g2p 規則 + CMU 辞書 | あり | ~3.7 MB |
| 中国語 (Mandarin) | `zh` | pypinyin 互換 | pypinyin (CLDR + Han) 由来 JSON 埋込 | ~2.6 MB |
| 韓国語 | `ko` | Hangul 分解規則 | なし (規則ベース) | <0.1 MB |
| スペイン語 | `es` | 規則ベース | なし | <0.1 MB |
| フランス語 | `fr` | 規則ベース | なし | <0.1 MB |
| ポルトガル語 | `pt` | 規則ベース | なし | <0.1 MB |
| ポルトガル語 (欧州) | `pt-PT` (`.europeanPortuguese`) | 規則ベース (BR の規則 + EU の後処理) | なし | `pt` と共有 |
| スウェーデン語 | `sv` | 規則ベース | なし | <0.1 MB |

> ※ **「バイナリ寄与」は埋込辞書ファイルの非圧縮サイズ。** xcframework に最終的に追加されるサイズは debuginfo / 圧縮で前後します。現行の確認範囲は次の通り:
>
> - **xcframework.zip ダウンロードサイズ**: 142.6 MiB (v2.0.2: 149,573,742 bytes) (圧縮後、SwiftPM が GitHub から取得する物理サイズ)
> - **app への増分 / strip 後の slice サイズ**: 現行 v2.0.2 は未測定。ZIP 全体のサイズからインストール後容量や App Clip の適合性を判断しないでください。

> 配布される xcframework はデフォルトで **全 8 言語有効**。consumer 側で言語の選択無効化はできない (Cargo features がビルド時に固定化されるため)。
> **学習済み TTS モデルは現状 6 言語 (ja/en/zh/es/fr/pt) のみ** — Swift G2P で `ko` / `sv` の音素列を取得しても、それを ONNX 合成エンジンに食わせるための学習済みモデルが piper-plus 配布物に存在しない点に注意 (`docs/migration/v1.11-to-v1.12.md` の言語表参照)。サイズ制約のあるアプリ向け lite slice の提供は将来検討中 ([spec §6.4](../../reference/swift-g2p.md#64-lite-slice-ja-除外--言語選択ビルド))。

---

## Step 1: Add `PiperPlusG2P` to your Package.swift

```swift
// Package.swift
// swift-tools-version: 5.9

import PackageDescription

let package = Package(
    name: "MyApp",
    platforms: [.iOS(.v15)],
    dependencies: [
        .package(url: "https://github.com/ayutaz/piper-plus", from: "2.0.2"),
    ],
    targets: [
        .target(
            name: "MyApp",
            dependencies: [
                .product(name: "PiperPlusG2P", package: "piper-plus"),
            ]
        ),
    ]
)
```

> SwiftPM が `binaryTarget(url:, checksum:)` から `libpiper_plus_g2p-apple-v${VERSION}.xcframework.zip` を取得する。初回 resolve 時にダウンロード 142.6 MiB (v2.0.2: 149,573,742 bytes)。

### Xcode プロジェクトの場合 (Package.swift を使わない)

1. **GitHub Releases** から `libpiper_plus_g2p-apple-v${VERSION}.xcframework.zip` をダウンロード

   ```bash
   gh release download v2.0.2 -p 'libpiper_plus_g2p-apple-v*.xcframework.zip' --repo ayutaz/piper-plus
   unzip libpiper_plus_g2p-apple-v*.xcframework.zip
   ```

2. **Project Navigator** に `piper_plus_g2p.xcframework` をドラッグ
3. **Targets** → **General** → **Frameworks, Libraries, and Embedded Content** で **"Do Not Embed"** (static archive)
4. Swift から `import PiperPlusG2PBinary` で C API を直接利用するか、`Sources/PiperPlusG2P/*.swift` を手動コピーして `import PiperPlusG2P` を使う

---

## Step 2: Use from Swift

### 基本: 単一言語

```swift
import PiperPlusG2P

let phonemizer = try Phonemizer(languages: [.english])
let result = try phonemizer.phonemize("Hello, world!", language: .english)
print(result.tokens)
// → ["h", "ə", "ˈl", "oʊ", " ", "ˈw", "ɝː", "l", "d", "!"]
```

### 多言語

```swift
import PiperPlusG2P

let phonemizer = try Phonemizer(languages: [.japanese, .english, .chinese])

let ja = try phonemizer.phonemize("こんにちは", language: .japanese)
let en = try phonemizer.phonemize("Hello",   language: .english)
let zh = try phonemizer.phonemize("你好",     language: .chinese)

print(ja.tokens, en.tokens, zh.tokens)
```

### 言語コードの文字列から Language を作る

利用者が入力したコードや設定ファイルの値から `Language` を作るときは、`Language(code:)` を使います。ポルトガル語の 5 つのコードを受けます (`pt` / `pt-BR` / `pt-br` はブラジル、`pt-PT` / `pt-pt` は欧州。[`docs/spec/pt-dialect-contract.toml`](../../spec/pt-dialect-contract.toml) の `[language_codes]`)。ほかの言語は自分のコード (`ja` など) だけを受け、知らないコード・`""`・`ja-en` のような組み合わせは `nil` を返します。`Language(rawValue:)` は 1 つの case に 1 つのコード (`pt` と `pt-PT`) のままです。

```swift
import PiperPlusG2P

let phonemizer = try Phonemizer()
guard let language = Language(code: "pt-pt") else {  // → .europeanPortuguese
    fatalError("unknown language code")
}
let result = try phonemizer.phonemize("noite", language: language)
```

### 全言語デフォルトで初期化

```swift
let phonemizer = try Phonemizer()  // languages: Language.allCases (全 8 言語、ポルトガル語は BR と EU の 2 方言)
print(phonemizer.availableLanguages)
// → [.japanese, .english, .chinese, .korean, .spanish, .french, .portuguese, .europeanPortuguese, .swedish]
```

### エラーハンドリング

```swift
import PiperPlusG2P

do {
    let phonemizer = try Phonemizer(languages: [.english])
    let result = try phonemizer.phonemize("Hello", language: .japanese) // 未登録
    _ = result
} catch G2PError.phonemizeReturnedNull(let language) {
    // どの言語の呼び出しが NULL を返したか診断情報として受け取れる。
    // 多言語アプリでは call site を辿らずに失敗箇所を特定できる。
    print("Phonemize NULL for language=\(language.rawValue) — registered? input valid?")
} catch G2PError.initializationFailed(let requested) {
    // init で渡した言語リストが診断情報に入る。
    print("Init failed for requested=\(requested.map(\.rawValue))")
} catch G2PError.invalidUTF8 {
    print("FFI returned a non-UTF-8 byte sequence (should not happen)")
} catch G2PError.decodeFailed(let detail) {
    print("JSON decode failed: \(detail)")
} catch {
    print("Other error: \(error)")
}
```

> `G2PError` は 4 ケース:
>
> - `initializationFailed(requestedLanguages: [Language])` — `Phonemizer.init` の語リストを保持
> - `phonemizeReturnedNull(language: Language)` — どの言語呼び出しで NULL が返ったか
> - `invalidUTF8`
> - `decodeFailed(String)`
>
> 詳細は [`Sources/PiperPlusG2P/G2PError.swift`](../../../Sources/PiperPlusG2P/G2PError.swift)。

### SwiftUI から

```swift
import SwiftUI
import PiperPlusG2P

struct PhonemeView: View {
    @State private var input = "Hello"
    @State private var phonemes: [String] = []
    private let phonemizer = try? Phonemizer(languages: [.english])

    var body: some View {
        VStack {
            TextField("Text", text: $input)
            Button("Phonemize") {
                phonemes = (try? phonemizer?.phonemize(input, language: .english).tokens) ?? []
            }
            Text(phonemes.joined(separator: " "))
        }
    }
}
```

---

## Time-To-Hello-World Target

| Stage | Target | Action |
|-------|--------|--------|
| 0:00–0:02 | 2 min | このガイドを読む、`PiperPlusG2P` を選ぶ |
| 0:02–0:05 | 3 min | `Package.swift` に dependency 追加、`swift package resolve` |
| 0:05–0:10 | 5 min | `Phonemizer` 初期化、最初の `phonemize` を呼んで Console 出力確認 |

---

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `swift package resolve` で checksum mismatch | `Package.swift` の checksum が tag commit と不一致 | リポジトリの該当タグを check out するか、`Package.swift` を最新タグに合わせる |
| `import PiperPlusG2P` が見つからない | `dependencies` に product を追加し忘れ | `.product(name: "PiperPlusG2P", package: "piper-plus")` を targets の dependencies に追加 |
| `Phonemizer(languages:)` が `initializationFailed` を投げる | 内部で全言語の registration が失敗 (極稀) | デバッグ用に `languages: [.english]` のみで試して subset を絞る |
| `phonemize(_:language:)` が `phonemizeReturnedNull` を投げる | `Phonemizer` 初期化時に渡していない言語を呼んだ、または入力が phonemizer で解釈できない | `init(languages:)` の配列に対象言語を含める。空文字 / 制御文字のみの入力なら正常に空配列を返すため無視してよい |
| `phonemize(_:language:)` が `decodeFailed` を投げる | Rust 側の JSON envelope が想定外 (基本的に発生しない) | piper-plus crate と xcframework のバージョンを揃える |
| 中国語の結果が空 | `ChinesePhonemizer` の埋込辞書が読めていない | xcframework のバージョン確認。v2.0.2+ を使用 (公開リリースでは v2.0.0 から同梱) |
| 日本語の結果が文字化け | iOS 側で SourceFile encoding が UTF-8 でない | Xcode → File Inspector → Text Encoding を `Unicode (UTF-8)` に |
| `_piper_plus_g2p_*` undefined symbol (link time) | xcframework が target に追加されていない | Step 1 を確認。手動追加の場合は **Frameworks, Libraries** で **Do Not Embed** で **Linked** になっているか |
| Build OK on simulator, crash on device | 単一 slice のみ取得 (古い tar.gz など) | v2.0.2+ の xcframework.zip を使用 (両 slice 同梱) |

---

## App Store Submission Checklist

`PiperPlusG2P` は **Required Reason API を直接呼んでいない** ため、本ライブラリ起因で Privacy Manifest 追加項目はない。

ただし合成側 (`PiperPlus`) と併用する場合は [iOS Integration Guide § App Store Submission](./ios-integration.md#app-store-submission-checklist) を参照。

### `Info.plist`

```xml
<key>ITSAppUsesNonExemptEncryption</key>
<false/>
```

`PiperPlusG2P` は暗号化を使用しない (内部辞書は plaintext)。

---

## Compatibility Status

| Item | Status | Notes |
|------|--------|-------|
| iOS device + simulator | ✓ | `ios-arm64` + `ios-arm64_x86_64-simulator` |
| **macOS (arm64 + x86_64)** | **✓ (公開リリースでは v2.0.0 から)** | `macos-arm64_x86_64` slice 同梱。`swift run` / macOS CLI からの利用を想定 |
| Swift `import PiperPlusG2P` | ✓ | `module.modulemap` 同梱、iOS / macOS 共通 |
| visionOS / Mac Catalyst | ✗ | 別 slice として将来追加予定 ([spec §6.1](../../reference/swift-g2p.md#61-visionos--mac-catalyst-slice)) |
| App Extension / App Clip | ⚠ | サイズ次第で可能 (5 言語規則ベースのみなら ~2 MB)、JA/ZH 含めると 10MB を超え App Clip 不可 |
| Privacy Manifest | ✓ (informational) | xcframework root に空の `PrivacyInfo.xcprivacy` を同梱 (Required Reason API 利用なし) |
| iOS 14 以下 / macOS 12 以下 | ✗ | iOS 15+ / macOS 13+ のみ (`Package.swift` の platforms 制約) |

> **xcframework artifact 名:** macOS slice 追加に伴い、開発中に `libpiper_plus_g2p-ios-v${VERSION}.xcframework.zip` から `libpiper_plus_g2p-apple-v${VERSION}.xcframework.zip` に rename した。`Package.swift` の `binaryTarget(url:)` も新名に更新済み。公開リリースは v2.0.0 が最初で、`-apple-` 名だけを配布している (v1.13.0 には G2P xcframework がなく、`-ios-` 名の G2P xcframework は公開リリースに存在しない)。

---

## License Notes

`PiperPlusG2P` は MIT License で配布される。ただし内蔵辞書のライセンスに注意:

| 言語 | 辞書 | ライセンス | 同梱形態 |
|------|------|-----------|---------|
| 日本語 | NAIST-JDIC (jpreprocess 経由) | BSD-3-Clause ([NAIST-JDIC mirror](https://github.com/jpreprocess/naist-jdic)) | バイナリ埋込 (consumer の app に複製される) |
| 中国語 | pypinyin (Unicode CLDR + Han database 由来) | MIT ([pypinyin](https://github.com/mozillazg/python-pinyin)) | バイナリ埋込 |
| 英語 | CMU Pronouncing Dictionary v0.7b | BSD-style ([CMU](http://www.speech.cs.cmu.edu/cgi-bin/cmudict)) | バイナリ埋込 |
| 他 | (規則ベースのみ、辞書なし) | — | — |

詳細とライセンス全文: [src/rust/piper-plus-g2p/THIRD_PARTY_LICENSES.md](../../../src/rust/piper-plus-g2p/THIRD_PARTY_LICENSES.md)

> **App Store 配布時の注意**: アプリの License/About 画面に上記ライセンス表記を含めること推奨。CMU dict は再配布時に "This product includes data from the Carnegie Mellon Pronouncing Dictionary" 旨の acknowledgment が必要 (BSD-style 5 条件目)。pypinyin と NAIST-JDIC は Permissive ライセンスで attribution のみ要求。**copyleft / share-alike なライセンスは含まれない**ため、アプリ全体のライセンス選択への伝播はない。

---

## Further Reading

- [HelloG2P CLI sample](../../../examples/swift-g2p/HelloG2P/) — `swift run HelloG2P` で 8 言語の動作確認ができる最小プロジェクト
- [Swift G2P Specification](../../reference/swift-g2p.md) — design rationale, alternatives, risks
- [iOS Integration Guide (合成エンジン)](./ios-integration.md) — フル TTS が必要な場合
- [piper-plus-g2p crate (Rust)](../../../src/rust/piper-plus-g2p/) — 同じロジックの Rust API ドキュメント
- [Issue #387](https://github.com/ayutaz/piper-plus/issues/387) — 機能リクエスト tracker

> v2.0.2 のサイズは Release API の ZIP metadata（全 slice 合計）。アプリ組み込み後の増分・strip 後サイズは未測定です。
