# iOS Shared Library Distribution Specification

> **Version:** 1.1
> **Status:** Implemented; v1.13.0 migration history, current consumer baseline v2.0.2 ([PR #381](https://github.com/ayutaz/piper-plus/pull/381))
> **対象 Issue:** [#377](https://github.com/ayutaz/piper-plus/issues/377)
> **対象ファイル:** `.github/workflows/release-shared-lib.yml`, `cmake/ios.toolchain.cmake`, `cmake/PiperPlusShared.cmake`, `cmake/PrivacyInfo.xcprivacy`, `Package.swift`

---

## 概要

本仕様は piper-plus の **iOS 向け shared library 配布** の取得経路と配布形式を定義する。
v1.11.0 〜 v1.12.0 で iOS ビルドが継続失敗していた問題 (Issue #377) の根本対応として、
ハイブリッド方針 (Microsoft 公式 CDN + xcframework 化) を採用する。

---

## 1. 背景: 問題の階層構造

| 層 | 問題 | v1.12.0 時点の現象 |
|----|------|---------------------|
| 表層 | `Build iOS arm64` ジョブが Download ステップで失敗 | `unzip: cannot find zipfile directory` (取得が空ファイル) |
| 中層 | ONNX Runtime の GitHub Releases から iOS xcframework が削除 | Microsoft が CocoaPods/SPM/CDN 配布に一本化 |
| **根本** | **配布物 `.a` (static archive) が iOS 利用シナリオと不整合** | **Dart FFI / Godot / Swift は `.framework` か `.xcframework` を要求 — 実質誰も使えない** |

Issue #377 は表層の問題を指摘しているが、修正しても利用者が使えなければ意味がない。
本仕様は中層と根本の両方を同時に解決する。

### 失敗ジョブの巻き添え影響

`release-shared-lib.yml` の `release` ジョブは
`needs: [build-shared, build-ios, build-android]` で iOS に依存しているため、
**iOS の失敗で Linux/Windows/macOS/Android shared-lib も含む全 OS の成果物が
GitHub Releases に上がっていない**。これが本対応の最大の優先度根拠。

---

## 2. 採用方針: Plan A (CDN + xcframework 化)

### 2.1 ORT 取得経路

公式 Microsoft.ML.OnnxRuntime NuGet パッケージから iOS xcframework payload を取得する:

```text
https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNXRUNTIME_VERSION}/microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg
```

- **正当性:** NuGet は Microsoft の公式配布元であり、パッケージ内の
  `runtimes/ios/native/onnxruntime.xcframework.zip` を SHA-256 検証できる。
- **検証 (2026-05-04):** 1.17.0 / 1.20.0 / 1.22.0 とも HTTP 200 OK (40〜49 MB)。
- **sha256 (1.17.0):** `1623e1150507d9e50554e3d3e5cf9abf75e1bfd8324b74a602acfe45343db871` (40,771,813 bytes、参考)
- **sha256 (1.20.0、現用):** `50891a8aadd17d4811acb05ed151ba6c394129bb3ab14e843b0fc83a48d450ff` (44,218,716 bytes、検証 2026-05-09、Issue #383 follow-up で 1.17.0 から昇格)
- **Zip 構造:**

  ```text
  onnxruntime.xcframework/
  ├── Info.plist
  ├── ios-arm64/
  │   └── onnxruntime.framework/
  │       ├── onnxruntime              ← Mach-O dynamic library (device, 拡張子なし, ~31MB)
  │       ├── Headers/
  │       │   ├── onnxruntime_c_api.h
  │       │   ├── onnxruntime_cxx_api.h     ← C++ API 同梱
  │       │   ├── onnxruntime_cxx_inline.h
  │       │   ├── coreml_provider_factory.h
  │       │   ├── cpu_provider_factory.h
  │       │   ├── onnxruntime_float16.h
  │       │   ├── onnxruntime_run_options_config_keys.h
  │       │   └── onnxruntime_session_options_config_keys.h
  │       └── Info.plist
  ├── ios-arm64_x86_64-simulator/
  │   └── onnxruntime.framework/
  │       ├── onnxruntime              ← Mach-O dynamic library (simulator universal, ~67MB)
  │       ├── Headers/                  ← (同上)
  │       └── Info.plist
  └── macos-arm64_x86_64/
      └── onnxruntime.framework/
          ├── onnxruntime              ← Mach-O dynamic library (macOS universal, ~69MB)
          ├── Headers/                  ← (同上)
          └── Info.plist
  ```

> **⚠️ 重要 (2026-05-04 発覚):** 旧 GitHub Releases zip は `ios-arm64/onnxruntime.a`
> (static archive) を出力していたが、**現行 CDN zip は `.framework` バンドル形式の
> Mach-O dynamic library のみを提供**する。`.a` static archive は同梱されない。
> したがって:
>
> - 旧来の `.a` を CMake で static link する CI ロジックは流用不可、`.framework`
>   ベースに書き直す必要がある
> - iOS では dylib 単体配布は App Store が拒否するため、消費者側で
>   `Embed & Sign Frameworks` への追加が必須 (`docs/guides/platform/ios-integration.md` で明記)
> - 純粋 static archive が必要な場合は ORT ソースビルドに切替 (将来検討)

### 2.2 piper-plus 配布形式

**xcframework として配布**する。slice 構成:

| Slice | アーキテクチャ | 用途 |
|-------|--------------|------|
| `ios-arm64` | arm64 (device) | 実機 (iPhone/iPad) |
| `ios-arm64_x86_64-simulator` | arm64 + x86_64 (universal) | シミュレータ (Apple Silicon Mac / Intel Mac) |

**最終 artifact:** `libpiper_plus-ios-v${VERSION}.xcframework.zip`

### 2.3 互換性維持

v1.11.0 / v1.12.0 で iOS shared-lib artifact は実際には Releases に上がっていなかった
(`build-ios` ジョブの継続失敗により release ジョブが巻き添え停止)。よって厳密な意味の
「旧形式 `.a` の既存利用者」は観測されておらず、後方互換の対象は存在しない。

`libpiper_plus-ios-arm64-${VERSION}.tar.gz` は v1.13.0 移行期から残る deprecated
互換 artifact であり、現行の v2.0.2 release にも
`libpiper_plus-ios-arm64-v2.0.2.tar.gz` として公開されている。新規 consumer の
推奨経路は引き続き xcframework の zip である。
現在の Swift Package consumer は v2.0.2 の
`libpiper_plus-ios-v2.0.2.xcframework.zip` を参照する。旧命名の互換性を必要とする
consumer は、利用するリリースの資産一覧を確認すること。

---

## 3. 実装スコープ

### 3.1 `.github/workflows/release-shared-lib.yml`

`build-ios` ジョブを以下に再構成:

```yaml
build-ios:
  name: Build iOS xcframework
  runs-on: macos-15
  strategy:
    fail-fast: false
    matrix:
      include:
        - slice: ios-arm64
          osx_archs: arm64
          sdk: iphoneos
        - slice: ios-arm64_x86_64-simulator
          osx_archs: "arm64;x86_64"
          sdk: iphonesimulator
  steps:
    - uses: actions/checkout@v6
    - name: Download ONNX Runtime (CDN)
      run: |
        curl -L --fail \
          -o ort.zip \
          "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNXRUNTIME_VERSION}/microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg"
        unzip -q ort.zip -d ort
        # slice に対応する onnxruntime.framework + Headers を抽出
    - name: Configure CMake (per slice)
    - name: Build (per slice)
    - name: Upload slice artifact

assemble-xcframework:
  needs: build-ios
  runs-on: macos-15
  steps:
    - name: Download all slice artifacts
    - name: xcodebuild -create-xcframework
      run: |
        xcodebuild -create-xcframework \
          -library ios-arm64/libpiper_plus.a -headers include \
          -library ios-arm64_x86_64-simulator/libpiper_plus.a -headers include \
          -output piper_plus.xcframework
    - name: Package + upload
```

### 3.2 `cmake/ios.toolchain.cmake`

- 既存の device-only 設定をパラメータ化し、`CMAKE_OSX_SYSROOT` (iphoneos / iphonesimulator) と `CMAKE_OSX_ARCHITECTURES` の組合せに対応させる。
- bitcode は無効 (Xcode 14+ で deprecated)。

### 3.3 `cmake/PiperPlusShared.cmake`

iOS 分岐は既に static lib 出力に切り替わっているため大きな変更不要。simulator slice もまったく同じビルドフローで動く想定。

iOS 分岐は `CMAKE_BINARY_DIR` に次の `module.modulemap` を書き、`assemble-xcframework` job が各 slice の `Headers/` に置く。

```text
module PiperPlusBinary {
  umbrella header "piper_plus.h"
  export *
  module * { export * }
}
```

module 名は `Package.swift` の `binaryTarget` 名 (`PiperPlusBinary`) と同じにする。SPM の wrapper target `PiperPlus` が `@_exported import PiperPlusBinary` で C API を再公開するため、consumer は `import PiperPlus` と書く。drag-and-drop で xcframework を直接リンクする場合は `import PiperPlusBinary` と書く。G2P の xcframework (`module PiperPlusG2PBinary`、[swift-g2p.md §3.6](swift-g2p.md)) と同じ形である。v2.1.0 までの xcframework は `module PiperPlus` を宣言していたため、SPM の `PiperPlus` product は `no such module 'PiperPlusBinary'` でビルドできなかった。3 か所の一致は `tests/scripts/test_swift_binary_module_name.py` が確かめる。

### 3.4 `examples/dart/README.md`

iOS 統合手順を xcframework ベースに更新:

```bash
# Dart FFI / Flutter から使う場合
unzip libpiper_plus-ios-*.xcframework.zip
# ios/Runner.xcodeproj に piper_plus.xcframework を追加
```

### 3.5 `docs/reference/ort-versions.md`

iOS 行を更新:

```markdown
| iOS | 1.20.0 | xcframework (official Microsoft.ML.OnnxRuntime NuGet package) |
```

---

## 4. 採用しなかった案

| 案 | 概要 | 不採用理由 |
|----|------|----------|
| **CocoaPods 経由** (Issue 推奨) | `pod install` で xcframework を抽出 | CDN 直接取得で同じ zip が得られるため Podfile/`pod install` のオーバーヘッドが不要 |
| **SPM 経由** | `xcodebuild -resolvePackageDependencies` | SPM 自体が CDN の同じ zip を `binaryTarget` で取得するだけ。スタブ Package.swift を作る手間が無駄 |
| **ORT ソースビルド** | `build_apple_framework.py` 実行 | 30〜45 分の初回ビルド、Xcode/protobuf/abseil 互換性管理の負荷が過大。将来 Microsoft が CDN を壊した場合の fallback として温存 |
| **コミュニティミラー** (csukuangfj/onnxruntime-libs) | sherpa-onnx 採用例あり | 第三者リポジトリへの依存。CDN 失効時の fallback として温存 |
| **iOS skip** | `build-ios` ジョブを `if: false` | 利用者がいる可能性を考慮し、また xcframework 化で実用形態を整えれば需要は喚起できる |
| **VOICEVOX 方式** (別 repo で ORT 配布) | `ayousanz/onnxruntime-ios-builder` 新設 | プロジェクト規模に対して過剰、運用負荷 2 重 |

---

## 5. リスクと対応

| リスク | 確度 | 対応 |
|--------|------|------|
| Microsoft CDN URL の変更/失効 | 低 (CocoaPods/SPM 共有のため不変条件強) | csukuangfj/onnxruntime-libs ミラーへの fallback を追加 (`\|\|` で連鎖) |
| 特定パッチバージョンが CDN に未公開 (例: 1.20.1) | 中 | メジャー・マイナーで version pin、欠番回避は `ort-versions.md` で管理 |
| xcframework slice path の変更 | 低 | `find -name "onnxruntime.xcframework" -type d` で動的解決 (既存ロジック流用) |
| Xcode メジャーバージョン更新による破壊変更 | 中 | runner image を `macos-15` に、Xcode を `xcode-select` で 16.4 に固定 (`release-shared-lib.yml` の `XCODE_VERSION`、#1107)。image の既定の Xcode が変わっても build は変わらない。必要時のみ更新。次の昇格候補は `macos-26` (Xcode 26.x、iOS 26 SDK) |
| ORT 1.20.0 が将来 CDN から外れる | 低〜中 | アーカイブミラー (csukuangfj) または社内 GitHub Release ミラーへ事前バックアップ |

---

## 6. 移行可能性

Plan A の xcframework ビルドロジック (`xcodebuild -create-xcframework`) は ORT 取得経路と独立している。将来の選択肢:

- **取得経路の差し替え**: CDN → コミュニティミラー → ソースビルド (本仕様の `build-ios` の Download ステップだけを変更)
- **配布形態の拡張**: xcframework に加えて Swift Package Manager リポジトリ (`ayousanz/piper-plus-swift-package-manager`) を併設し `binaryTarget(url:)` で xcframework.zip を参照させる (別 issue で管理)

---

## 7. 関連リンク

- Issue #377: <https://github.com/ayutaz/piper-plus/issues/377>
- Failed v1.12.0 run: <https://github.com/ayutaz/piper-plus/actions/runs/25304553360>
- ONNX Runtime iOS Build Docs: <https://onnxruntime.ai/docs/build/ios.html>
- ONNX Runtime installation docs: <https://onnxruntime.ai/docs/install/>
- 業界事例 (sherpa-onnx): <https://github.com/k2-fsa/sherpa-onnx/blob/master/.github/workflows/build-xcframework.yaml>
- 業界事例 (whisper.cpp): <https://github.com/ggml-org/whisper.cpp/blob/master/build-xcframework.sh>
- 業界事例 (VOICEVOX/onnxruntime-builder): <https://github.com/VOICEVOX/onnxruntime-builder/releases>
- ONNX Runtime iOS build docs: <https://onnxruntime.ai/docs/build/ios.html>

---

## Updating

本仕様変更時:

1. **ORT バージョンを上げる場合:** `release-shared-lib.yml` の `env.ONNXRUNTIME_VERSION` と本書 §2.1 の検証日を更新。
2. **xcframework slice を追加する場合** (例: visionOS): §2.2 のテーブルと `release-shared-lib.yml` の matrix に追加。
3. **取得経路を変更する場合:** §2.1 と §5 を更新し、 `docs/reference/ort-versions.md` も同期。
