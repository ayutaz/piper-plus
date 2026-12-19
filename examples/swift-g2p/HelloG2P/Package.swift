// swift-tools-version: 6.0
//
// HelloG2P — minimal CLI demo for PiperPlusG2P (Issue #387).
//
// This is a standalone Swift Package that depends on the published
// piper-plus release (`from: "2.0.1"`). To run it locally:
//
//   cd examples/swift-g2p/HelloG2P
//   swift run HelloG2P
//
// Pre-release / in-tree development: comment out the URL-based dependency
// below and uncomment the `path:` form. SwiftPM will then resolve against
// the in-tree Package.swift at the piper-plus repo root, which works even
// when a future release has not been tagged yet (you must build the xcframework
// locally first — see examples/swift-g2p/README.md § Local Development).

import PackageDescription

let package = Package(
    name: "HelloG2P",
    // macOS-only: the executable target needs a host runtime, and iOS
    // executables can't be `swift run`. PiperPlusG2P itself supports both
    // iOS and macOS (the published v2.0.1 xcframework ships all three slices) —
    // see docs/guides/platform/swift-g2p-integration.md for iOS app integration.
    platforms: [.macOS(.v13)],
    dependencies: [
        // Tag-based dependency. Replace with the local `path:` form below
        // for pre-release testing.
        .package(url: "https://github.com/ayutaz/piper-plus", from: "2.0.1"),
        // .package(name: "piper-plus", path: "../../.."),
    ],
    targets: [
        .executableTarget(
            name: "HelloG2P",
            dependencies: [
                .product(name: "PiperPlusG2P", package: "piper-plus"),
            ]
        ),
    ],
    // Tools version 6.0 is the Swift of Xcode 16.0, the oldest Xcode CI
    // tests (swift-g2p-ci.yml, #1107). The language mode stays Swift 5.
    swiftLanguageModes: [.v5]
)
