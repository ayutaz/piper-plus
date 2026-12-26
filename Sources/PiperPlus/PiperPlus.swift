// PiperPlus — Swift Package Manager wrapper module.
//
// This file exists so SwiftPM has a Swift `target` to attach package
// dependencies to. `binaryTarget` cannot declare its own dependencies, so we
// wrap it: `PiperPlusBinary` is the xcframework, `PiperPlus` (this target)
// pulls onnxruntime transitively and re-exports the C API.
//
// Consumer code:
//
//   import PiperPlus
//   let synth = piper_plus_create(...)        // C API from piper_plus.h
//
// The actual API surface lives in `piper_plus.h` inside the xcframework,
// exposed via `module.modulemap`. The `@_exported import` below makes those
// C symbols visible through `PiperPlus` without consumers having to import
// `PiperPlusBinary` directly.
//
// Beside the re-export, this file holds thin Swift wrappers that turn a C
// status into a thrown ``PiperPlusError``:
//
//   try piperPlusSetLanguage(engine, "pt-PT")   // piper_plus_set_language

@_exported import PiperPlusBinary

/// A failed libpiper_plus call: the status it returned and the message
/// `piper_plus_get_last_error()` gave right after it, like the cases of
/// `G2PError` in PiperPlusG2P carry what is needed to see what failed.
public struct PiperPlusError: Error, Equatable, CustomStringConvertible {
    /// The status the call returned (never `PIPER_PLUS_OK`).
    public let status: PiperPlusStatus
    /// The thread's last error message, or "" when there was none.
    public let message: String

    public init(status: PiperPlusStatus, message: String) {
        self.status = status
        self.message = message
    }

    /// `status` with the calling thread's `piper_plus_get_last_error()`,
    /// copied before the next libpiper_plus call replaces it.
    init(lastErrorOf status: PiperPlusStatus) {
        self.init(status: status, message: piper_plus_get_last_error().map { String(cString: $0) } ?? "")
    }

    public var description: String {
        "libpiper_plus returned status \(status.rawValue): \(message)"
    }
}

/// Set the language of later syntheses on `engine`
/// (`piper_plus_set_language`): the language id and, for Portuguese, the
/// dialect. `pt` / `pt-BR` / `pt-br` read Brazilian and `pt-PT` / `pt-pt`
/// European Portuguese, all with the model's id for "pt"
/// (docs/spec/pt-dialect-contract.toml [language_codes]).
///
/// - Parameters:
///   - engine: a handle from `piper_plus_create`.
///   - language: the language code. `nil` or `""` clears it (automatic
///     detection again).
/// - Throws: ``PiperPlusError`` with the status of the C call: a code the
///   model's `language_id_map` lacks gives `PIPER_PLUS_ERR_TEXT`.
public func piperPlusSetLanguage(_ engine: OpaquePointer, _ language: String?) throws {
    let status: PiperPlusStatus
    if let language {
        status = language.withCString { piper_plus_set_language(engine, $0) }
    } else {
        status = piper_plus_set_language(engine, nil)
    }
    guard status == PIPER_PLUS_OK else {
        throw PiperPlusError(lastErrorOf: status)
    }
}
