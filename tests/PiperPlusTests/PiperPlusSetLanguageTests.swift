// PiperPlusSetLanguageTests.swift — `piperPlusSetLanguage` over
// `piper_plus_set_language` (Issue #1399).
//
// Unlike PiperPlusSmokeTests this loads a model: the repo's
// test/models/multilingual-test-medium.onnx (language_id_map ja/en/zh/es/
// fr/pt), found from `#filePath` like the G2P golden fixtures. Like the
// smoke tests it runs only where a libpiper_plus xcframework with a macOS
// (or simulator) slice is at hand; see that file's header.
//
// The five codes of docs/spec/pt-dialect-contract.toml [language_codes]
// and nil / "" are accepted, and each one makes `piper_plus_phonemize` with
// no language read the BR / EU tokens of tests/fixtures/g2p/
// pt_dialect_parity.json (tʃ / dʒ mapped to their PUA codepoint through
// pua.json); a code the map lacks, and a spelling outside the contract,
// throw PiperPlusError with PIPER_PLUS_ERR_TEXT.

import XCTest
@testable import PiperPlus

final class PiperPlusSetLanguageTests: XCTestCase {
    private static let repoRoot: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // PiperPlusTests
        .deletingLastPathComponent()  // tests
        .deletingLastPathComponent()  // repo root
    private static let model: String = repoRoot
        .appendingPathComponent("test/models/multilingual-test-medium.onnx").path

    private static func json(_ relativePath: String) throws -> [String: Any] {
        let data = try Data(contentsOf: repoRoot.appendingPathComponent(relativePath))
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    /// The fixture's tokens as libpiper_plus prints them: a multi-codepoint
    /// token that pua.json maps (tʃ, dʒ) becomes its PUA codepoint.
    private static func expected(_ tokens: [String]) throws -> [String] {
        let entries = try XCTUnwrap(
            json("src/python/g2p/piper_plus_g2p/data/pua.json")["entries"] as? [[String: Any]])
        var pua: [String: String] = [:]
        for entry in entries {
            guard let token = entry["token"] as? String, let hex = entry["codepoint"] as? String,
                  let value = UInt32(hex.dropFirst(2), radix: 16), let scalar = Unicode.Scalar(value)
            else { continue }
            pua[token] = String(Character(scalar))
        }
        return tokens.map { $0.unicodeScalars.count > 1 ? pua[$0] ?? $0 : $0 }
    }

    /// `piper_plus_phonemize` with no language: the engine's language.
    private func phonemize(_ engine: OpaquePointer, _ text: String) throws -> [String] {
        var result = PiperPlusPhonemeResult()
        let status = text.withCString { piper_plus_phonemize(engine, $0, nil, &result) }
        guard status == PIPER_PLUS_OK, let phonemes = result.phonemes else {
            throw PiperPlusError(lastErrorOf: status)
        }
        return String(cString: phonemes).split(separator: " ").map(String.init)
    }

    private var engine: OpaquePointer?

    override func setUpWithError() throws {
        setenv("PIPER_PLUS_DISABLE_WARMUP", "1", 1)
        var config = PiperPlusConfig()
        let status = Self.model.withCString { path -> PiperPlusStatus in
            config.model_path = path
            return piper_plus_create(&config, &engine)
        }
        XCTAssertEqual(status, PIPER_PLUS_OK, "piper_plus_create(\(Self.model))")
        XCTAssertNotNil(engine)
    }

    override func tearDown() {
        piper_plus_free(engine)
        engine = nil
    }

    func testContractCodesReadTheirDialect() throws {
        let engine = try XCTUnwrap(engine)
        let fixture = try Self.json("tests/fixtures/g2p/pt_dialect_parity.json")
        let cases = try XCTUnwrap(fixture["test_cases"] as? [[String: Any]])
        XCTAssertFalse(cases.isEmpty)
        for (code, dialect) in [("pt", "br"), ("pt-BR", "br"), ("pt-br", "br"), ("pt-PT", "eu"), ("pt-pt", "eu")] {
            try piperPlusSetLanguage(engine, code)
            for c in cases {
                for ex in try XCTUnwrap(c["examples"] as? [[String: Any]]) {
                    let word = try XCTUnwrap(ex["word"] as? String)
                    let want = try Self.expected(try XCTUnwrap(ex[dialect] as? [String]))
                    XCTAssertEqual(try phonemize(engine, word), want, "\(code) (\(dialect)) \(word)")
                }
            }
        }
    }

    func testOtherMapCodesAndClearingAreAccepted() throws {
        let engine = try XCTUnwrap(engine)
        for code in ["ja", "en", "zh", "es", "fr"] as [String?] + [nil, ""] {
            XCTAssertNoThrow(try piperPlusSetLanguage(engine, code), String(describing: code))
        }
    }

    func testCodeOutsideTheMapThrowsTextError() throws {
        let engine = try XCTUnwrap(engine)
        for code in ["xx", "ko", "PT-pt", "pt_PT"] {
            XCTAssertThrowsError(try piperPlusSetLanguage(engine, code), code) { error in
                let failure = error as? PiperPlusError
                XCTAssertEqual(failure?.status, PIPER_PLUS_ERR_TEXT, code)
                XCTAssertTrue(failure?.message.contains(code) ?? false,
                              "\(code): \(failure?.message ?? "no PiperPlusError")")
            }
        }
        // A failed call leaves the engine usable.
        XCTAssertNoThrow(try piperPlusSetLanguage(engine, "pt-PT"))
    }
}
