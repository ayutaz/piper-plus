// EnglishNormalizeTests.swift — English text normalization (#1096).
//
// Cases: tests/fixtures/g2p/english_normalize_cases.json, generated from
// g2p_en by scripts/build_english_normalize_fixture.py. The Swift API does
// not expose the normalizer, so each `numbers` case checks that phonemizing
// the input reads the same phonemes as phonemizing the normalizer's output.
//
// Stress marks are left out of the comparison: the English phonemizer (the
// Python one too) takes stress from the part of speech of the words before
// the numbers are expanded, so "I have $250 in my pocket." stresses "my"
// while the spelled-out sentence stresses "two". The `tokens` cases are not
// read here: they are lowercased, and the phonemizer reads "iPhone" and
// "iphone" differently on purpose.

import XCTest
@testable import PiperPlusG2P

final class EnglishNormalizeTests: XCTestCase {
    private static let stressMarks: Set<String> = ["ˈ", "ˌ"]

    private static func phonemes(_ phonemizer: Phonemizer, _ text: String) throws -> [String] {
        try phonemizer.phonemize(text, language: .english).tokens.filter { !stressMarks.contains($0) }
    }

    func testNumbersReadAsTheirWords() throws {
        let fixture = try GoldenFixtures.json("tests/fixtures/g2p/english_normalize_cases.json")
        XCTAssertEqual(fixture["schema_version"] as? Int, 1)
        let numbers = fixture["numbers"] as? [[String: Any]] ?? []
        XCTAssertFalse(numbers.isEmpty)
        let phonemizer = try Phonemizer(languages: [.english])
        for entry in numbers {
            let input = try XCTUnwrap(entry["input"] as? String)
            let output = try XCTUnwrap(entry["output"] as? String)
            XCTAssertEqual(
                try Self.phonemes(phonemizer, input),
                try Self.phonemes(phonemizer, output),
                "\(input) is not read as \(output)"
            )
        }
    }
}
