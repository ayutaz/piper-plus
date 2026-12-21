// SwedishLidMatrixTests.swift — shared Swedish per-word LID matrix (#539, #1096).
//
// Cases: tests/fixtures/g2p/swedish_lid_matrix.json, read from the source
// tree like the golden fixtures. The Swift API exposes no language detector,
// so each case is phonemized twice: by a handle that registers the fixture's
// languages ([en, sv]) and by one without Swedish. The detector reads a word
// as Swedish only in the first handle, so the two token lists differ exactly
// for the cases with expect_contains_sv.

import XCTest
@testable import PiperPlusG2P

final class SwedishLidMatrixTests: XCTestCase {
    func testMatrixCases() throws {
        let matrix = try GoldenFixtures.json("tests/fixtures/g2p/swedish_lid_matrix.json")
        XCTAssertEqual(matrix["schema_version"] as? Int, 1)
        let codes = matrix["languages"] as? [String] ?? []
        let languages = codes.compactMap(Language.init(rawValue:))
        XCTAssertEqual(languages, [.english, .swedish], "languages drifted: \(codes)")
        let defaultLatin = try XCTUnwrap(
            (matrix["default_latin"] as? String).flatMap(Language.init(rawValue:))
        )
        let cases = matrix["cases"] as? [[String: Any]] ?? []
        XCTAssertGreaterThanOrEqual(cases.count, 10)

        let withSwedish = try Phonemizer(languages: languages)
        let withoutSwedish = try Phonemizer(languages: languages.filter { $0 != .swedish })
        for entry in cases {
            let text = try XCTUnwrap(entry["text"] as? String)
            let expectSwedish = try XCTUnwrap(entry["expect_contains_sv"] as? Bool)
            let read = try withSwedish.phonemize(text, language: defaultLatin).tokens
            let baseline = try withoutSwedish.phonemize(text, language: defaultLatin).tokens
            XCTAssertEqual(
                read != baseline, expectSwedish,
                "\(text): expect_contains_sv=\(expectSwedish), [en, sv] read \(read), [en] read \(baseline)"
            )
        }
    }
}
