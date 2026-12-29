import Testing

@testable import AnyDecisionModel

@Suite("PythonJSON")
struct PythonJSONTests {
    @Test func stringsEscapeLikePython() {
        #expect(PythonJSON.string("Zoë \"quoted\" \\ /") == #""Zoë \"quoted\" \\ /""#)
        #expect(
            PythonJSON.string("\n\r\t\u{08}\u{0C}\u{01}\u{1F}\u{7F}") == #""\n\r\t\b\f\u0001\u001f\#u{7F}""#
        )
        #expect(PythonJSON.string("\u{2028}😀") == "\"\u{2028}😀\"")
    }

    @Test(arguments: [
        (27.0, "27.0"), (-3.0, "-3.0"), (0.0, "0.0"), (-0.0, "-0.0"), (89.5, "89.5"), (-0.25, "-0.25"),
        (0.1, "0.1"), (0.0001, "0.0001"), (0.00001, "1e-05"), (1.5e-7, "1.5e-07"),
        (123456789.125, "123456789.125"), (1e16, "1e+16"), (1.5e300, "1.5e+300"),
        (9007199254740992.0, "9007199254740992.0"), (4503599627370495.5, "4503599627370495.5"),
        (Double.nan, "NaN"), (Double.infinity, "Infinity"), (-Double.infinity, "-Infinity"),
    ])
    func floatsMatchPython(value: Double, expected: String) {
        #expect(PythonJSON.float(value) == expected)
    }

    /// Python writes an `int` with all its digits and a `float` with a fraction or an exponent.
    @Test func intsAndDoublesMatchPython() {
        #expect(
            PythonJSON.encode([27, 27.0, .int(.max), .int(.min), .double(-0.0)])
                == "[27, 27.0, 9223372036854775807, -9223372036854775808, -0.0]"
        )
    }

    /// Python's `json.dumps(value, ensure_ascii=False, separators=(",", ":"))`.
    @Test func formWithoutSpacesMatchesPythonSeparators() {
        #expect(
            PythonJSON.encodeWithoutSpaces(["b": [1, ["c": [], "d": .null]], "a": "x, y: z"])
                == #"{"a":"x, y: z","b":[1,{"c":[],"d":null}]}"#
        )
    }

    /// Python's `json.dumps(value, ensure_ascii=False)`
    /// separates items with `", "` and keys from values with `": "`.
    @Test func compactFormMatchesPythonDefaults() {
        #expect(PythonJSON.encode(.object([:])) == "{}")
        #expect(PythonJSON.encode(.array([])) == "[]")
        #expect(
            PythonJSON.encode(["b": [1, ["c": [], "d": .null]], "a": "x/y", "é": true])
                == #"{"a": "x/y", "b": [1, {"c": [], "d": null}], "é": true}"#
        )
    }

    @Test func indentedFormMatchesPythonIndent() {
        #expect(
            PythonJSON.encode(["b": [1, ["c": []]], "a": "x"], indent: 2)
                == "{\n  \"a\": \"x\",\n  \"b\": [\n    1,\n    {\n      \"c\": []\n    }\n  ]\n}"
        )
    }
}
