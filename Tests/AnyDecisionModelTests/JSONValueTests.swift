import Foundation
import Testing

@testable import AnyDecisionModel

@Suite("JSONValue")
struct JSONValueTests {
    /// How AnyLanguageModel's `JSONValue` decodes each JSON text,
    /// written by `scripts/jsonvalue-fixtures.sh`.
    struct AnyLanguageModelFixture: Decodable {
        struct Case: Decodable {
            var json: String
            /// The cases, or `nil` if the text doesn't decode.
            var cases: String?
        }

        var revision: String
        var cases: [Case]
    }

    /// Writes a value's cases as text, with object keys sorted,
    /// as the fixture script writes AnyLanguageModel's values.
    static func cases(_ value: JSONValue) -> String {
        switch value {
        case .null:
            return "null"
        case .bool(let value):
            return "bool(\(value))"
        case .int(let value):
            return "int(\(value))"
        case .double(let value):
            return "double(\(value))"
        case .string(let value):
            return "string(\(String(reflecting: value)))"
        case .array(let values):
            return "array([\(values.map(cases).joined(separator: ", "))])"
        case .object(let members):
            let items = members.keys.sorted().map { "\(String(reflecting: $0)): \(cases(members[$0]!))" }
            return "object([\(items.joined(separator: ", "))])"
        }
    }

    @Test func decodesTheSameCasesAsAnyLanguageModel() throws {
        let fixture = try JSONDecoder().decode(
            AnyLanguageModelFixture.self,
            from: fixtureData("anylanguagemodel.json", subdirectory: "Fixtures/JSONValue")
        )
        #expect(!fixture.cases.isEmpty)
        for item in fixture.cases {
            let value = try? JSONDecoder().decode(JSONValue.self, from: Data(item.json.utf8))
            #expect(value.map(Self.cases) == item.cases, "\(item.json)")
        }
    }

    @Test func literalsChooseIntOrDouble() {
        let integer: JSONValue = 27
        let fraction: JSONValue = 27.5
        let whole: JSONValue = 27.0
        #expect(integer == .int(27))
        #expect(fraction == .double(27.5))
        #expect(whole == .double(27))
        #expect(JSONValue.int(27) != .double(27))
    }

    @Test(arguments: [
        (1 << 53) + 1, -((1 << 53) + 1), Int.max, Int.min,
    ])
    func integersAbove2To53RoundTripExactly(value: Int) throws {
        let data = try JSONEncoder().encode(JSONValue.int(value))
        #expect(String(decoding: data, as: UTF8.self) == String(value))
        #expect(try JSONDecoder().decode(JSONValue.self, from: data) == .int(value))
    }

    @Test func integersAbove2To53AreExactInPromptText() throws {
        let value: JSONValue = ["id": .int((1 << 53) + 1)]
        #expect(try value.encodedPromptText() == #"{"id":9007199254740993}"#)
        #expect(PythonJSON.encode(value) == #"{"id": 9007199254740993}"#)
        #expect(JointSchemaEncoding.render(value) == #"{"id":9007199254740993}"#)
    }
}
