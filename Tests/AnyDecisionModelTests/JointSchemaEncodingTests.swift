import Foundation
import Testing

@testable import AnyDecisionModel

/// Prompts and spans from the reference `encode_record` in `clef_mlx.py`,
/// written by `scripts/joint-schema-fixtures.py encoding`.
///
/// The reference ran with a tokenizer that maps each Unicode scalar to its value,
/// so the expected tokens are the prompt text itself.
struct EncodingFixture: Decodable {
    struct Case: Decodable {
        var name: String
        var state: StateSpec
        var question: QuestionSpec
        var inputIDs: [Int]
        var prefixLength: Int
        var typeID: Int
        var questionSpan: [Int]
        var optionSpans: [[Int]]
        var answerIndices: [Int]

        enum CodingKeys: String, CodingKey {
            case name, state, question
            case inputIDs = "input_ids"
            case prefixLength = "prefix_length"
            case typeID = "type_id"
            case questionSpan = "question_span"
            case optionSpans = "option_spans"
            case answerIndices = "answer_indices"
        }
    }

    struct Render: Decodable {
        var value: JSONValue
        var text: String
    }

    var revision: String
    var cases: [Case]
    var renders: [Render]

    /// Reads the fixture.
    ///
    /// Each render value is read with `JSONSerialization`,
    /// which keeps a Python `float` such as `-0.0` or `1e+16` as a floating-point number,
    /// where `JSONDecoder` reads it as an integer.
    static func load() throws -> EncodingFixture {
        let data = try fixtureData("encoding.json")
        var fixture = try JSONDecoder().decode(EncodingFixture.self, from: data)
        let object = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        let renders = try #require(object["renders"] as? [[String: Any]])
        try #require(renders.count == fixture.renders.count)
        for (index, render) in renders.enumerated() {
            fixture.renders[index].value = try pythonValue(try #require(render["value"]))
        }
        return fixture
    }
}

/// Converts a value from `JSONSerialization` to a JSON value,
/// with ``JSONValue/double(_:)`` for each number that the JSON text writes as a float.
private func pythonValue(_ value: Any) throws -> JSONValue {
    switch value {
    case is NSNull:
        return .null
    case let value as String:
        return .string(value)
    case let values as [Any]:
        return .array(try values.map(pythonValue))
    case let members as [String: Any]:
        return .object(try members.mapValues(pythonValue))
    case let number as NSNumber:
        // `JSONSerialization` makes Booleans with the type `c`
        // and floating-point numbers with the type `d`, on macOS and Linux.
        switch String(cString: number.objCType) {
        case "c": return .bool(number.boolValue)
        case "d", "f": return .double(number.doubleValue)
        default: return .int(number.intValue)
        }
    default:
        throw CocoaError(.coderReadCorrupt)
    }
}

/// A state in a fixture: text or JSON.
struct StateSpec: Decodable {
    var text: String?
    var json: JSONValue?

    var state: DecisionState {
        if let text { return .text(text) }
        return .json(json ?? .null)
    }
}

/// A question in a fixture, in AnyDecisionModel terms.
struct QuestionSpec: Decodable {
    struct Criteria: Decodable {
        var whenTrue: String
        var whenFalse: String
    }

    struct Option: Decodable {
        var name: String
        var description: String?
    }

    var type: String
    var instructions: String
    var criteria: Criteria?
    var options: [Option]?
    var levels: [String]?

    var question: Question {
        switch type {
        case "binary":
            return .binary(
                instructions: instructions,
                criteria: criteria.map { BinaryCriteria(whenTrue: $0.whenTrue, whenFalse: $0.whenFalse) }
            )
        case "choice":
            return .choice(
                instructions: instructions,
                options: (options ?? []).map { ChoiceOption($0.name, description: $0.description) }
            )
        default:
            return .score(instructions: instructions, levels: levels ?? [])
        }
    }
}

/// Returns the contents of a fixture file, by default in `Fixtures/JointSchema`.
func fixtureData(_ name: String, subdirectory: String = "Fixtures/JointSchema") throws -> Data {
    let url = try #require(
        Bundle.module.url(forResource: name, withExtension: nil, subdirectory: subdirectory)
    )
    return try Data(contentsOf: url)
}

/// Tokenizes text as its Unicode scalar values, like the tokenizer that wrote the fixtures.
func scalarTokens(_ text: String) -> [Int] {
    text.unicodeScalars.map { Int($0.value) }
}

@Suite("JointSchemaEncoding")
struct JointSchemaEncodingTests {
    @Test func promptsMatchTheReference() throws {
        let fixture = try EncodingFixture.load()
        #expect(!fixture.cases.isEmpty)
        for item in fixture.cases {
            let prefix = try JointSchemaEncoding.prefixTokens(for: item.state.state, encode: scalarTokens)
            let field = JointSchemaEncoding.field(for: item.question.question, encode: scalarTokens)
            let comment = Comment(rawValue: item.name)

            #expect(prefix.count == item.prefixLength, comment)
            #expect(prefix + field.tokens == item.inputIDs, comment)
            #expect(field.typeID == item.typeID, comment)

            let offset = prefix.count
            #expect(
                [field.questionSpan.lowerBound + offset, field.questionSpan.upperBound + offset] == item.questionSpan,
                comment
            )
            #expect(
                field.optionSpans.map { [$0.lowerBound + offset, $0.upperBound + offset] } == item.optionSpans,
                comment
            )
            #expect(field.answerIndices == item.answerIndices, comment)
        }
    }

    @Test func jsonRendersLikePython() throws {
        let fixture = try EncodingFixture.load()
        #expect(!fixture.renders.isEmpty)
        for render in fixture.renders {
            #expect(JointSchemaEncoding.render(render.value) == render.text)
        }
    }

    /// A value built in code keeps Python's `int` and `float` forms,
    /// and the same text decoded with `JSONDecoder` loses the `float` forms of whole numbers.
    @Test func intsAndDoublesRenderLikePython() throws {
        let value: JSONValue = [27, .double(27), .double(-0.0), .double(1e16)]
        #expect(JointSchemaEncoding.render(value) == "[27,27.0,-0.0,1e+16]")

        let decoded = try JSONDecoder().decode(JSONValue.self, from: Data("[27,27.0,-0.0,1e+16]".utf8))
        #expect(JointSchemaEncoding.render(decoded) == "[27,27,0,10000000000000000]")
    }

    /// An integer outside the range of `Int` decodes as a `Double`
    /// and renders in exponent form, where Python keeps every digit.
    @Test func integersOutsideIntRenderInExponentForm() throws {
        let decoded = try JSONDecoder().decode(
            JSONValue.self,
            from: Data("[-9223372036854775809,9223372036854775808]".utf8)
        )
        #expect(JointSchemaEncoding.render(decoded) == "[-9.223372036854776e+18,9.223372036854776e+18]")
    }

    @Test func nonFiniteNumbersRenderLikePython() {
        #expect(
            JointSchemaEncoding.render([.double(.nan), .double(.infinity), .double(-.infinity)])
                == "[NaN,Infinity,-Infinity]"
        )
    }

    @Test func promptLimitMatchesTheReferenceDefault() {
        #expect(JointSchemaEncoding.maximumLength == 16_384)
    }
}
