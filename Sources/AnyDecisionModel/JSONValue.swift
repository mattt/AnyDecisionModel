import Foundation

/// A JSON value.
///
/// The package uses `JSONValue` wherever it passes arbitrary JSON:
///
/// - A ``DecisionState/json(_:)`` state.
///   System One sends the value unchanged as the request's `state`.
///   OpenAI sends an object, or an array of objects, as an `input_json` part,
///   and any other value as text.
///   Gemini and the local models write the value as text in the prompt.
/// - The `extraBody` fields of the remote backends,
///   which are sent as they are, next to the fields that the backend writes.
/// - ``DecisionSession/Response/metadata``,
///   which keeps the fields of a remote response that the backend doesn't read.
///
/// The cases are the same as those of `JSONValue` in AnyLanguageModel,
/// so a value converts between the two types without loss.
/// The two packages declare separate types,
/// so a file that imports both must qualify the name,
/// such as `AnyDecisionModel.JSONValue`.
///
/// A JSON number without a fractional part, such as `27`,
/// decodes as ``int(_:)`` if it is in the range of `Int`,
/// and any other number decodes as ``double(_:)``.
/// `JSONDecoder` reads `27.0` and `1e3` as whole numbers,
/// so they decode as ``int(_:)`` too.
/// A number outside the range of `Double` can't be decoded.
///
/// You can create a JSON value with a literal:
///
/// ```swift
/// let value: JSONValue = [
///     "name": "Ada",
///     "age": 36,
///     "score": 0.92,
///     "tags": ["math", "engines"],
///     "manager": .null,
/// ]
/// ```
@frozen public enum JSONValue: Hashable, Sendable {
    /// A JSON null value.
    case null

    /// A JSON boolean value.
    case bool(Bool)

    /// A JSON number without a fractional part.
    case int(Int)

    /// A JSON number with a fractional part.
    ///
    /// A value that isn't finite, such as `Double.nan`, can't be encoded as JSON.
    case double(Double)

    /// A JSON string value.
    case string(String)

    /// A JSON array.
    case array([JSONValue])

    /// A JSON object.
    ///
    /// An object has no key order.
    /// The package sorts the keys by Unicode scalar value when it writes an object.
    case object([String: JSONValue])
}

// MARK: - Codable

extension JSONValue: Codable {
    public init(from decoder: any Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            self = .null
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Int.self) {
            self = .int(value)
        } else if let value = try? container.decode(Double.self) {
            self = .double(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode([JSONValue].self) {
            self = .array(value)
        } else if let value = try? container.decode([String: JSONValue].self) {
            self = .object(value)
        } else {
            throw DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "Expected a JSON value."
            )
        }
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .null:
            try container.encodeNil()
        case .bool(let value):
            try container.encode(value)
        case .int(let value):
            try container.encode(value)
        case .double(let value):
            try container.encode(value)
        case .string(let value):
            try container.encode(value)
        case .array(let value):
            try container.encode(value)
        case .object(let value):
            try container.encode(value)
        }
    }
}

// MARK: - ExpressibleByBooleanLiteral

extension JSONValue: ExpressibleByBooleanLiteral {
    public init(booleanLiteral value: Bool) { self = .bool(value) }
}

// MARK: - ExpressibleByIntegerLiteral

extension JSONValue: ExpressibleByIntegerLiteral {
    public init(integerLiteral value: Int) { self = .int(value) }
}

// MARK: - ExpressibleByFloatLiteral

extension JSONValue: ExpressibleByFloatLiteral {
    public init(floatLiteral value: Double) { self = .double(value) }
}

// MARK: - ExpressibleByStringLiteral

extension JSONValue: ExpressibleByStringLiteral {
    public init(stringLiteral value: String) { self = .string(value) }
}

// MARK: - ExpressibleByArrayLiteral

extension JSONValue: ExpressibleByArrayLiteral {
    public init(arrayLiteral elements: JSONValue...) { self = .array(elements) }
}

// MARK: - ExpressibleByDictionaryLiteral

extension JSONValue: ExpressibleByDictionaryLiteral {
    public init(dictionaryLiteral elements: (String, JSONValue)...) {
        self = .object(Dictionary(elements, uniquingKeysWith: { _, last in last }))
    }
}

// MARK: - Prompt text

extension JSONValue {
    /// The text used for this value in local model prompts.
    ///
    /// Strings are used as they are.
    /// Other values are encoded as compact JSON with sorted keys,
    /// so that equal values always produce the same prompt tokens.
    ///
    /// A value that can't be encoded, such as a number that isn't finite,
    /// is an empty string.
    /// Use ``encodedPromptText()`` to get an error in place of the empty string.
    var promptText: String {
        (try? encodedPromptText()) ?? ""
    }

    /// Returns the text used for this value in prompts,
    /// as ``promptText`` describes.
    ///
    /// - Throws: `EncodingError` if the value can't be encoded,
    ///   such as a number that isn't finite.
    func encodedPromptText() throws -> String {
        if case .string(let value) = self {
            return value
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return String(decoding: try encoder.encode(self), as: UTF8.self)
    }
}
