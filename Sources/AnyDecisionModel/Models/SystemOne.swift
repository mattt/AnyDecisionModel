import Foundation

// MARK: - Request

/// A batch decision request in the System One `/v1/systemone` wire format.
///
/// Jev, Ollama, and other System One servers implement this format,
/// so their backends share these types.
///
/// The questions are keyed by their positions, in batch order,
/// and a choice question's options are in the question's order.
/// Other object keys are sorted,
/// so the same request always has the same bytes.
struct SystemOneRequest {
    /// The model identifier.
    var model: String

    /// The state that every question is about.
    var state: DecisionState

    /// The questions, in batch order.
    var questions: [SystemOneQuestion]

    /// How the request sends the images in a segments state,
    /// or `nil` to send no attachments.
    var imageEncoding: SystemOneDecisionModel.ImageEncoding? = nil

    /// Extra top-level fields, such as Ollama's `keep_alive`.
    ///
    /// A key that is also a core field is ignored,
    /// so that it cannot replace the core field.
    var extraBody: [String: JSONValue] = [:]

    /// Returns the request body.
    ///
    /// - Throws: ``DecisionError`` for a state with attachments
    ///   and no image encoding,
    ///   or an encoding error.
    func data() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return try json().data(using: encoder)
    }

    /// Returns the JSON for the request body.
    func json() throws -> OrderedJSON {
        var fields: [String: OrderedJSON] = [:]
        for (key, value) in extraBody where !SystemOneDecisionModel.reservedBodyFields.contains(key) {
            fields[key] = .value(value)
        }
        fields["model"] = .value(model)
        if let imageEncoding, case .segments(let segments) = state, !state.attachments.isEmpty {
            // Servers place the images before the state in the prompt,
            // so the state is the text of the segments alone.
            fields["state"] = .value(Self.joinedText(segments))
            fields["images"] = .value(try state.attachments.map { try imageEncoding.encode($0) })
        } else {
            // Encode the JSON value, not the state's tagged `Codable` form,
            // so that every JSON state is sent unchanged.
            // A state with attachments throws, so that it is never uploaded.
            fields["state"] = .value(try state.textOrJSONValue())
        }
        fields["questions"] = try SystemOneQuestion.keyedByPosition(questions)
        return .sortedObject(fields)
    }

    /// Returns the text segments of a state with images,
    /// joined by newlines,
    /// without empty segments.
    ///
    /// ``GeminiDecisionModel`` joins adjacent text segments the same way.
    static func joinedText(_ segments: [DecisionState.Segment]) -> String {
        segments.compactMap { segment in
            guard case .text(let text) = segment, !text.isEmpty else { return nil }
            return text
        }
        .joined(separator: "\n")
    }
}

/// A question in the System One wire format.
///
/// The Gemini Decisions API uses the same question format,
/// except for the names of the binary criteria keys
/// and the value for an option without a description.
struct SystemOneQuestion {
    /// A variant of the question wire format.
    enum Dialect {
        /// System One, as Jev and Ollama implement it.
        ///
        /// Binary criteria use the keys `true` and `false`,
        /// and an option without a description is `null`.
        case systemOne

        /// The Gemini Decisions API.
        ///
        /// Binary criteria use the keys `true_description` and `false_description`,
        /// and an option without a description is an empty string.
        case gemini
    }

    var question: Question
    var dialect: Dialect

    init(_ question: Question) {
        self.init(question, dialect: .systemOne)
    }

    init(_ question: Question, dialect: Dialect) {
        self.question = question
        self.dialect = dialect
    }

    /// Returns an object of questions keyed by their positions, in batch order.
    ///
    /// The keys are the positions, so a question's identifier never reaches the server.
    ///
    /// - Throws: ``DecisionError/invalidQuestion(index:reason:)``
    ///   for a choice question with a duplicate option name.
    static func keyedByPosition(_ questions: [SystemOneQuestion]) throws -> OrderedJSON {
        .object(
            try questions.enumerated().map { index, question in
                (key: String(index), value: try question.json(index: index))
            }
        )
    }

    /// The wire name for the question type.
    private var typeName: String {
        switch question {
        case .binary: return "noul"
        case .choice: return "choice"
        case .score: return "score"
        }
    }

    /// Returns the JSON for the question.
    ///
    /// A choice question's options are in the question's order.
    /// Other object keys are sorted.
    ///
    /// - Parameter index: The position of the question in its batch, used in errors.
    /// - Throws: ``DecisionError/invalidQuestion(index:reason:)``
    ///   for a choice question with a duplicate option name,
    ///   which would otherwise be a duplicate key.
    func json(index: Int) throws -> OrderedJSON {
        var fields: [String: OrderedJSON] = [
            "type": .value(typeName),
            "instructions": .value(question.instructions),
        ]

        switch question {
        case .binary(let question):
            guard let criteria = question.criteria else { break }
            switch dialect {
            case .systemOne:
                fields["criteria"] = .value(["true": criteria.whenTrue, "false": criteria.whenFalse])
            case .gemini:
                fields["criteria"] = .value([
                    "true_description": criteria.whenTrue,
                    "false_description": criteria.whenFalse,
                ])
            }
        case .choice(let question):
            try question.checkUniqueOptionNames(index: index)
            fields["criteria"] = .object(
                question.options.map { option in
                    switch dialect {
                    case .systemOne:
                        return (key: option.name, value: .value(option.description))
                    case .gemini:
                        return (key: option.name, value: .value(option.description ?? ""))
                    }
                }
            )
        case .score(let question):
            // The wire format has no field for a level description,
            // so a level with a description is sent as "label: description".
            fields["criteria"] = .value(question.levels.map(\.text))
        }
        return .sortedObject(fields)
    }
}

// MARK: - Response

/// A batch decision response in the System One `/v1/systemone` wire format.
///
/// A `confidence` on a `noul` answer becomes ``Binary/confidence``,
/// a `label_mass` on an answer becomes ``DecisionSession/Diagnostics/allowedAnswerMass``,
/// and `cached_tokens` in `usage` becomes ``DecisionSession/Usage/cachedInputTokenCount``.
/// A `refusal` answer becomes a failed decision with the kind ``DecisionError/Kind/refusal``,
/// and an answer that can't be decoded,
/// such as one of an unknown type like `box`,
/// becomes a failed decision with the kind ``DecisionError/Kind/decodingError``.
/// Other top-level fields and usage fields go in ``metadata``.
/// The decoder ignores other fields of an answer, such as a `legend` on a `score` answer.
struct SystemOneResponse: Decodable {
    /// The identifier of the model that answered.
    var model: String

    /// The answers, keyed by question identifier.
    var answers: [String: SystemOneAnswer]

    /// Token usage for the request.
    var usage: Usage?

    /// The fields that the response does not read,
    /// as ``DecisionSession/Response/metadata`` describes.
    var metadata: [String: JSONValue]

    struct Usage: Decodable {
        var inputTokenCount: Int?
        var outputTokenCount: Int?
        var cachedInputTokenCount: Int?

        enum CodingKeys: String, CodingKey, CaseIterable {
            case inputTokenCount = "input_tokens"
            case outputTokenCount = "output_tokens"
            case cachedInputTokenCount = "cached_tokens"
        }

        /// The usage for a response.
        var sessionUsage: DecisionSession.Usage {
            DecisionSession.Usage(
                inputTokenCount: inputTokenCount,
                outputTokenCount: outputTokenCount,
                cachedInputTokenCount: cachedInputTokenCount
            )
        }
    }

    private enum CodingKeys: String, CodingKey, CaseIterable {
        case model
        case answers
        case usage
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        model = try container.decode(String.self, forKey: .model)
        answers = try container.decode([String: SystemOneAnswer].self, forKey: .answers)
        usage = try container.decodeIfPresent(Usage.self, forKey: .usage)
        metadata = ResponseMetadata.unread(
            from: decoder,
            topLevelKeys: Set(CodingKeys.allCases.map(\.rawValue)),
            usageKeys: Set(Usage.CodingKeys.allCases.map(\.rawValue))
        )
    }
}

/// Collects the fields of a response body that a backend does not read.
enum ResponseMetadata {
    /// A key for any field.
    private struct FieldKey: CodingKey {
        var stringValue: String
        var intValue: Int? { nil }

        init(stringValue: String) {
            self.stringValue = stringValue
        }

        init?(intValue: Int) {
            return nil
        }
    }

    /// Returns the top-level fields other than `topLevelKeys`,
    /// and, under the key `usage`, the fields of the `usage` object other than `usageKeys`.
    ///
    /// Only those fields are decoded,
    /// so a value that the backend reads, such as an answer,
    /// can't fail the response here.
    /// An integer outside the range of `Int` becomes the nearest `Double`.
    /// A field whose value ``JSONValue`` can't hold,
    /// such as a number outside the range of `Double`, is left out.
    /// The `usage` key is left out if every usage field is read.
    static func unread(
        from decoder: any Decoder,
        topLevelKeys: Set<String>,
        usageKeys: Set<String>
    ) -> [String: JSONValue] {
        guard let body = try? decoder.container(keyedBy: FieldKey.self) else { return [:] }
        var metadata: [String: JSONValue] = [:]
        for key in body.allKeys where !topLevelKeys.contains(key.stringValue) {
            metadata[key.stringValue] = try? body.decode(JSONValue.self, forKey: key)
        }
        let usageKey = FieldKey(stringValue: "usage")
        if let usage = try? body.nestedContainer(keyedBy: FieldKey.self, forKey: usageKey) {
            var unread: [String: JSONValue] = [:]
            for key in usage.allKeys where !usageKeys.contains(key.stringValue) {
                unread[key.stringValue] = try? usage.decode(JSONValue.self, forKey: key)
            }
            if !unread.isEmpty {
                metadata["usage"] = .object(unread)
            }
        }
        return metadata
    }
}

extension DecisionSession.Decision {
    /// Returns the failed decision for a question that a keyed response doesn't answer.
    ///
    /// - Parameter index: The position of the question in its batch.
    static func missingAnswer(index: Int) -> Self {
        Self(.failure(.invalidResponse("No answer for the question at index \(index).", questionIndex: index)))
    }
}

/// An answer in the System One wire format,
/// or the error that belongs to its question.
struct SystemOneAnswer: Decodable {
    /// The answer, or a refusal or decoding error.
    var result: Result<Answer, DecisionError>

    /// The answer's `label_mass`, if any.
    var labelMass: Double?

    /// The decision for the answer.
    var decision: DecisionSession.Decision {
        DecisionSession.Decision(
            result,
            diagnostics: labelMass.map { DecisionSession.Diagnostics(allowedAnswerMass: $0) }
        )
    }

    private enum CodingKeys: String, CodingKey {
        case type
        case noul
        case choice
        case score
        case probabilities
        case confidence
        case refusal
        case labelMass = "label_mass"
    }

    /// Decodes an answer.
    ///
    /// This initializer doesn't throw for a problem with the answer,
    /// so that the problem fails only the answer's question.
    init(from decoder: any Decoder) throws {
        do {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            labelMass = try? container.decodeIfPresent(Double.self, forKey: .labelMass)
            result = try Self.result(from: container, decoder: decoder)
        } catch {
            result = .failure(.decodingFailed(error))
        }
    }

    private static func result(
        from container: KeyedDecodingContainer<CodingKeys>,
        decoder: any Decoder
    ) throws -> Result<Answer, DecisionError> {
        let type = try container.decodeIfPresent(String.self, forKey: .type)

        if type == "noul" || (type == nil && container.contains(.noul)) {
            return .success(
                .binary(
                    Binary(
                        probability: try container.decode(Double.self, forKey: .noul),
                        confidence: try container.decodeIfPresent(Double.self, forKey: .confidence)
                    )
                )
            )
        } else if type == "choice" || (type == nil && container.contains(.choice)) {
            // The session orders the outcomes as the question's options.
            // Sort them by name until then, so that the order does not depend on hashing.
            let probabilities = try container.decode([String: Double].self, forKey: .probabilities)
            return .success(
                .choice(
                    Choice(
                        value: try container.decode(String.self, forKey: .choice),
                        distribution: probabilities.sorted { $0.key < $1.key }.map {
                            .init(option: $0.key, probability: $0.value)
                        },
                        confidence: try container.decode(Double.self, forKey: .confidence)
                    )
                )
            )
        } else if type == "score" || (type == nil && container.contains(.score)) {
            let keyed = try container.decode([String: Double].self, forKey: .probabilities)
            var probabilities: [Double] = []
            for index in 0 ..< keyed.count {
                guard let value = keyed[String(index)] else {
                    throw DecodingError.dataCorruptedError(
                        forKey: .probabilities,
                        in: container,
                        debugDescription: "Score probabilities must be keyed by level index from 0."
                    )
                }
                probabilities.append(value)
            }
            return .success(
                .score(
                    Score(
                        value: try container.decode(Double.self, forKey: .score),
                        probabilities: probabilities,
                        confidence: try container.decode(Double.self, forKey: .confidence)
                    )
                )
            )
        } else if type == "refusal" || (type == nil && container.contains(.refusal)) {
            let text = try? container.decodeIfPresent(String.self, forKey: .refusal)
            if let text, !text.isEmpty {
                return .failure(.refusal(message: text))
            }
            return .failure(DecisionError(kind: .refusal, message: "The model refused to answer."))
        } else {
            throw DecodingError.dataCorrupted(
                .init(
                    codingPath: decoder.codingPath,
                    debugDescription: "The answer has no \"noul\", \"choice\", \"score\", or \"refusal\" field."
                )
            )
        }
    }
}
