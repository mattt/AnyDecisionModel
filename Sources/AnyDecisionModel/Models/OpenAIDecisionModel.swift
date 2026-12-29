import Foundation

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A decision model that calls the OpenAI Decisions API.
///
/// The model sends each batch to `POST /v1/decisions`
/// and returns OpenAI's probabilities and confidence values unchanged.
/// OpenAI documents `gpt-6-luna` as the only model for this API.
/// A binary answer has no confidence value,
/// so its ``Binary/confidence`` is `nil`.
///
/// By default, the API key comes from the `OPENAI_API_KEY` environment variable.
/// The key is sent only in the `Authorization` header
/// and is never included in the model's description.
/// For a response with an error status,
/// the transport replaces the key in the error's body and message,
/// and the values of credential headers, such as `Authorization`, in the error's response.
/// Other response headers are kept as they are,
/// as ``DecisionError`` describes.
///
/// ```swift
/// let model = OpenAIDecisionModel()
/// let session = DecisionSession(model: model, state: .text(ticket))
/// let urgent = try await session.probability(of: "Does this convey urgency?")
/// ```
///
/// A text state, and a state of text segments only, is sent as the input string.
/// A JSON object, or an array of JSON objects, is sent as an `input_json` part
/// in one user message.
/// A JSON string is sent as its text, without JSON quotes,
/// so `.json(.string("true"))` and `.json(.bool(true))` send the same input.
/// Any other JSON value is sent as compact JSON text with sorted keys.
/// A JSON value that can't be encoded, such as a number that isn't finite,
/// throws a ``DecisionError`` with the kind ``DecisionError/Kind/invalidRequest``
/// before any request is sent.
/// A ``DecisionState/segments(_:)`` state with images
/// is sent as one user message with `input_text` and `input_image` parts, in order,
/// with adjacent text segments joined by a newline.
/// The model sends image data as a data URL,
/// and an image URL with the `http` or `https` scheme as it is.
///
/// Questions and answers are ordered lists,
/// so the model sends no question names.
/// Choice options are sent as string values.
/// The API also accepts Boolean values,
/// but this model neither sends nor reads them,
/// and an answer with a Boolean value fails its decision.
/// OpenAI's predicate questions have no field for binary criteria,
/// so the model rejects a binary question with ``BinaryCriteria``.
///
/// The model sends ``DecisionOptions/cacheKey`` as `prompt_cache_key`
/// and ``DecisionOptions/userID`` as `safety_identifier`.
/// Set ``CustomOptions`` for the detail at which OpenAI reads images
/// and for other request fields:
///
/// ```swift
/// var options = DecisionOptions(cacheKey: "triage-v3", userID: hashedAccountID)
/// options[custom: OpenAIDecisionModel.self] = .init(imageDetail: .high)
/// let session = DecisionSession(model: model, state: state, options: options)
/// ```
public struct OpenAIDecisionModel: DecisionModel, CustomStringConvertible {
    /// The default API base URL.
    ///
    /// The model sends requests to the `decisions` path under this URL.
    public static let defaultBaseURL = URL(string: "https://api.openai.com/v1/")!

    /// The default model identifier.
    public static let defaultModelID = "gpt-6-luna"

    /// The request body fields that the model writes.
    ///
    /// ``CustomOptions/extraBody`` cannot contain these keys.
    /// Set ``DecisionOptions/cacheKey`` and ``DecisionOptions/userID``
    /// for `prompt_cache_key` and `safety_identifier`.
    public static let reservedBodyFields: Set<String> = [
        "model", "input", "questions", "prompt_cache_key", "safety_identifier",
    ]

    /// The environment variable that supplies the API key.
    private static let apiKeyEnvironmentVariable = "OPENAI_API_KEY"

    /// The largest number of questions in one request.
    static let maximumQuestions = 400

    /// The largest number of options in a choice question.
    static let maximumChoiceOptions = 255

    /// The largest number of levels in a score question.
    static let maximumScoreLevels = 10

    /// The largest number of Unicode scalars in a `prompt_cache_key`.
    static let maximumCacheKeyLength = 64

    /// The largest number of Unicode scalars in a `safety_identifier`.
    static let maximumUserIDLength = 128

    /// The API base URL.
    public let baseURL: URL

    /// The OpenAI decision model identifier.
    public let modelID: String

    /// The retry behavior for eligible HTTP failures.
    public let retryPolicy: RetryPolicy

    private let tokenProvider: @Sendable () -> String?
    private let urlSession: URLSession

    /// Creates an OpenAI decision model.
    ///
    /// - Parameters:
    ///   - baseURL: The API base URL, which includes the API version.
    ///   - apiKey: The API key, or a closure that returns it.
    ///     Defaults to the value of `OPENAI_API_KEY`.
    ///   - modelID: The OpenAI decision model identifier.
    ///     Defaults to `gpt-6-luna`.
    ///   - session: The URL session for requests.
    ///     By default, a session without a URL cache.
    ///   - retryPolicy: The retry behavior for eligible HTTP failures.
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String? =
            OpenAIDecisionModel.environmentAPIKey(),
        modelID: String = defaultModelID,
        session: URLSession = .makeWithoutCache(),
        retryPolicy: RetryPolicy = .default
    ) {
        self.baseURL = baseURL
        self.tokenProvider = tokenProvider
        self.modelID = modelID
        self.urlSession = session
        self.retryPolicy = retryPolicy
    }

    /// Returns the API key from the environment, or `nil` if none is set.
    ///
    /// - Parameter environment: The environment to read.
    public static func environmentAPIKey(
        from environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String? {
        guard
            let value = environment[apiKeyEnvironmentVariable]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            !value.isEmpty
        else { return nil }
        return value
    }

    /// The limits that OpenAI documents for the Decisions API.
    ///
    /// OpenAI documents no limit on the number of images,
    /// so ``DecisionCapabilities/maximumAttachments`` is `nil`
    /// and the server enforces any limit.
    public var capabilities: DecisionCapabilities {
        DecisionCapabilities(
            maximumQuestions: Self.maximumQuestions,
            maximumChoiceOptions: Self.maximumChoiceOptions,
            maximumScoreLevels: Self.maximumScoreLevels,
            supportedAttachmentKinds: [.image],
            probabilitySource: .unspecified
        )
    }

    public var description: String {
        "OpenAIDecisionModel(modelID: \(modelID), baseURL: \(baseURL.absoluteString))"
    }

    /// The URL of the Decisions endpoint.
    var endpoint: URL {
        baseURL.appendingPathComponent("decisions")
    }

    public func makeExecutor() -> any DecisionModelExecutor {
        Executor(model: self)
    }

    private struct Executor: DecisionModelExecutor {
        let model: OpenAIDecisionModel

        func decide(_ request: DecisionRequest) async throws -> DecisionSession.Response {
            let questions = request.questions
            // The session already checks the limits.
            // Check them again for callers that use the executor directly.
            try model.capabilities.validate(questions, about: request.state, modelDescription: "OpenAI") {
                question,
                index in
                try OpenAIDecisionModel.check(question, index: index)
            }
            let custom = request.options[custom: OpenAIDecisionModel.self] ?? CustomOptions()
            let body = try OpenAIDecisionModel.body(
                modelID: model.modelID,
                state: request.state,
                questions: questions,
                options: request.options,
                custom: custom
            )
            let response = try await model.send(body)
            guard response.answers.count == questions.count else {
                throw DecisionError.invalidResponse(
                    "Expected \(questions.count) answers, not \(response.answers.count)."
                )
            }
            return DecisionSession.Response(
                modelID: response.model ?? model.modelID,
                decisions: response.answers.map { DecisionSession.Decision($0.result) },
                usage: response.usage?.sessionUsage ?? DecisionSession.Usage(),
                metadata: response.metadata
            )
        }
    }

    /// Checks a question against the rules of the Decisions API
    /// that ``capabilities`` can't express.
    ///
    /// - Throws: ``DecisionError/unsupportedQuestion(index:reason:)``
    ///   for a binary question with criteria.
    static func check(_ question: Question, index: Int) throws {
        if case .binary(let question) = question, question.criteria != nil {
            throw DecisionError.unsupportedQuestion(
                index: index,
                reason: "OpenAI predicate questions have no criteria. "
                    + "Put the criteria in the instructions."
            )
        }
    }

    /// Returns the request body for a batch.
    ///
    /// - Throws: ``DecisionError/unsupportedState(_:)`` for an attachment that the model can't send,
    ///   a ``DecisionError`` with the kind ``DecisionError/Kind/unsupportedOption``
    ///   for an option that the API would reject,
    ///   or a ``DecisionError`` with the kind ``DecisionError/Kind/invalidRequest``
    ///   for a JSON value that can't be encoded as text.
    static func body(
        modelID: String,
        state: DecisionState,
        questions: [Question],
        options: DecisionOptions,
        custom: CustomOptions
    ) throws -> [String: JSONValue] {
        if let key = custom.extraBody.keys.sorted().first(where: reservedBodyFields.contains) {
            throw DecisionError.unsupportedOption(
                "CustomOptions.extraBody cannot set the reserved field \"\(key)\"."
            )
        }
        var body = custom.extraBody
        body["model"] = .string(modelID)
        body["input"] = try input(state, imageDetail: custom.imageDetail)
        body["questions"] = .array(questions.map(question))
        // OpenAI documents the limits as JSON Schema `maxLength` values.
        // Count Unicode scalars, as the Gemini backend does for option names,
        // not grapheme clusters, which can hold several scalars.
        if let cacheKey = options.cacheKey {
            let length = cacheKey.unicodeScalars.count
            guard length <= maximumCacheKeyLength else {
                throw DecisionError.unsupportedOption(
                    "OpenAI accepts a cache key of at most \(maximumCacheKeyLength) Unicode scalars, "
                        + "not \(length)."
                )
            }
            body["prompt_cache_key"] = .string(cacheKey)
        }
        if let userID = options.userID {
            let length = userID.unicodeScalars.count
            guard length <= maximumUserIDLength else {
                throw DecisionError.unsupportedOption(
                    "OpenAI accepts a user ID of at most \(maximumUserIDLength) Unicode scalars, "
                        + "not \(length)."
                )
            }
            body["safety_identifier"] = .string(userID)
        }
        return body
    }

    /// Returns the `input` field for a state.
    ///
    /// - Throws: ``DecisionError/unsupportedState(_:)`` for an attachment that the model can't send,
    ///   or a ``DecisionError`` with the kind ``DecisionError/Kind/invalidRequest``
    ///   for a JSON value that can't be encoded as text.
    static func input(_ state: DecisionState, imageDetail: ImageDetail?) throws -> JSONValue {
        switch state {
        case .json(let value) where acceptsInputJSON(value):
            return userMessage([.object(["type": "input_json", "data": value])])
        case .segments(let segments) where !state.attachments.isEmpty:
            return userMessage(
                try DecisionState.Segment.joiningAdjacentText(segments).map { segment in
                    switch segment {
                    case .text(let text):
                        return .object(["type": "input_text", "text": .string(text)])
                    case .attachment(let attachment):
                        var part: [String: JSONValue] = [
                            "type": "input_image",
                            "image_url": .string(try imageURL(attachment)),
                        ]
                        if let imageDetail {
                            part["detail"] = .string(imageDetail.rawValue)
                        }
                        return .object(part)
                    }
                }
            )
        default:
            // A value that can't be encoded must not be sent as an empty input.
            let value = try state.textOrJSONValue()
            do {
                return .string(try value.encodedPromptText())
            } catch {
                throw DecisionError.encodingFailed(error)
            }
        }
    }

    /// Returns whether an `input_json` part can hold a JSON value.
    ///
    /// OpenAI documents the part's `data` as an object or an array of objects.
    private static func acceptsInputJSON(_ value: JSONValue) -> Bool {
        switch value {
        case .object:
            return true
        case .array(let elements):
            return elements.allSatisfy {
                if case .object = $0 { return true }
                return false
            }
        default:
            return false
        }
    }

    /// Returns an input of one user message with content parts.
    private static func userMessage(_ content: [JSONValue]) -> JSONValue {
        .array([.object(["role": "user", "content": .array(content)])])
    }

    /// Returns the `image_url` value for an attachment.
    ///
    /// - Throws: ``DecisionError/unsupportedState(_:)``
    ///   if the attachment is not an image, has no data,
    ///   or has a URL whose scheme is not `http` or `https`.
    static func imageURL(_ attachment: DecisionState.Attachment) throws -> String {
        guard attachment.kind == .image else {
            throw DecisionError.unsupportedState(
                "OpenAI does not support \(attachment.kind.rawValue) attachments."
            )
        }
        switch attachment.source {
        case .data(let data, let mimeType):
            guard !data.isEmpty else {
                throw DecisionError.unsupportedState("OpenAI does not accept an empty image attachment.")
            }
            return "data:\(mimeType);base64,\(data.base64EncodedString())"
        case .url(let url, _):
            guard let scheme = url.scheme?.lowercased(), scheme == "https" || scheme == "http" else {
                throw DecisionError.unsupportedState(
                    "OpenAI reads image URLs over HTTP and HTTPS only. "
                        + "Pass the bytes of a local file as data."
                )
            }
            return url.absoluteString
        }
    }

    /// Returns the wire form of a question.
    static func question(_ question: Question) -> JSONValue {
        switch question {
        case .binary(let question):
            return .object(["type": "predicate", "instructions": .string(question.instructions)])
        case .choice(let question):
            return .object([
                "type": "choice",
                "instructions": .string(question.instructions),
                "choices": .array(
                    question.options.map { option in
                        var choice: [String: JSONValue] = ["value": .string(option.name)]
                        if let description = option.description {
                            choice["description"] = .string(description)
                        }
                        return .object(choice)
                    }
                ),
            ])
        case .score(let question):
            return .object([
                "type": "score",
                "instructions": .string(question.instructions),
                "levels": .array(
                    question.levels.map { level in
                        var object: [String: JSONValue] = ["label": .string(level.label)]
                        if let description = level.description {
                            object["description"] = .string(description)
                        }
                        return .object(object)
                    }
                ),
            ])
        }
    }

    /// Sends a request and returns the decoded response.
    ///
    /// Eligible HTTP failures are retried according to ``retryPolicy``.
    private func send(_ body: [String: JSONValue]) async throws -> OpenAIDecisionResponse {
        guard let apiKey = tokenProvider(), !apiKey.isEmpty else {
            throw DecisionError.missingCredentials
        }

        // Sorted keys make the body the same for the same request,
        // which helps OpenAI's prompt cache and comparison in tests.
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let data: Data
        do {
            data = try encoder.encode(body)
        } catch {
            throw DecisionError.encodingFailed(error)
        }
        let headers = ["Authorization": "Bearer \(apiKey)"]
        let url = endpoint

        return try await retryPolicy.run {
            let (responseData, _) = try await urlSession.send(.post, url: url, headers: headers, body: data)
            do {
                return try JSONDecoder().decode(OpenAIDecisionResponse.self, from: responseData)
            } catch {
                throw DecisionError.decodingFailed(error)
            }
        }
    }
}

// MARK: - Custom options

extension OpenAIDecisionModel {
    /// The detail at which OpenAI reads an image.
    ///
    /// OpenAI documents `auto` as the default.
    #if hasAttribute(nonexhaustive)
        @nonexhaustive
    #endif
    public enum ImageDetail: String, Hashable, Sendable, CaseIterable {
        /// A low detail, which uses the fewest tokens.
        case low

        /// A high detail.
        case high

        /// A detail that OpenAI chooses.
        case auto

        /// The image at its original size.
        case original
    }

    /// Request options for an OpenAI decision model.
    ///
    /// Set them with ``DecisionOptions/subscript(custom:)``.
    public struct CustomOptions: CustomDecisionOptions {
        /// The detail for every image in the request,
        /// or `nil` to send no `detail` field, so that OpenAI uses its default.
        public var imageDetail: ImageDetail?

        /// Extra top-level fields to add to the request body,
        /// such as `prompt_cache_options`.
        ///
        /// These fields cannot include a key in ``OpenAIDecisionModel/reservedBodyFields``.
        public var extraBody: [String: JSONValue]

        /// Creates request options.
        ///
        /// - Parameters:
        ///   - imageDetail: The detail for every image in the request.
        ///   - extraBody: Extra top-level fields to add to the request body.
        public init(imageDetail: ImageDetail? = nil, extraBody: [String: JSONValue] = [:]) {
            self.imageDetail = imageDetail
            self.extraBody = extraBody
        }
    }
}

// MARK: - Wire format

/// A response from the OpenAI Decisions API.
///
/// `cached_tokens` in `usage.input_tokens_details`
/// becomes ``DecisionSession/Usage/cachedInputTokenCount``.
/// Other top-level fields and usage fields,
/// such as `total_tokens` and `cache_write_tokens`, go in ``metadata``.
struct OpenAIDecisionResponse: Decodable {
    /// The identifier of the model that answered, if the response includes it.
    var model: String?

    /// The answers, in the order of the questions.
    var answers: [OpenAIDecisionAnswer]

    /// Token usage for the request.
    var usage: Usage?

    /// The fields that the response does not read,
    /// as ``DecisionSession/Response/metadata`` describes.
    var metadata: [String: JSONValue]

    struct Usage: Decodable {
        var inputTokenCount: Int?
        var outputTokenCount: Int?
        var cachedInputTokenCount: Int?

        struct InputTokenDetails: Decodable {
            var cachedTokens: Int?

            enum CodingKeys: String, CodingKey {
                case cachedTokens = "cached_tokens"
            }
        }

        enum CodingKeys: String, CodingKey, CaseIterable {
            case inputTokenCount = "input_tokens"
            case outputTokenCount = "output_tokens"
        }

        private enum DetailKeys: String, CodingKey {
            case inputTokenDetails = "input_tokens_details"
        }

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            inputTokenCount = try container.decodeIfPresent(Int.self, forKey: .inputTokenCount)
            outputTokenCount = try container.decodeIfPresent(Int.self, forKey: .outputTokenCount)
            let details = try decoder.container(keyedBy: DetailKeys.self)
            cachedInputTokenCount =
                try details.decodeIfPresent(InputTokenDetails.self, forKey: .inputTokenDetails)?.cachedTokens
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
        model = try container.decodeIfPresent(String.self, forKey: .model)
        answers = try container.decode([OpenAIDecisionAnswer].self, forKey: .answers)
        usage = try container.decodeIfPresent(Usage.self, forKey: .usage)
        var metadata = ResponseMetadata.unread(
            from: decoder,
            topLevelKeys: Set(CodingKeys.allCases.map(\.rawValue)),
            usageKeys: Set(Usage.CodingKeys.allCases.map(\.rawValue))
        )
        // The usage metadata has all of `input_tokens_details`.
        // Leave out the `cached_tokens` count that the usage reads.
        if usage?.cachedInputTokenCount != nil,
            case .object(var usageFields)? = metadata["usage"],
            case .object(var details)? = usageFields["input_tokens_details"]
        {
            details["cached_tokens"] = nil
            usageFields["input_tokens_details"] = details.isEmpty ? nil : .object(details)
            metadata["usage"] = usageFields.isEmpty ? nil : .object(usageFields)
        }
        self.metadata = metadata
    }
}

/// An answer from the OpenAI Decisions API,
/// or the error that belongs to its question.
struct OpenAIDecisionAnswer: Decodable {
    /// The answer, or a refusal or decoding error.
    var result: Result<Answer, DecisionError>

    private enum CodingKeys: String, CodingKey {
        case type
        case probability
        case choice
        case score
        case confidence
        case probabilities
    }

    /// One entry of a choice answer's probabilities.
    private struct ChoiceProbability: Decodable {
        var value: String
        var probability: Double

        private enum CodingKeys: String, CodingKey {
            case value
            case probability
        }

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            value = try OpenAIDecisionAnswer.choiceValue(in: container, forKey: .value)
            probability = try container.decode(Double.self, forKey: .probability)
        }
    }

    /// One entry of a score answer's probabilities.
    private struct ScoreProbability: Decodable {
        var value: Int
        var probability: Double
    }

    /// Decodes an answer.
    ///
    /// This initializer doesn't throw for a problem with the answer,
    /// so that the problem fails only the answer's question.
    init(from decoder: any Decoder) throws {
        do {
            result = try Self.result(from: decoder.container(keyedBy: CodingKeys.self))
        } catch {
            result = .failure(.decodingFailed(error))
        }
    }

    private static func result(
        from container: KeyedDecodingContainer<CodingKeys>
    ) throws -> Result<Answer, DecisionError> {
        let type = try container.decode(String.self, forKey: .type)
        switch type {
        case "predicate":
            return .success(.binary(Binary(probability: try container.decode(Double.self, forKey: .probability))))
        case "choice":
            // The session orders the outcomes as the question's options.
            let probabilities = try container.decode([ChoiceProbability].self, forKey: .probabilities)
            return .success(
                .choice(
                    Choice(
                        value: try choiceValue(in: container, forKey: .choice),
                        distribution: probabilities.map { .init(option: $0.value, probability: $0.probability) },
                        confidence: try container.decode(Double.self, forKey: .confidence)
                    )
                )
            )
        case "score":
            let entries = try container.decode([ScoreProbability].self, forKey: .probabilities)
            var probabilities = [Double?](repeating: nil, count: entries.count)
            for entry in entries {
                guard probabilities.indices.contains(entry.value), probabilities[entry.value] == nil else {
                    throw DecodingError.dataCorruptedError(
                        forKey: .probabilities,
                        in: container,
                        debugDescription: "Score probabilities must have each level index from 0 once."
                    )
                }
                probabilities[entry.value] = entry.probability
            }
            return .success(
                .score(
                    Score(
                        value: try container.decode(Double.self, forKey: .score),
                        probabilities: probabilities.compactMap { $0 },
                        confidence: try container.decode(Double.self, forKey: .confidence)
                    )
                )
            )
        case "refusal":
            return .failure(DecisionError(kind: .refusal, message: "The model refused to answer."))
        default:
            throw DecodingError.dataCorruptedError(
                forKey: .type,
                in: container,
                debugDescription: "Unknown answer type \"\(type)\"."
            )
        }
    }

    /// Decodes a choice value, which this client reads as a string only.
    ///
    /// The API also returns Boolean values,
    /// which this client does not send,
    /// so a Boolean value is an error with a specific description.
    fileprivate static func choiceValue<Key: CodingKey>(
        in container: KeyedDecodingContainer<Key>,
        forKey key: Key
    ) throws -> String {
        if (try? container.decode(Bool.self, forKey: key)) != nil {
            throw DecodingError.dataCorruptedError(
                forKey: key,
                in: container,
                debugDescription: "This client reads string choice values only, not Boolean values."
            )
        }
        return try container.decode(String.self, forKey: key)
    }
}
