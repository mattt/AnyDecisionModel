import Foundation

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A decision model that calls the Gemini Decisions API.
///
/// The model sends each batch to `POST /v1beta/decisions`
/// and returns Gemini's probabilities and confidence values unchanged.
/// The default model is `gemini-decision-2`,
/// which returns binary probabilities from 0 through 1.
/// `gemini-decision-1` clamps the probability of a binary answer
/// to 0.01 through 0.99.
/// The two models also compute score confidence differently,
/// so thresholds tuned for one model need recalibration for the other.
///
/// By default, the API key comes from the `GEMINI_API_KEY` environment variable.
/// The key is sent only in the `x-goog-api-key` header
/// and is never included in the model's description.
/// For a response with an error status,
/// the transport replaces the key in the error's body and message,
/// and the values of credential headers, such as `X-Goog-Api-Key`, in the error's response.
///
/// ```swift
/// let model = GeminiDecisionModel()
/// let session = DecisionSession(model: model, state: .text(ticket))
/// let urgent = try await session.probability(of: "Does this convey urgency?")
/// ```
///
/// A text state is sent as the input text.
/// A JSON state is sent as compact JSON text with sorted keys.
/// A ``DecisionState/segments(_:)`` state with attachments
/// is sent as an array of content blocks, in order.
/// Gemini joins adjacent text blocks with no separator,
/// so the model joins adjacent text segments with a newline
/// and sends them as one block.
///
/// The questions are in batch order,
/// and a choice question's options are in the question's order,
/// because a server can read them in the order in which they arrive.
/// Other object keys are sorted,
/// so the same request always has the same bytes.
///
/// Set ``CustomOptions`` to choose the resolution
/// at which Gemini reads image, video, and PDF attachments:
///
/// ```swift
/// var options = DecisionOptions()
/// options[custom: GeminiDecisionModel.self] = .init(imageResolution: .high)
/// let session = DecisionSession(model: model, state: state, options: options)
/// ```
public struct GeminiDecisionModel: DecisionModel, CustomStringConvertible {
    /// The default API base URL.
    public static let defaultBaseURL = URL(string: "https://generativelanguage.googleapis.com")!

    /// The environment variable that supplies the API key.
    private static let apiKeyEnvironmentVariable = "GEMINI_API_KEY"

    /// The largest number of questions in one request.
    static let maximumQuestions = 1000

    /// The largest number of options in a choice question, or levels in a score question.
    static let maximumCriteria = 255

    /// The largest number of characters in an option name.
    static let maximumOptionNameLength = 128

    /// The API base URL.
    public let baseURL: URL

    /// The default model identifier.
    public static let defaultModelID = "gemini-decision-2"

    /// The Gemini decision model identifier,
    /// such as `gemini-decision-2` or `gemini-decision-1`.
    public let modelID: String

    /// The retry behavior for eligible HTTP failures.
    public let retryPolicy: RetryPolicy

    private let tokenProvider: @Sendable () -> String?
    private let urlSession: URLSession

    /// Creates a Gemini decision model.
    ///
    /// - Parameters:
    ///   - baseURL: The API base URL.
    ///   - apiKey: The API key, or a closure that returns it.
    ///     Defaults to the value of `GEMINI_API_KEY`.
    ///   - modelID: The Gemini decision model identifier.
    ///     Defaults to `gemini-decision-2`.
    ///     Pass `gemini-decision-1` to keep the earlier model.
    ///   - session: The URL session for requests.
    ///     By default, a session without a URL cache.
    ///   - retryPolicy: The retry behavior for eligible HTTP failures.
    public init(
        baseURL: URL = defaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String? =
            GeminiDecisionModel.environmentAPIKey(),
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

    /// The limits of the Gemini Decisions API.
    ///
    /// A request can have at most 1,000 questions,
    /// and a choice or score question at most 255 options or levels.
    /// A ``DecisionSession`` checks these limits before it calls the executor.
    /// Of these limits, the executor checks only the number of questions,
    /// so a direct call with too many options or levels reaches Gemini.
    /// The state can have image, audio, video, and document attachments.
    /// Gemini doesn't say how it produces probabilities,
    /// so ``DecisionCapabilities/probabilitySource`` is
    /// ``DecisionCapabilities/ProbabilitySource/unspecified``.
    public var capabilities: DecisionCapabilities {
        DecisionCapabilities(
            maximumQuestions: Self.maximumQuestions,
            maximumChoiceOptions: Self.maximumCriteria,
            maximumScoreLevels: Self.maximumCriteria,
            supportedAttachmentKinds: [.image, .audio, .video, .document],
            probabilitySource: .unspecified
        )
    }

    public var description: String {
        "GeminiDecisionModel(modelID: \(modelID), baseURL: \(baseURL.absoluteString))"
    }

    public func makeExecutor() -> any DecisionModelExecutor {
        Executor(model: self)
    }

    private struct Executor: DecisionModelExecutor {
        let model: GeminiDecisionModel

        func decide(_ request: DecisionRequest) async throws -> DecisionSession.Response {
            let questions = request.questions
            let state = request.state
            try GeminiDecisionModel.check(state)
            try GeminiDecisionModel.check(questions)
            let options = request.options[custom: GeminiDecisionModel.self] ?? CustomOptions()
            try options.check(state.attachments)

            // Gemini keys questions and answers by identifier. Use each question's position.
            let keys = questions.indices.map(String.init)
            let request = GeminiRequest(
                model: model.modelID,
                input: try GeminiInput(state, options: options),
                questions: questions.map { SystemOneQuestion($0, dialect: .gemini) }
            )
            let response = try await model.send(request)
            if let feedback = response.promptFeedback, let reason = feedback.blockReason {
                throw DecisionError.guardrailViolation(reason: reason, message: feedback.blockReasonMessage)
            }
            return DecisionSession.Response(
                modelID: response.model ?? model.modelID,
                decisions: keys.enumerated().map { index, key in
                    response.answers[key]?.decision ?? .missingAnswer(index: index)
                },
                usage: response.usage?.sessionUsage ?? DecisionSession.Usage(),
                metadata: response.metadata
            )
        }
    }

    /// The MIME types that Gemini accepts for each kind of attachment.
    ///
    /// The types come from the Inputs table in Google's guide to the Decisions API,
    /// which accepts only PDF for documents.
    static let supportedMIMETypes: [DecisionState.Attachment.Kind: Set<String>] = [
        .image: [
            "image/png", "image/jpeg", "image/webp", "image/heic",
            "image/heif", "image/gif", "image/bmp", "image/tiff",
        ],
        .audio: [
            "audio/wav", "audio/mp3", "audio/mpeg", "audio/aiff", "audio/aac",
            "audio/ogg", "audio/flac", "audio/m4a", "audio/opus", "audio/webm",
            "audio/l16", "audio/alaw", "audio/mulaw",
        ],
        .video: [
            "video/mp4", "video/mpeg", "video/mov", "video/avi",
            "video/webm", "video/wmv", "video/x-flv", "video/3gpp",
        ],
        .document: ["application/pdf"],
    ]

    /// The largest total size of inline attachment data in one request, in bytes.
    ///
    /// Google documents the limit as 100 MB per request.
    /// The model counts the attachment bytes before base64 encoding
    /// and treats a megabyte as 2^20 bytes.
    static let maximumInlineBytes = 100 * 1024 * 1024

    /// The largest size of one inline PDF document, in bytes.
    ///
    /// Google documents the limit as 50 MB for each PDF passed as inline data.
    static let maximumInlinePDFBytes = 50 * 1024 * 1024

    /// Checks a state against the documented rules of the Gemini Decisions API
    /// that the model can check locally.
    ///
    /// Gemini rejects empty input.
    /// A state without attachments is empty
    /// if its text has only whitespace and newlines,
    /// as for question instructions.
    /// Only the server checks the context window and the sizes of files at URLs.
    ///
    /// - Throws: ``DecisionError/unsupportedState(_:)``
    ///   for empty input, a JSON state with NaN or an infinity,
    ///   empty inline data, an unsupported MIME type,
    ///   a URL that isn't HTTPS, or inline data over the size limits.
    static func check(_ state: DecisionState) throws {
        if state.attachments.isEmpty,
            try state.promptText().trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            throw DecisionError.unsupportedState("Gemini does not accept empty input.")
        }

        var inlineBytes = 0
        for attachment in state.attachments {
            let mimeType = mimeTypeEssence(attachment.mimeType)
            guard supportedMIMETypes[attachment.kind]?.contains(mimeType) == true else {
                throw DecisionError.unsupportedState(
                    "Gemini does not accept \(attachment.kind.rawValue) attachments "
                        + "of type \"\(attachment.mimeType)\"."
                )
            }
            switch attachment.source {
            case .data(let data, _):
                guard !data.isEmpty else {
                    throw DecisionError.unsupportedState(
                        "Gemini does not accept an empty \(attachment.kind.rawValue) attachment."
                    )
                }
                if mimeType == "application/pdf", data.count > maximumInlinePDFBytes {
                    throw DecisionError.unsupportedState(
                        "Gemini accepts inline PDF documents of at most 50 MB, not \(data.count) bytes."
                    )
                }
                inlineBytes += data.count
            case .url(let url, _):
                guard url.scheme?.lowercased() == "https" else {
                    throw DecisionError.unsupportedState(
                        "Gemini reads attachment URLs over HTTPS only. "
                            + "Pass the bytes of a local file as data."
                    )
                }
            }
        }
        if inlineBytes > maximumInlineBytes {
            throw DecisionError.unsupportedState(
                "Gemini accepts at most 100 MB of inline attachment data in one request, not \(inlineBytes) bytes."
            )
        }
    }

    /// Returns the type and subtype of a MIME type in lowercase,
    /// without parameters such as `rate=16000`.
    static func mimeTypeEssence(_ mimeType: String) -> String {
        let essence = mimeType.split(separator: ";", maxSplits: 1, omittingEmptySubsequences: false).first ?? ""
        return essence.trimmingCharacters(in: .whitespaces).lowercased()
    }

    /// Returns the MIME type to send:
    /// the type and subtype in lowercase, followed by any parameters unchanged.
    ///
    /// For example, `audio/L16; rate=16000` becomes `audio/l16; rate=16000`.
    static func normalizedMIMEType(_ mimeType: String) -> String {
        let parts = mimeType.split(separator: ";", maxSplits: 1, omittingEmptySubsequences: false)
        let essence = mimeTypeEssence(mimeType)
        guard parts.count == 2 else { return essence }
        return essence + ";" + parts[1]
    }

    /// Checks a batch against the limits of the Gemini Decisions API.
    ///
    /// The session already checks the largest number of questions, options, and levels
    /// through ``capabilities``.
    /// This method checks the number of questions again
    /// for callers that use the executor directly.
    /// The executor calls it after it checks the state,
    /// so a request with an invalid state and too many questions throws the state's error.
    ///
    /// - Throws: ``DecisionError/unsupportedQuestion(index:reason:)``
    ///   for the first question that the API would reject.
    static func check(_ questions: [Question]) throws {
        if questions.count > maximumQuestions {
            throw DecisionError.unsupportedQuestion(
                index: maximumQuestions,
                reason: "Gemini accepts at most \(maximumQuestions) questions in one request, not \(questions.count)."
            )
        }
        for (index, question) in questions.enumerated() {
            switch question {
            case .binary:
                break
            case .choice(let question):
                let options = question.options
                guard options.count >= 2 else {
                    throw DecisionError.unsupportedQuestion(
                        index: index,
                        reason: "Gemini needs at least 2 choice options, not \(options.count)."
                    )
                }
                for option in options {
                    if let reason = invalidOptionNameReason(option.name) {
                        throw DecisionError.unsupportedQuestion(index: index, reason: reason)
                    }
                }
            case .score(let question):
                if question.levels.contains(where: { $0.text.isEmpty }) {
                    throw DecisionError.unsupportedQuestion(
                        index: index,
                        reason: "Gemini does not accept an empty score level."
                    )
                }
            }
        }
    }

    /// Returns why the API would reject an option name, or `nil` if it accepts the name.
    ///
    /// An option name must have 1 to 128 characters.
    /// It must not start or end with whitespace,
    /// and it must not contain control characters or spaces other than the ASCII space.
    ///
    /// This check counts Unicode scalars as characters.
    /// A scalar has at most 4 UTF-8 bytes,
    /// so a name that passes also meets Gemini's limit of 512 UTF-8 bytes.
    static func invalidOptionNameReason(_ name: String) -> String? {
        let length = name.unicodeScalars.count
        guard (1 ... maximumOptionNameLength).contains(length) else {
            return "Gemini accepts option names of 1 to \(maximumOptionNameLength) characters, not \(length)."
        }
        if let first = name.unicodeScalars.first, let last = name.unicodeScalars.last,
            first.properties.isWhitespace || last.properties.isWhitespace
        {
            return "The option name \"\(name)\" starts or ends with whitespace."
        }
        for scalar in name.unicodeScalars {
            if scalar.properties.generalCategory == .control {
                return "An option name contains a control character."
            }
            if scalar != " " && scalar.properties.isWhitespace {
                return "The option name \"\(name)\" contains a space other than the ASCII space."
            }
        }
        return nil
    }

    /// Sends a request and returns the decoded response.
    ///
    /// Eligible HTTP failures are retried according to ``retryPolicy``.
    private func send(_ request: GeminiRequest) async throws -> GeminiResponse {
        guard let apiKey = tokenProvider(), !apiKey.isEmpty else {
            throw DecisionError.missingCredentials
        }

        let url = baseURL.appendingPathComponent("v1beta").appendingPathComponent("decisions")
        let body: Data
        do {
            body = try request.data()
        } catch let error as DecisionError {
            // The encoder rejects a state that the model can't read.
            throw error
        } catch {
            throw DecisionError.encodingFailed(error)
        }
        let headers = ["x-goog-api-key": apiKey]

        return try await retryPolicy.run {
            let data: Data
            do {
                (data, _) = try await urlSession.send(.post, url: url, headers: headers, body: body)
            } catch let error as DecisionError {
                throw Self.error(error)
            }
            do {
                return try JSONDecoder().decode(GeminiResponse.self, from: data)
            } catch {
                throw DecisionError.decodingFailed(error)
            }
        }
    }

    /// Maps an error from the shared HTTP code to a Gemini decision error.
    ///
    /// Gemini reports a blocked input as HTTP 400
    /// with a string error code, such as `safety`.
    /// That error becomes ``DecisionError/guardrailViolation(reason:message:)``,
    /// with the kind ``DecisionError/Kind/guardrailViolation``
    /// and the response and body.
    /// Any other error is returned unchanged.
    static func error(_ error: DecisionError) -> DecisionError {
        if error.response?.status.code == 400, let data = error.body,
            let body = try? JSONDecoder().decode(GeminiErrorBody.self, from: data),
            let reason = body.error?.code,
            blockReasons.contains(reason)
        {
            let blocked = DecisionError.guardrailViolation(reason: reason, message: body.error?.message)
            return DecisionError(
                kind: blocked.kind,
                message: blocked.message,
                reason: reason,
                response: error.response,
                body: error.body
            )
        }
        return error
    }

    /// The error codes and block reasons that Gemini documents for a blocked input.
    static let blockReasons: Set<String> = [
        "safety",
        "other",
        "blocklist",
        "prohibited_content",
        "image_safety",
        "content_blocked",
    ]
}

// MARK: - Custom options

extension GeminiDecisionModel {
    /// The resolution at which Gemini reads an image, a video, or a PDF document.
    ///
    /// A higher resolution uses more input tokens.
    /// Google documents `medium` as the default for PDF documents.
    /// Google's guide shows `ultra_high` only for images,
    /// and Gemini rejects it for a PDF document with HTTP 400.
    #if hasAttribute(nonexhaustive)
        @nonexhaustive
    #endif
    public enum MediaResolution: String, Hashable, Sendable, CaseIterable {
        /// A low resolution, which uses the fewest tokens.
        case low

        /// A medium resolution.
        case medium

        /// A high resolution.
        case high

        /// The highest resolution.
        ///
        /// This client sends it for images only.
        case ultraHigh = "ultra_high"
    }

    /// Request options for a Gemini decision model.
    ///
    /// Set them with ``DecisionOptions/subscript(custom:)``.
    /// A resolution applies to every attachment of its kind in the request.
    /// A `nil` resolution sends no `resolution` field,
    /// so Gemini uses its default.
    /// There is no audio resolution,
    /// because Gemini rejects a `resolution` field on an audio block with HTTP 400.
    public struct CustomOptions: CustomDecisionOptions {
        /// The resolution for image attachments.
        public var imageResolution: MediaResolution?

        /// The resolution for video attachments.
        ///
        /// This client rejects ``MediaResolution/ultraHigh`` for video,
        /// because Google's guide shows it only for images.
        /// Whether Gemini accepts it for video is not verified.
        public var videoResolution: MediaResolution?

        /// The resolution for PDF document attachments.
        ///
        /// Gemini rejects ``MediaResolution/ultraHigh`` for documents with HTTP 400,
        /// so this client rejects it before it sends a request.
        public var documentResolution: MediaResolution?

        /// Creates request options.
        ///
        /// - Parameters:
        ///   - imageResolution: The resolution for image attachments.
        ///   - videoResolution: The resolution for video attachments.
        ///   - documentResolution: The resolution for PDF document attachments.
        public init(
            imageResolution: MediaResolution? = nil,
            videoResolution: MediaResolution? = nil,
            documentResolution: MediaResolution? = nil
        ) {
            self.imageResolution = imageResolution
            self.videoResolution = videoResolution
            self.documentResolution = documentResolution
        }

        /// Returns the resolution to send for an attachment of a kind,
        /// or `nil` to send none.
        func resolution(for kind: DecisionState.Attachment.Kind) -> MediaResolution? {
            switch kind {
            case .image: imageResolution
            case .video: videoResolution
            case .document: documentResolution
            case .audio: nil
            }
        }

        /// Checks the options against the attachments that a request sends.
        ///
        /// Only the resolution of a kind that the request sends is checked,
        /// so an option for an absent kind has no effect.
        ///
        /// - Parameter attachments: The attachments in the request's state.
        /// - Throws: ``DecisionError`` with the kind ``DecisionError/Kind/unsupportedOption``
        ///   if the request sends a video or a document
        ///   and its resolution is ``MediaResolution/ultraHigh``.
        func check(_ attachments: [DecisionState.Attachment]) throws {
            let kinds = Set(attachments.map(\.kind))
            if kinds.contains(.video), videoResolution == .ultraHigh {
                // Google's guide shows ultra_high only for images.
                // This client's restriction for video is not verified with Gemini.
                throw DecisionError.unsupportedOption(
                    "This client sends the ultra_high resolution for images only, not video."
                )
            }
            if kinds.contains(.document), documentResolution == .ultraHigh {
                throw DecisionError.unsupportedOption(
                    "Gemini does not support the ultra_high resolution for documents; "
                        + "use low, medium, or high."
                )
            }
        }
    }
}

// MARK: - Wire format

/// A batch decision request in the Gemini Decisions API wire format.
///
/// The questions are keyed by their positions, in batch order,
/// and a choice question's options are in the question's order.
/// Other object keys are sorted,
/// so the same request always has the same bytes.
struct GeminiRequest {
    /// The model identifier.
    var model: String

    /// The input that every question is about.
    var input: GeminiInput

    /// The questions, in batch order.
    var questions: [SystemOneQuestion]

    /// Returns the request body.
    func data() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let json = OrderedJSON.sortedObject([
            "model": .value(model),
            "input": .value(input),
            "questions": try SystemOneQuestion.keyedByPosition(questions),
        ])
        return try json.data(using: encoder)
    }
}

/// The input of a Gemini Decisions API request:
/// a string, or an array of content blocks.
enum GeminiInput: Encodable, Equatable {
    case text(String)
    case blocks([Block])

    /// A content block.
    enum Block: Encodable, Equatable {
        case text(String)
        case media(
            type: String,
            source: DecisionState.Attachment.Source,
            resolution: GeminiDecisionModel.MediaResolution? = nil
        )

        private enum CodingKeys: String, CodingKey {
            case type
            case text
            case data
            case uri
            case mimeType = "mime_type"
            case resolution
        }

        func encode(to encoder: any Encoder) throws {
            var container = encoder.container(keyedBy: CodingKeys.self)
            switch self {
            case .text(let text):
                try container.encode("text", forKey: .type)
                try container.encode(text, forKey: .text)
            case .media(let type, let source, let resolution):
                try container.encode(type, forKey: .type)
                try container.encodeIfPresent(resolution?.rawValue, forKey: .resolution)
                switch source {
                case .data(let data, let mimeType):
                    try container.encode(data.base64EncodedString(), forKey: .data)
                    try container.encode(GeminiDecisionModel.normalizedMIMEType(mimeType), forKey: .mimeType)
                case .url(let url, let mimeType):
                    try container.encode(url.absoluteString, forKey: .uri)
                    try container.encode(GeminiDecisionModel.normalizedMIMEType(mimeType), forKey: .mimeType)
                }
            }
        }
    }

    /// Creates the input for a state.
    ///
    /// A state without attachments is a string.
    /// A state with attachments is an array of content blocks,
    /// with adjacent text segments joined by a newline into one block
    /// and empty text segments left out.
    /// An image, video, or document block has the resolution
    /// that `options` sets for its kind, if any.
    init(_ state: DecisionState, options: GeminiDecisionModel.CustomOptions = .init()) throws {
        guard case .segments(let segments) = state, !state.attachments.isEmpty else {
            self = .text(try state.promptText())
            return
        }
        self = .blocks(
            DecisionState.Segment.joiningAdjacentText(segments).map { segment in
                switch segment {
                case .text(let text):
                    return .text(text)
                case .attachment(let attachment):
                    return .media(
                        type: attachment.kind.rawValue,
                        source: attachment.source,
                        resolution: options.resolution(for: attachment.kind)
                    )
                }
            }
        )
    }

    func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .text(let text):
            try container.encode(text)
        case .blocks(let blocks):
            try container.encode(blocks)
        }
    }
}

/// A batch decision response in the Gemini Decisions API wire format.
struct GeminiResponse: Decodable {
    /// The identifier of the model that answered, if the response includes it.
    var model: String?

    /// The answers, keyed by question identifier.
    var answers: [String: SystemOneAnswer]

    /// Token usage for the request.
    var usage: Usage?

    /// Feedback about the input, present when the input was blocked.
    var promptFeedback: GeminiPromptFeedback?

    /// The fields that the response does not read,
    /// as ``DecisionSession/Response/metadata`` describes.
    var metadata: [String: JSONValue]

    struct Usage: Decodable {
        var inputTokenCount: Int?
        var outputTokenCount: Int?

        /// The input tokens for each modality, keyed by the modality string that Gemini sends,
        /// such as `text`, `image`, or `audio`.
        ///
        /// Gemini counts the tokens of a PDF document as `image`.
        /// The dictionary is empty if the breakdown is missing or invalid,
        /// including a breakdown with an entry that has no integer count,
        /// so that a count that Gemini omits is never read as zero.
        var inputTokenCountsByModality: [String: Int]

        /// One entry of the breakdown.
        private struct ModalityCount: Decodable {
            var modality: String
            var tokens: Int
        }

        enum CodingKeys: String, CodingKey, CaseIterable {
            case inputTokenCount = "total_input_tokens"
            case outputTokenCount = "total_output_tokens"
            case inputTokenCountsByModality = "input_tokens_by_modality"
        }

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            inputTokenCount = try container.decodeIfPresent(Int.self, forKey: .inputTokenCount)
            outputTokenCount = try container.decodeIfPresent(Int.self, forKey: .outputTokenCount)
            // The breakdown is informational,
            // so a malformed one must not fail the response,
            // which would hide the answers or a blocked input.
            let entries = try? container.decodeIfPresent([ModalityCount].self, forKey: .inputTokenCountsByModality)
            inputTokenCountsByModality = Self.counts(entries ?? [])
        }

        /// The usage for a response.
        var sessionUsage: DecisionSession.Usage {
            DecisionSession.Usage(
                inputTokenCount: inputTokenCount,
                outputTokenCount: outputTokenCount,
                inputTokenCountsByModality: inputTokenCountsByModality
            )
        }

        /// Returns the token counts for each modality,
        /// adding the counts of a repeated modality,
        /// or an empty dictionary if a count is negative or the sum overflows.
        ///
        /// Gemini sends one entry for each modality,
        /// but the client does not rely on it.
        private static func counts(_ entries: [ModalityCount]) -> [String: Int] {
            var counts: [String: Int] = [:]
            for entry in entries {
                guard entry.tokens >= 0 else { return [:] }
                let (sum, overflow) = counts[entry.modality, default: 0].addingReportingOverflow(entry.tokens)
                guard !overflow else { return [:] }
                counts[entry.modality] = sum
            }
            return counts
        }
    }

    private enum CodingKeys: String, CodingKey, CaseIterable {
        case model
        case answers
        case usage
        case promptFeedback = "prompt_feedback"
    }

    init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        model = try container.decodeIfPresent(String.self, forKey: .model)
        promptFeedback = try container.decodeIfPresent(GeminiPromptFeedback.self, forKey: .promptFeedback)
        usage = try container.decodeIfPresent(Usage.self, forKey: .usage)
        // A blocked input can come back with no answers.
        if promptFeedback?.blockReason != nil {
            answers = (try? container.decodeIfPresent([String: SystemOneAnswer].self, forKey: .answers)) ?? [:]
        } else {
            answers = try container.decode([String: SystemOneAnswer].self, forKey: .answers)
        }
        metadata = ResponseMetadata.unread(
            from: decoder,
            topLevelKeys: Set(CodingKeys.allCases.map(\.rawValue)),
            usageKeys: Set(Usage.CodingKeys.allCases.map(\.rawValue))
        )
    }
}

/// Feedback about the input of a Gemini Decisions API request.
struct GeminiPromptFeedback: Decodable {
    /// Why the input was blocked, such as `safety`, or `nil` if it was not blocked.
    var blockReason: String?

    /// A description of why the input was blocked.
    var blockReasonMessage: String?

    private enum CodingKeys: String, CodingKey {
        case blockReason = "block_reason"
        case blockReasonMessage = "block_reason_message"
    }
}

/// An error response body from the Gemini Decisions API.
struct GeminiErrorBody: Decodable {
    struct Detail: Decodable {
        /// The error code, if it is a string.
        ///
        /// A blocked input has a string code, such as `safety`.
        /// A numeric code decodes as `nil`.
        var code: String?

        var message: String?

        private enum CodingKeys: String, CodingKey {
            case code
            case message
        }

        init(from decoder: any Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            code = try? container.decodeIfPresent(String.self, forKey: .code)
            message = try? container.decodeIfPresent(String.self, forKey: .message)
        }
    }

    var error: Detail?
}
