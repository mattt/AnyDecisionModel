import Foundation
import HTTPTypes

/// A set of decisions about one immutable state.
///
/// Create a session with a model and a state, then ask questions.
/// Questions are independent: answers never become history for later questions.
///
/// A session sends its ``options`` with every request.
/// To use other options for one call, pass `options:` to that call.
/// The value replaces the session's options for the call;
/// the two values are not merged.
/// Each method that takes `options:` has an overload without it,
/// with the signature of version 0.9,
/// which uses the session's options.
/// The overloads with `options:` are disfavored,
/// so a reference to a method without a type annotation,
/// such as `session.score`, resolves to the version 0.9 signature.
///
/// ```swift
/// let model = MLXDecisionModel(modelID: "mlx-community/Qwen3-4B-Instruct-2507-4bit")
/// let session = DecisionSession(model: model, state: .text(ticket))
///
/// let urgent = try await session.probability(of: "Does this convey urgency?")
/// let team = try await session.choice("Which team?", from: Department.self)
/// ```
public final class DecisionSession: Sendable {
    /// The model that answers the questions.
    public let model: any DecisionModel

    /// The state that every question is about.
    public let state: DecisionState

    /// The options that the session sends with each request
    /// that does not pass its own options.
    public let options: DecisionOptions

    private let executor: any DecisionModelExecutor

    /// Creates a session with options.
    ///
    /// - Parameters:
    ///   - model: The model that answers the questions.
    ///   - state: The state that every question is about.
    ///   - options: The options to send with each request
    ///     that does not pass its own options.
    @_disfavoredOverload
    public init(model: any DecisionModel, state: DecisionState, options: DecisionOptions) {
        self.model = model
        self.state = state
        self.options = options
        self.executor = model.makeExecutor()
    }

    /// Creates a session with default options.
    ///
    /// - Parameters:
    ///   - model: The model that answers the questions.
    ///   - state: The state that every question is about.
    public convenience init(model: any DecisionModel, state: DecisionState) {
        self.init(model: model, state: state, options: DecisionOptions())
    }

    /// Checks a batch against the model's capabilities,
    /// and checks that each question is well formed before its limits.
    ///
    /// - Throws: ``DecisionError/unsupportedState(_:)``,
    ///   ``DecisionError/invalidQuestion(index:reason:)``,
    ///   or ``DecisionError/unsupportedQuestion(index:reason:)``
    ///   for the first problem found.
    ///   A question without an identifier has its position, as a decimal string,
    ///   as its identifier,
    ///   and a question whose identifier an earlier question has is invalid.
    private func validate(_ questions: [Question]) throws {
        var identifiers = Set<String>()
        try model.capabilities.validate(
            questions,
            about: state,
            modelDescription: String(describing: type(of: model))
        ) { question, index in
            try question.validate(index: index)
            let id = question.id ?? String(index)
            if !identifiers.insert(id).inserted {
                throw DecisionError.invalidQuestion(
                    index: index,
                    reason: "The identifier \"\(id)\" occurs more than once."
                )
            }
        }
    }

    /// Loads the model and precomputes work for the state.
    ///
    /// Calling this method is optional.
    /// It moves loading cost out of the first question.
    ///
    /// - Throws: ``DecisionError/unsupportedState(_:)``
    ///   if the state exceeds a limit in the model's ``DecisionModel/capabilities``,
    ///   before the model loads.
    public func prewarm() async throws {
        try validate([])
        try await executor.prewarm(for: state)
    }

    /// Answers a batch of independent questions with the session's options.
    ///
    /// The session checks the batch against the model's ``DecisionModel/capabilities``
    /// before it asks the model to do any work.
    ///
    /// A problem that belongs to one question,
    /// such as a refusal or a malformed answer,
    /// fails only that question's ``Decision``.
    ///
    /// - Parameter questions: The questions.
    /// - Returns: A response with one decision for each question, in the order of the questions.
    /// - Throws: ``DecisionError`` if a question is invalid, the batch exceeds a limit,
    ///   the backend fails,
    ///   or the response does not have one decision for each question,
    ///   or `CancellationError` if the task is cancelled.
    ///   A remote backend throws the URL session's `URLError`
    ///   for a request that fails on the way or is cancelled while it is sent.
    ///   A backend can also throw its own error for an option that it rejects.
    public func decide(_ questions: [Question]) async throws -> Response {
        try await decide(questions, options: options)
    }

    /// Answers a batch of independent questions with options for this request.
    ///
    /// The session checks the batch against the model's ``DecisionModel/capabilities``
    /// before it asks the model to do any work.
    ///
    /// A problem that belongs to one question,
    /// such as a refusal or a malformed answer,
    /// fails only that question's ``Decision``.
    ///
    /// - Parameters:
    ///   - questions: The questions.
    ///   - options: The options for this request.
    ///     They replace the session's ``options``; the two are not merged.
    /// - Returns: A response with one decision for each question, in the order of the questions.
    ///   Each choice answer lists its outcomes in the order of the question's options,
    ///   and each score answer holds the question's levels.
    /// - Throws: ``DecisionError`` if a question is invalid, the batch exceeds a limit,
    ///   the backend fails,
    ///   or the response does not have one decision for each question,
    ///   or `CancellationError` if the task is cancelled.
    ///   A remote backend throws the URL session's `URLError`
    ///   for a request that fails on the way or is cancelled while it is sent.
    ///   A backend can also throw its own error for an option that it rejects.
    @_disfavoredOverload
    public func decide(_ questions: [Question], options: DecisionOptions) async throws -> Response {
        try validate(questions)
        guard !questions.isEmpty else {
            return Response(modelID: model.modelID, decisions: [])
        }
        try Task.checkCancellation()
        let request = DecisionRequest(state: state, questions: questions, options: options)
        var response = try await executor.decide(request)
        try response.complete(for: questions)
        return response
    }

    /// Answers one question with the session's options.
    ///
    /// - Parameter question: The question.
    /// - Returns: The answer.
    /// - Throws: ``DecisionError`` if the question is invalid, the backend fails,
    ///   or the question's decision fails, for example with a refusal,
    ///   or `CancellationError` if the task is cancelled.
    ///   A remote backend throws the URL session's `URLError`
    ///   for a request that fails on the way or is cancelled while it is sent.
    public func decide(_ question: Question) async throws -> Answer {
        try await decide(question, options: options)
    }

    /// Answers one question with options for this request.
    ///
    /// - Parameters:
    ///   - question: The question.
    ///   - options: The options for this request.
    ///     They replace the session's ``options``; the two are not merged.
    /// - Returns: The answer.
    /// - Throws: ``DecisionError`` if the question is invalid, the backend fails,
    ///   or the question's decision fails, for example with a refusal,
    ///   or `CancellationError` if the task is cancelled.
    ///   A remote backend throws the URL session's `URLError`
    ///   for a request that fails on the way or is cancelled while it is sent.
    @_disfavoredOverload
    public func decide(_ question: Question, options: DecisionOptions) async throws -> Answer {
        try await decide([question], options: options).decisions[0].answer
    }

    /// Returns the probability that the answer to a yes-or-no question is "yes",
    /// with the session's options.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - criteria: Optional descriptions of true and false answers.
    public func probability(of instructions: String, criteria: BinaryCriteria? = nil) async throws -> Double {
        try await probability(of: instructions, criteria: criteria, options: options)
    }

    /// Returns the probability that the answer to a yes-or-no question is "yes",
    /// with options for this request.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - criteria: Optional descriptions of true and false answers.
    ///   - options: The options for this request.
    ///     They replace the session's ``options``; the two are not merged.
    @_disfavoredOverload
    public func probability(
        of instructions: String,
        criteria: BinaryCriteria? = nil,
        options: DecisionOptions
    ) async throws -> Double {
        try await binary(instructions, criteria: criteria, options: options).probability
    }

    /// Answers a yes-or-no question with the session's options.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - criteria: Optional descriptions of true and false answers.
    /// - Returns: The probability of "yes" and, if the backend reports one, the confidence.
    public func binary(_ instructions: String, criteria: BinaryCriteria? = nil) async throws -> Binary {
        try await binary(instructions, criteria: criteria, options: options)
    }

    /// Answers a yes-or-no question with options for this request.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - criteria: Optional descriptions of true and false answers.
    ///   - options: The options for this request.
    ///     They replace the session's ``options``; the two are not merged.
    /// - Returns: The probability of "yes" and, if the backend reports one, the confidence.
    @_disfavoredOverload
    public func binary(
        _ instructions: String,
        criteria: BinaryCriteria? = nil,
        options: DecisionOptions
    ) async throws -> Binary {
        let answer = try await decide(.binary(instructions: instructions, criteria: criteria), options: options)
        guard case .binary(let binary) = answer else {
            throw DecisionError.invalidResponse("Expected a binary answer.")
        }
        return binary
    }

    /// Selects one case of an enumeration, with the session's options.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - type: The option type. It defaults to the inferred result type.
    ///     It needs at least two cases.
    public func choice<Option: Choosable>(
        _ instructions: String,
        from type: Option.Type = Option.self
    ) async throws -> Choice<Option> {
        try await choice(instructions, from: type, options: options)
    }

    /// Selects one case of an enumeration, with options for this request.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - type: The option type. It defaults to the inferred result type.
    ///     It needs at least two cases.
    ///   - options: The options for this request.
    ///     They replace the session's ``options``; the two are not merged.
    @_disfavoredOverload
    public func choice<Option: Choosable>(
        _ instructions: String,
        from type: Option.Type = Option.self,
        options: DecisionOptions
    ) async throws -> Choice<Option> {
        let cases = Array(Option.allCases)
        return try await choice(
            instructions,
            choiceOptions: cases.map { ChoiceOption($0.optionName, description: $0.optionDescription) },
            values: cases,
            options: options
        )
    }

    /// Selects one option from a set defined at run time, with the session's options.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - choiceOptions: The options to choose from, in display order.
    ///     A choice needs at least two options.
    public func choice(_ instructions: String, from choiceOptions: [ChoiceOption]) async throws -> Choice<String> {
        try await choice(instructions, from: choiceOptions, options: options)
    }

    /// Selects one option from a set defined at run time, with options for this request.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - choiceOptions: The options to choose from, in display order.
    ///     A choice needs at least two options.
    ///   - options: The options for this request.
    ///     They replace the session's ``options``; the two are not merged.
    @_disfavoredOverload
    public func choice(
        _ instructions: String,
        from choiceOptions: [ChoiceOption],
        options: DecisionOptions
    ) async throws -> Choice<String> {
        try await choice(
            instructions,
            choiceOptions: choiceOptions,
            values: choiceOptions.map(\.name),
            options: options
        )
    }

    /// Selects one value from a set defined at run time, with the session's options.
    ///
    /// Each value is paired with the option that the model reads.
    /// Use this method for values that are not strings, such as `true` and `false`,
    /// or for option names that differ from the values.
    ///
    /// ```swift
    /// let answer = try await session.choice(
    ///     "Should we refund the order?",
    ///     from: [
    ///         (value: true, option: ChoiceOption("refund")),
    ///         (value: false, option: ChoiceOption("decline")),
    ///     ]
    /// )
    /// ```
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - choiceOptions: The values and their options, in display order.
    ///     A choice needs at least two options,
    ///     and the values must be distinct.
    /// - Throws: ``DecisionError/invalidQuestion(index:reason:)``
    ///   if two values are equal,
    ///   or another ``DecisionError`` if the question is invalid or the backend fails.
    @_disfavoredOverload
    public func choice<Option: Hashable & Sendable>(
        _ instructions: String,
        from choiceOptions: [(value: Option, option: ChoiceOption)]
    ) async throws -> Choice<Option> {
        try await choice(instructions, from: choiceOptions, options: options)
    }

    /// Selects one value from a set defined at run time, with options for this request.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - choiceOptions: The values and their options, in display order.
    ///     A choice needs at least two options,
    ///     and the values must be distinct.
    ///   - options: The options for this request.
    ///     They replace the session's ``options``; the two are not merged.
    /// - Throws: ``DecisionError/invalidQuestion(index:reason:)``
    ///   if two values are equal,
    ///   or another ``DecisionError`` if the question is invalid or the backend fails.
    @_disfavoredOverload
    public func choice<Option: Hashable & Sendable>(
        _ instructions: String,
        from choiceOptions: [(value: Option, option: ChoiceOption)],
        options: DecisionOptions
    ) async throws -> Choice<Option> {
        // `Choice.probability(of:)` returns the first match,
        // so two equal values would hide the second probability.
        var seen = Set<Option>()
        for (value, option) in choiceOptions where !seen.insert(value).inserted {
            throw DecisionError.invalidQuestion(
                index: 0,
                reason: "The option \"\(option.name)\" has the same value as an earlier option."
            )
        }
        return try await choice(
            instructions,
            choiceOptions: choiceOptions.map(\.option),
            values: choiceOptions.map(\.value),
            options: options
        )
    }

    /// Places the state on an ordinal scale, with the session's options.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - levels: Level labels, from lowest to highest.
    public func score(_ instructions: String, levels: [String]) async throws -> Score {
        try await score(instructions, levels: levels, options: options)
    }

    /// Places the state on an ordinal scale, with options for this request.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - levels: Level labels, from lowest to highest.
    ///   - options: The options for this request.
    ///     They replace the session's ``options``; the two are not merged.
    @_disfavoredOverload
    public func score(
        _ instructions: String,
        levels: [String],
        options: DecisionOptions
    ) async throws -> Score {
        try await score(instructions, levels: levels.map { ScoreLevel($0) }, options: options)
    }

    /// Places the state on an ordinal scale
    /// with levels that can have descriptions,
    /// with the session's options.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - levels: The levels, from lowest to highest.
    @_disfavoredOverload
    public func score(_ instructions: String, levels: [ScoreLevel]) async throws -> Score {
        try await score(instructions, levels: levels, options: options)
    }

    /// Places the state on an ordinal scale
    /// with levels that can have descriptions,
    /// with options for this request.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - levels: The levels, from lowest to highest.
    ///   - options: The options for this request.
    ///     They replace the session's ``options``; the two are not merged.
    //
    // The levels are generic, not `[ScoreLevel]`,
    // so that an empty array literal and a reference without a type annotation
    // select the `[String]` overload, as in version 0.11.
    @_disfavoredOverload
    public func score(
        _ instructions: String,
        levels: some Collection<ScoreLevel>,
        options: DecisionOptions
    ) async throws -> Score {
        let question = Question.score(ScoreQuestion(instructions: instructions, levels: Array(levels)))
        let answer = try await decide(question, options: options)
        guard case .score(let score) = answer else {
            throw DecisionError.invalidResponse("Expected a score answer.")
        }
        return score
    }

    /// Asks a choice question and pairs each option with a typed value.
    private func choice<Option: Hashable & Sendable>(
        _ instructions: String,
        choiceOptions: [ChoiceOption],
        values: [Option],
        options: DecisionOptions
    ) async throws -> Choice<Option> {
        let answer = try await decide(.choice(instructions: instructions, options: choiceOptions), options: options)
        guard case .choice(let choice) = answer else {
            throw DecisionError.invalidResponse("Expected a choice answer.")
        }
        // The session orders the distribution as the options, so the values line up.
        return try choice.map(to: values)
    }
}

extension DecisionSession {
    /// The result of one question in a batch:
    /// an answer, or the error that belongs to that question.
    ///
    /// A backend creates a decision for each question, in the order of the questions.
    /// The session then checks each answer against its question,
    /// sets ``id``,
    /// and sets the ``DecisionError/questionIndex`` of a failed decision's error.
    ///
    /// Two decisions are equal if their identifiers, diagnostics, and results are equal.
    /// Two failures are equal if their errors have the same
    /// ``DecisionError/kind``, ``DecisionError/message``, ``DecisionError/questionIndex``,
    /// ``DecisionError/reason``, ``DecisionError/response``, and ``DecisionError/body``.
    /// Two responses are the same if they have the same status
    /// and the same values for each header name, in the same order.
    /// The order of headers with different names
    /// and each header's indexing strategy are ignored.
    /// The comparison ignores ``DecisionError/underlyingError``,
    /// which can hold any error,
    /// but a message that includes the underlying error's text still differs.
    ///
    /// ```swift
    /// let response = try await session.decide(questions)
    /// for decision in response.decisions {
    ///     switch decision.result {
    ///     case .success(let answer): print(decision.id, answer)
    ///     case .failure(let error): print(decision.id, error.kind)
    ///     }
    /// }
    /// ```
    public struct Decision: Hashable, Sendable, Identifiable {
        /// The identifier of the question:
        /// the question's own identifier,
        /// or its position in the batch as a decimal string, such as `"0"`.
        ///
        /// The session sets this value.
        /// A decision that a backend creates has an empty identifier until then.
        public var id: String

        /// The answer, or the error that belongs to this question,
        /// such as a refusal or a malformed answer.
        public var result: Result<Answer, DecisionError>

        /// Local diagnostics for the answer,
        /// or `nil` if the backend reports none.
        public var diagnostics: Diagnostics?

        /// Creates a decision.
        ///
        /// - Parameters:
        ///   - result: The answer, or the error that belongs to the question.
        ///   - diagnostics: Local diagnostics for the answer, if the backend reports any.
        public init(_ result: Result<Answer, DecisionError>, diagnostics: Diagnostics? = nil) {
            self.id = ""
            self.result = result
            self.diagnostics = diagnostics
        }

        /// The answer.
        ///
        /// - Throws: The decision's ``DecisionError`` if the question failed.
        public var answer: Answer {
            get throws { try result.get() }
        }

        public static func == (lhs: Self, rhs: Self) -> Bool {
            lhs.comparison == rhs.comparison
        }

        public func hash(into hasher: inout Hasher) {
            hasher.combine(comparison)
        }

        /// The fields of a failure that two decisions compare:
        /// every field of ``DecisionError`` except ``DecisionError/underlyingError``.
        private struct Failure: Error, Hashable {
            var kind: DecisionError.Kind
            var message: String
            var questionIndex: Int?
            var reason: String?
            var response: ResponseFields?
            var body: Data?

            init(_ error: DecisionError) {
                kind = error.kind
                message = error.message
                questionIndex = error.questionIndex
                reason = error.reason
                response = error.response.map(ResponseFields.init)
                body = error.body
            }
        }

        /// The fields of an HTTP response that two failures compare.
        ///
        /// `HTTPResponse` compares and hashes its header fields in ways that disagree:
        /// its equality ignores each field's indexing strategy at matching positions,
        /// but its hash includes it,
        /// and its equality of reordered fields compares whole fields.
        /// This value holds the pseudo-header fields
        /// and the bytes of each header value by name, in the order they appear,
        /// so that the order of different names and the indexing strategy are ignored.
        private struct ResponseFields: Hashable {
            var pseudoHeaderFields: HTTPResponse.PseudoHeaderFields
            var headerValues: [HTTPField.Name: [Data]]

            init(_ response: HTTPResponse) {
                pseudoHeaderFields = response.pseudoHeaderFields
                var headerValues: [HTTPField.Name: [Data]] = [:]
                for field in response.headerFields {
                    headerValues[field.name, default: []].append(field.withUnsafeBytesOfValue { Data($0) })
                }
                self.headerValues = headerValues
            }
        }

        /// The value that equality and hashing use.
        ///
        /// It is computed on each use,
        /// so that it always matches the public ``result``.
        private struct Comparison: Hashable {
            var id: String
            var result: Result<Answer, Failure>
            var diagnostics: Diagnostics?
        }

        private var comparison: Comparison {
            Comparison(id: id, result: result.mapError(Failure.init), diagnostics: diagnostics)
        }
    }

    /// The result of a batch of decision questions.
    ///
    /// A response holds one ``Decision`` for each question, in the order of the questions.
    /// A problem that belongs to one question,
    /// such as a refusal or a malformed answer,
    /// fails only that question's decision.
    /// A problem with the whole request throws from `decide(_:)`.
    ///
    /// ```swift
    /// let response = try await session.decide(questions)
    /// let first = try response.decisions[0].answer  // Throws the first question's error.
    /// let all = try response.answers()               // Throws the first error in the batch.
    /// let team = response[id: "team"]
    /// ```
    ///
    /// Two responses are equal if their model identifiers, decisions, usage, and metadata are equal.
    /// ``Decision`` describes how two failed decisions compare.
    public struct Response: Hashable, Sendable {
        /// The identifier of the model that answered.
        public var modelID: String

        /// One decision for each question, in the order of the questions.
        public var decisions: [Decision]

        /// Token usage for the request.
        public var usage: Usage

        /// Fields of the provider's response that have no typed property, keyed by their wire names.
        ///
        /// The remote backends keep each top-level field that they do not read,
        /// and put the usage fields that ``Usage`` does not hold
        /// in an object under the key `usage`.
        /// A field is left out if its value can't decode as a ``JSONValue``,
        /// such as a number outside the range of `Double`,
        /// or an object or array that contains one.
        /// Local backends leave this empty.
        public var metadata: [String: JSONValue]

        /// Creates a response.
        ///
        /// - Parameters:
        ///   - modelID: The identifier of the model that answered.
        ///   - decisions: One decision for each question, in the order of the questions.
        ///   - usage: Token usage for the request.
        ///   - metadata: Fields of the provider's response that have no typed property.
        public init(
            modelID: String,
            decisions: [Decision],
            usage: Usage = Usage(),
            metadata: [String: JSONValue] = [:]
        ) {
            self.modelID = modelID
            self.decisions = decisions
            self.usage = usage
            self.metadata = metadata
        }

        /// Returns the answers, in the order of the questions.
        ///
        /// - Throws: The error of the first decision that failed.
        public func answers() throws -> [Answer] {
            try decisions.map { try $0.answer }
        }

        /// Returns the decision for the question with an identifier,
        /// or `nil` if no question has it.
        ///
        /// A question without its own identifier has its position, as a decimal string,
        /// as its identifier.
        ///
        /// - Parameter id: The identifier of the question.
        public subscript(id id: String) -> Decision? {
            decisions.first { $0.id == id }
        }
    }

    /// Token usage for a decision request.
    ///
    /// A count is `nil` if the backend does not report it,
    /// so that a missing count is never mistaken for zero.
    public struct Usage: Hashable, Sendable {
        /// The number of input tokens that the backend counted,
        /// or `nil` if the backend did not report it.
        ///
        /// Local models count every prompt token, including tokens reused from a cache.
        public var inputTokenCount: Int?

        /// The number of output tokens,
        /// or `nil` if the backend did not report it.
        ///
        /// Decisions generate no text, so this is usually 0.
        public var outputTokenCount: Int?

        /// The number of input tokens that the backend read from a cache,
        /// or `nil` if the backend did not report it.
        ///
        /// These tokens are included in ``inputTokenCount``.
        /// ``SystemOneDecisionModel`` reads this count from `cached_tokens`.
        /// ``MLXDecisionModel`` and ``MLXHeadDecisionModel``
        /// add the cached token counts of the decisions' diagnostics,
        /// and ``CoreAIDecisionModel`` adds the tokens that the engine reused for each prompt.
        /// If the Core AI engine returns no logits for a prompt,
        /// this count and ``inputTokenCount`` are `nil`.
        /// ``LlamaDecisionModel``, which has no prefix cache, reports 0.
        ///
        /// An ``MLXDecisionModel`` with a Nemotron Decision checkpoint depends on its layout.
        /// With the `.stateSeesOwnQuestion` attention layout,
        /// each read starts with an empty cache, and the count is 0.
        /// With the `.stateSeesNoQuestions` layout,
        /// the count is `nil`,
        /// because ``inputTokenCount`` counts the shared state once,
        /// while each decision's diagnostics count the state as cached.
        public var cachedInputTokenCount: Int?

        /// The number of input tokens for each modality,
        /// keyed by the modality string that the backend sends,
        /// such as `text`, `image`, or `audio`.
        ///
        /// Only ``GeminiDecisionModel`` reports these counts,
        /// and Gemini counts the tokens of a PDF document as `image`.
        /// The dictionary is empty for other backends,
        /// for a response without the counts,
        /// and for a response whose counts are malformed or negative.
        public var inputTokenCountsByModality: [String: Int] = [:]

        /// Creates a usage record.
        ///
        /// - Parameters:
        ///   - inputTokenCount: The number of input tokens, or `nil` if not reported.
        ///   - outputTokenCount: The number of output tokens, or `nil` if not reported.
        public init(inputTokenCount: Int? = nil, outputTokenCount: Int? = nil) {
            self.inputTokenCount = inputTokenCount
            self.outputTokenCount = outputTokenCount
        }

        /// Creates a usage record with input token counts by modality.
        ///
        /// - Parameters:
        ///   - inputTokenCount: The number of input tokens, or `nil` if not reported.
        ///   - outputTokenCount: The number of output tokens, or `nil` if not reported.
        ///   - inputTokenCountsByModality: The number of input tokens for each modality.
        @_disfavoredOverload
        public init(
            inputTokenCount: Int? = nil,
            outputTokenCount: Int? = nil,
            inputTokenCountsByModality: [String: Int] = [:]
        ) {
            self.inputTokenCount = inputTokenCount
            self.outputTokenCount = outputTokenCount
            self.inputTokenCountsByModality = inputTokenCountsByModality
        }

        /// Creates a usage record with a cached input token count.
        ///
        /// - Parameters:
        ///   - inputTokenCount: The number of input tokens, or `nil` if not reported.
        ///   - outputTokenCount: The number of output tokens, or `nil` if not reported.
        ///   - cachedInputTokenCount: The number of input tokens read from a cache,
        ///     or `nil` if not reported.
        ///   - inputTokenCountsByModality: The number of input tokens for each modality.
        @_disfavoredOverload
        public init(
            inputTokenCount: Int? = nil,
            outputTokenCount: Int? = nil,
            cachedInputTokenCount: Int?,
            inputTokenCountsByModality: [String: Int] = [:]
        ) {
            self.inputTokenCount = inputTokenCount
            self.outputTokenCount = outputTokenCount
            self.cachedInputTokenCount = cachedInputTokenCount
            self.inputTokenCountsByModality = inputTokenCountsByModality
        }
    }

    /// Local diagnostics for one answer.
    ///
    /// Each field is `nil` if the backend does not report it.
    public struct Diagnostics: Hashable, Sendable {
        /// The share of next-token probability that falls on the allowed answer tokens,
        /// before normalization.
        ///
        /// A low value means that the model wanted to reply with something else.
        /// It is not a confidence value
        /// and not the probability that the answer is correct.
        /// ``SystemOneDecisionModel`` reads this value from an answer's `label_mass`.
        public var allowedAnswerMass: Double?

        /// The number of prompt tokens read from the session's prefix cache.
        ///
        /// For Core AI models, this is the number of tokens that the engine reused from its cache,
        /// which can include tokens that the prompt shares with the previous prompt after the prefix.
        public var cachedTokenCount: Int?

        /// The number of prompt tokens evaluated for this answer.
        public var evaluatedTokenCount: Int?

        /// The duration attributed to this answer.
        ///
        /// For MLX models, this is an estimate allocated from the request's total
        /// prompt preparation and scoring time, measured with a continuous clock.
        /// Each answer receives a share proportional to its number of prompt evaluations,
        /// including option-order rotations.
        /// The allocation weights each prompt equally, regardless of its length.
        /// The estimate can change when other questions in the request change.
        /// The measured time includes evaluation of the model's output.
        /// It excludes model loading and filling the session's shared prefix cache.
        ///
        /// For Core AI models, this is the time to render and read the answer's prompts,
        /// including option-order rotations,
        /// plus the time that the engine reports for evaluating them.
        /// It excludes model loading, filling the session's prefix cache,
        /// and time spent waiting while the shared engine evaluates prompts for other sessions.
        public var duration: Duration?

        /// Creates diagnostics for one answer.
        ///
        /// - Parameters:
        ///   - allowedAnswerMass: The probability mass of the allowed answer tokens.
        ///   - cachedTokenCount: The number of prompt tokens read from the prefix cache.
        ///   - evaluatedTokenCount: The number of prompt tokens evaluated for this answer.
        ///   - duration: The duration attributed to this answer.
        public init(
            allowedAnswerMass: Double? = nil,
            cachedTokenCount: Int? = nil,
            evaluatedTokenCount: Int? = nil,
            duration: Duration? = nil
        ) {
            self.allowedAnswerMass = allowedAnswerMass
            self.cachedTokenCount = cachedTokenCount
            self.evaluatedTokenCount = evaluatedTokenCount
            self.duration = duration
        }
    }
}

extension DecisionSession.Response {
    /// Creates the response of a local backend, in which every answer succeeds.
    ///
    /// - Parameters:
    ///   - modelID: The identifier of the model that answered.
    ///   - answers: The answers, in the order of the questions.
    ///   - diagnostics: The diagnostics for each answer, in the order of the questions.
    ///   - usage: Token usage for the request.
    init(
        modelID: String,
        answers: [Answer],
        diagnostics: [DecisionSession.Diagnostics],
        usage: DecisionSession.Usage
    ) {
        precondition(answers.count == diagnostics.count, "Each answer needs its diagnostics.")
        self.init(
            modelID: modelID,
            decisions: zip(answers, diagnostics).map { DecisionSession.Decision(.success($0), diagnostics: $1) },
            usage: usage
        )
    }
}

// MARK: - Validation

extension DecisionSession.Response {
    /// Checks the response against the questions and completes each decision.
    ///
    /// The response must have one decision for each question;
    /// otherwise the whole request fails.
    /// Each successful answer is then checked against its question.
    /// An answer of the wrong kind, with a value out of range, or with options that don't match
    /// fails only its decision, with ``DecisionError/invalidResponse(_:)``.
    /// A choice or score distribution can sum to a value near 1
    /// that a rounding of each probability explains;
    /// ``Answer/totalTolerance(count:)`` describes the rule.
    ///
    /// Each answer that passes lists its choice outcomes in the order of the question's options
    /// and holds the question's score levels.
    /// Each decision gets its question's identifier,
    /// and each failed decision's error gets the question's position as its ``DecisionError/questionIndex``.
    ///
    /// - Parameter questions: The questions that the request asked.
    /// - Throws: ``DecisionError/invalidResponse(_:)`` if the number of decisions is wrong.
    mutating func complete(for questions: [Question]) throws {
        guard decisions.count == questions.count else {
            throw DecisionError.invalidResponse(
                "Expected \(questions.count) decisions, got \(decisions.count)."
            )
        }
        for (index, question) in questions.enumerated() {
            var decision = decisions[index]
            decision.id = question.id ?? String(index)
            switch decision.result {
            case .success(let answer):
                do {
                    try answer.validate(for: question, index: index)
                    decision.result = .success(answer.completed(for: question))
                } catch let error as DecisionError {
                    decision.result = .failure(error)
                }
            case .failure(let error):
                decision.result = .failure(error.withQuestionIndex(index))
            }
            decisions[index] = decision
        }
    }
}
