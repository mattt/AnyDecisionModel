import Foundation

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A decision model that calls a server that implements the System One API.
///
/// The model sends each batch as a JSON `POST` request to ``path`` under ``baseURL``,
/// with the model identifier, the state,
/// the questions keyed by their positions,
/// and the fields in ``extraBody``.
/// It sends the headers in ``headers``.
/// The body's object keys are sorted,
/// so the same request always has the same bytes.
/// It returns the server's probabilities and confidence values unchanged.
///
/// Use ``jev(baseURL:apiKey:modelID:session:retryPolicy:)``
/// or ``ollama(modelID:baseURL:apiKey:keepAlive:session:)``
/// for a model that is configured for Jev or Ollama.
/// For another server, pass its configuration to the initializer:
///
/// ```swift
/// let model = try SystemOneDecisionModel(
///     baseURL: URL(string: "http://127.0.0.1:8000")!,
///     modelID: "my-model",
///     capabilities: DecisionCapabilities(maximumQuestions: 64)
/// )
/// let session = DecisionSession(model: model, state: .text(ticket))
/// let urgent = try await session.probability(of: "Does this convey urgency?")
/// ```
///
/// ``extraBody`` and ``headers`` are the model's defaults.
/// A request can add to them or override them with ``CustomOptions``:
///
/// ```swift
/// var options = DecisionOptions()
/// options[custom: SystemOneDecisionModel.self] = .init(
///     extraBody: ["session_id": "triage-7"],
///     extraHeaders: ["traceparent": traceparent]
/// )
/// let urgent = try await session.probability(of: "Does this convey urgency?", options: options)
/// ```
///
/// A request option overrides a default with the same top-level body key,
/// or with the same header name in any letter case.
/// The other defaults stay.
/// The model does not read ``DecisionOptions/cacheKey`` or ``DecisionOptions/userID``.
///
/// An API key is sent only in the `Authorization` header
/// and is never included in descriptions or errors.
///
/// By default, the model sends text and JSON states only,
/// and a state with attachments is rejected before any request is sent.
/// Set ``imageEncoding`` to send the images of a ``DecisionState/segments(_:)`` state
/// in a top-level `images` array, in segment order,
/// with the text segments joined by newlines as the state.
/// Empty text segments are left out of a state with images;
/// a state of text segments only keeps them:
///
/// ```swift
/// let model = try SystemOneDecisionModel(
///     baseURL: URL(string: "http://127.0.0.1:9931")!,
///     modelID: "LiquidAI/d1-Omni-2B-GGUF:Q8_0",
///     imageEncoding: .dataURL
/// )
/// let session = DecisionSession(model: model, state: .segments([
///     .text("A photo from a customer's damage claim:"),
///     .attachment(DecisionState.Attachment(imageData: jpeg, mimeType: "image/jpeg")),
/// ]))
/// let damaged = try await session.probability(of: "Is the item damaged?")
/// ```
///
/// The model sends image data only.
/// It rejects an attachment with a URL source or with no data,
/// and an attachment of another kind,
/// before any request is sent.
/// It does not send TypeSafe's `assets` form of images,
/// audio or video attachments,
/// or images in question instructions,
/// and it does not ask `box` questions.
public struct SystemOneDecisionModel: DecisionModel, CustomStringConvertible {
    /// The default path of the System One endpoint.
    public static let defaultPath = "v1/systemone"

    /// The request body fields that the model writes.
    ///
    /// ``extraBody`` and ``CustomOptions/extraBody`` cannot contain these keys.
    /// The model writes `images` for a state with images,
    /// so `extraBody` cannot replace it,
    /// as it cannot replace `model`, `state`, or `questions`.
    public static let reservedBodyFields: Set<String> = ["model", "state", "questions", "images"]

    /// The request headers that the model writes.
    ///
    /// ``headers`` and ``CustomOptions/extraHeaders`` cannot contain these names, in any letter case.
    public static let reservedHeaders: Set<String> = ["Authorization", "Content-Type"]

    /// The API base URL.
    public let baseURL: URL

    /// The path of the System One endpoint, relative to ``baseURL``.
    public let path: String

    /// The model identifier that the request sends.
    public let modelID: String

    /// Extra request headers.
    ///
    /// A request can override a header with ``CustomOptions/extraHeaders``.
    public let headers: [String: String]

    /// The limits and features of the server.
    ///
    /// The supported attachment kinds follow ``imageEncoding``:
    /// `[.image]` if it is set, and no kinds if it is `nil`.
    public let capabilities: DecisionCapabilities

    /// How the model sends the images in a state,
    /// or `nil` to send no attachments.
    public let imageEncoding: ImageEncoding?

    /// Extra top-level fields that the model adds to each request body.
    ///
    /// A request can override a field with ``CustomOptions/extraBody``.
    public let extraBody: [String: JSONValue]

    /// The retry behavior for eligible HTTP failures.
    public let retryPolicy: RetryPolicy

    private let tokenProvider: @Sendable () -> String?
    private let urlSession: URLSession

    /// Whether a request without an API key throws ``DecisionError/missingCredentials``
    /// before it is sent.
    ///
    /// Only the Jev configuration sets this,
    /// to keep the behavior of ``JevDecisionModel``.
    let requiresAPIKey: Bool

    /// Creates a model for a server that implements the System One API.
    ///
    /// `extraBody` cannot set a field in ``reservedBodyFields``,
    /// and `headers` cannot set a header in ``reservedHeaders``.
    ///
    /// - Parameters:
    ///   - baseURL: The API base URL.
    ///   - path: The path of the System One endpoint, relative to `baseURL`.
    ///   - modelID: The model identifier that the request sends.
    ///   - apiKey: The API key, or a closure that returns it.
    ///     The model sends the key as a bearer token.
    ///     If the key is `nil` or empty, the model sends no `Authorization` header.
    ///   - headers: Extra request headers.
    ///   - capabilities: The limits and features of the server.
    ///     The default has no limits and an unspecified probability source.
    ///     The model replaces the supported attachment kinds
    ///     with the kinds that `imageEncoding` sends.
    ///   - imageEncoding: How the model sends the images in a state,
    ///     or `nil` to send no attachments.
    ///   - extraBody: Extra top-level fields to add to each request body.
    ///   - session: The URL session for requests.
    ///   - retryPolicy: The retry behavior for eligible HTTP failures.
    /// - Throws: ``ConfigurationError`` if `extraBody` sets a reserved field
    ///   or `headers` sets a reserved header.
    @_disfavoredOverload
    public init(
        baseURL: URL,
        path: String = defaultPath,
        modelID: String,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String? = nil,
        headers: [String: String] = [:],
        capabilities: DecisionCapabilities = DecisionCapabilities(),
        imageEncoding: ImageEncoding?,
        extraBody: [String: JSONValue] = [:],
        session: URLSession = URLSession(configuration: .default),
        retryPolicy: RetryPolicy = .default
    ) throws {
        if let key = Self.reservedBodyField(in: extraBody) {
            throw ConfigurationError(kind: .reservedBodyField, key: key)
        }
        if let name = Self.reservedHeader(in: headers) {
            throw ConfigurationError(kind: .reservedHeader, key: name)
        }
        self.init(
            baseURL: baseURL,
            path: path,
            modelID: modelID,
            tokenProvider: tokenProvider,
            requiresAPIKey: false,
            headers: headers,
            capabilities: capabilities,
            imageEncoding: imageEncoding,
            extraBody: extraBody,
            session: session,
            retryPolicy: retryPolicy
        )
    }

    /// Creates a model for a server that implements the System One API,
    /// with the parameters of version 0.9.
    ///
    /// The model sends no attachments.
    /// This initializer keeps version 0.9 calls and references,
    /// such as `SystemOneDecisionModel.init`, compiling with the same meaning.
    /// To send images, use
    /// ``init(baseURL:path:modelID:apiKey:headers:capabilities:imageEncoding:extraBody:session:retryPolicy:)``.
    ///
    /// `extraBody` cannot set a field in ``reservedBodyFields``,
    /// and `headers` cannot set a header in ``reservedHeaders``.
    ///
    /// - Parameters:
    ///   - baseURL: The API base URL.
    ///   - path: The path of the System One endpoint, relative to `baseURL`.
    ///   - modelID: The model identifier that the request sends.
    ///   - apiKey: The API key, or a closure that returns it.
    ///     The model sends the key as a bearer token.
    ///     If the key is `nil` or empty, the model sends no `Authorization` header.
    ///   - headers: Extra request headers.
    ///   - capabilities: The limits and features of the server.
    ///     The default has no limits and an unspecified probability source.
    ///   - extraBody: Extra top-level fields to add to each request body.
    ///   - session: The URL session for requests.
    ///   - retryPolicy: The retry behavior for eligible HTTP failures.
    /// - Throws: ``ConfigurationError`` if `extraBody` sets a reserved field
    ///   or `headers` sets a reserved header.
    public init(
        baseURL: URL,
        path: String = defaultPath,
        modelID: String,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String? = nil,
        headers: [String: String] = [:],
        capabilities: DecisionCapabilities = DecisionCapabilities(),
        extraBody: [String: JSONValue] = [:],
        session: URLSession = URLSession(configuration: .default),
        retryPolicy: RetryPolicy = .default
    ) throws {
        if let key = Self.reservedBodyField(in: extraBody) {
            throw ConfigurationError(kind: .reservedBodyField, key: key)
        }
        if let name = Self.reservedHeader(in: headers) {
            throw ConfigurationError(kind: .reservedHeader, key: name)
        }
        self.init(
            baseURL: baseURL,
            path: path,
            modelID: modelID,
            tokenProvider: tokenProvider,
            requiresAPIKey: false,
            headers: headers,
            capabilities: capabilities,
            imageEncoding: nil,
            extraBody: extraBody,
            session: session,
            retryPolicy: retryPolicy
        )
    }

    /// Creates a model without checking for reserved keys.
    ///
    /// The Jev and Ollama configurations use this initializer,
    /// because they never set a reserved key.
    /// The request encoder also skips reserved body fields.
    init(
        baseURL: URL,
        path: String,
        modelID: String,
        tokenProvider: @escaping @Sendable () -> String?,
        requiresAPIKey: Bool,
        headers: [String: String],
        capabilities: DecisionCapabilities,
        imageEncoding: ImageEncoding? = nil,
        extraBody: [String: JSONValue],
        session: URLSession,
        retryPolicy: RetryPolicy
    ) {
        assert(Self.reservedBodyField(in: extraBody) == nil && Self.reservedHeader(in: headers) == nil)

        self.baseURL = baseURL
        self.path = path
        self.modelID = modelID
        self.tokenProvider = tokenProvider
        self.requiresAPIKey = requiresAPIKey
        self.headers = headers
        var capabilities = capabilities
        capabilities.supportedAttachmentKinds = imageEncoding == nil ? [] : [.image]
        self.capabilities = capabilities
        self.imageEncoding = imageEncoding
        self.extraBody = extraBody
        self.urlSession = session
        self.retryPolicy = retryPolicy
    }

    /// Returns a key in a request body that the model writes, or `nil` if there is none.
    static func reservedBodyField(in body: [String: JSONValue]) -> String? {
        body.keys.sorted().first { reservedBodyFields.contains($0) }
    }

    /// Returns a header name that the model writes, or `nil` if there is none.
    ///
    /// HTTP header names are case-insensitive,
    /// so the comparison ignores letter case.
    static func reservedHeader(in headers: [String: String]) -> String? {
        let reserved = Set(reservedHeaders.map { $0.lowercased() })
        return headers.keys.sorted().first { reserved.contains($0.lowercased()) }
    }

    /// The URL of the System One endpoint.
    ///
    /// Each component of ``path`` is appended to ``baseURL`` in turn,
    /// so leading, trailing, and repeated slashes have no effect.
    var endpoint: URL {
        path.split(separator: "/").reduce(baseURL) { url, component in
            url.appendingPathComponent(String(component))
        }
    }

    public var description: String {
        "SystemOneDecisionModel(modelID: \(modelID), baseURL: \(baseURL.absoluteString), path: \(path))"
    }

    public func makeExecutor() -> any DecisionModelExecutor {
        makeExecutor(readsCustomOptions: true)
    }

    /// Creates an executor.
    ///
    /// - Parameter readsCustomOptions: Whether the executor applies
    ///   the request's options for `SystemOneDecisionModel`.
    ///   ``JevDecisionModel`` and ``OllamaDecisionModel`` pass `false`,
    ///   because their custom options type is `Never`
    ///   and options for another model type must not reach them.
    func makeExecutor(readsCustomOptions: Bool) -> any DecisionModelExecutor {
        Executor(model: self, readsCustomOptions: readsCustomOptions)
    }

    private struct Executor: DecisionModelExecutor {
        let model: SystemOneDecisionModel
        let readsCustomOptions: Bool

        func decide(_ request: DecisionRequest) async throws -> DecisionSession.Response {
            var extraBody = model.extraBody
            var headers = model.headers
            if readsCustomOptions, let custom = request.options[custom: SystemOneDecisionModel.self] {
                try custom.apply(to: &extraBody, headers: &headers)
            }

            // System One keys questions and answers by identifier. Use each question's position.
            let questions = request.questions
            let keys = questions.indices.map(String.init)
            let body = SystemOneRequest(
                model: model.modelID,
                state: request.state,
                questions: Dictionary(uniqueKeysWithValues: zip(keys, questions.map(SystemOneQuestion.init))),
                imageEncoding: model.imageEncoding,
                extraBody: extraBody
            )
            let response = try await model.send(body, headers: headers)
            let answers = try zip(questions.indices, keys).map { index, key in
                guard let answer = response.answers[key] else {
                    throw DecisionError.invalidResponse(
                        "No answer for the question at index \(index).",
                        questionIndex: index
                    )
                }
                return answer.answer.completed(for: questions[index])
            }
            return DecisionSession.Response(
                modelID: response.model,
                answers: answers,
                usage: DecisionSession.Usage(
                    inputTokenCount: response.usage?.inputTokenCount ?? 0,
                    outputTokenCount: response.usage?.outputTokenCount ?? 0
                )
            )
        }
    }

    /// Sends a request and returns the decoded response.
    ///
    /// Eligible HTTP failures are retried according to ``retryPolicy``.
    ///
    /// - Parameters:
    ///   - request: The request body.
    ///   - headers: The extra request headers, without `Authorization`.
    private func send(_ request: SystemOneRequest, headers: [String: String]) async throws -> SystemOneResponse {
        // Version 0.8's Jev backend read the API key before it encoded the body
        // and checked for cancellation before every attempt.
        // Its Ollama backend encoded the body first
        // and sent the first attempt without a check.
        // The Jev configuration keeps the first order;
        // every other configuration keeps the second.
        var apiKey: String?
        if requiresAPIKey {
            apiKey = readAPIKey()
            guard apiKey != nil else {
                throw DecisionError.missingCredentials
            }
        }

        let url = endpoint
        // `JSONEncoder` writes object keys in an order that can change between encodings.
        // Sorted keys make the body the same for the same request,
        // which helps caching and comparison.
        // Key order has no meaning in JSON, so servers read the same request.
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let body: Data
        do {
            body = try encoder.encode(request)
        } catch let error as DecisionError {
            // The encoder rejects a state that the model can't read.
            throw error
        } catch {
            throw DecisionError.encodingFailed(error)
        }

        if !requiresAPIKey {
            apiKey = readAPIKey()
        }
        var headers = headers
        if let apiKey {
            headers["Authorization"] = "Bearer \(apiKey)"
        }

        var retrier = retryPolicy.makeIterator()
        var isRetry = false
        while true {
            if requiresAPIKey || isRetry {
                try Task.checkCancellation()
            }
            do {
                let (data, _) = try await urlSession.send(.post, url: url, headers: headers, body: body)
                do {
                    return try JSONDecoder().decode(SystemOneResponse.self, from: data)
                } catch {
                    throw DecisionError.decodingFailed(error)
                }
            } catch let error as DecisionError {
                guard retryPolicy.shouldRetry(error), let generatedDelay = retrier.next() else {
                    throw error
                }

                let delay = retryPolicy.delay(generatedDelay, retryAfter: error.retryAfter)
                try await Task.sleep(for: .seconds(delay))
                isRetry = true
            }
        }
    }

    /// Returns the API key, or `nil` if it is missing or empty.
    private func readAPIKey() -> String? {
        guard let apiKey = tokenProvider(), !apiKey.isEmpty else { return nil }
        return apiKey
    }
}

// MARK: - Configurations

extension SystemOneDecisionModel {
    /// Returns a model for the TypeSafe Jev API.
    ///
    /// The model has the same configuration and behavior as ``JevDecisionModel``.
    /// A request without an API key throws ``DecisionError/missingCredentials``
    /// before it is sent.
    ///
    /// - Parameters:
    ///   - baseURL: The API base URL.
    ///   - apiKey: The API key, or a closure that returns it.
    ///     Defaults to the value of `TYPESAFE_AI_API_KEY` or `TYPESAFE_API_KEY`.
    ///   - modelID: The Jev model identifier.
    ///   - session: The URL session for requests.
    ///   - retryPolicy: The retry behavior for eligible HTTP failures.
    public static func jev(
        baseURL: URL = jevDefaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String? = jevEnvironmentAPIKey(),
        modelID: String = "jev-latest",
        session: URLSession = URLSession(configuration: .default),
        retryPolicy: RetryPolicy = .default
    ) -> SystemOneDecisionModel {
        SystemOneDecisionModel(
            baseURL: baseURL,
            path: defaultPath,
            modelID: modelID,
            tokenProvider: tokenProvider,
            requiresAPIKey: true,
            headers: [:],
            capabilities: DecisionCapabilities(),
            extraBody: [:],
            session: session,
            retryPolicy: retryPolicy
        )
    }

    /// Returns a model for a System One model in Ollama.
    ///
    /// The model has the same configuration and behavior as ``OllamaDecisionModel``.
    /// It sends an API key only when one is set,
    /// sends `keep_alive` only when `keepAlive` is not `nil`,
    /// and does not retry failed requests.
    ///
    /// - Parameters:
    ///   - modelID: The identifier of a model trained for System One, such as `nimble`.
    ///   - baseURL: The base URL for the Ollama server.
    ///   - apiKey: The API key for Ollama's cloud, or a closure that returns it.
    ///     Defaults to the value of `OLLAMA_API_KEY`.
    ///     Local requests do not need a key.
    ///   - keepAlive: How long the model stays loaded after a request, in seconds.
    ///     Zero unloads the model after the request,
    ///     and a negative value keeps it loaded.
    ///     `nil` uses the server's setting.
    ///   - session: The URL session for requests.
    public static func ollama(
        modelID: String,
        baseURL: URL = ollamaDefaultBaseURL,
        apiKey tokenProvider: @escaping @autoclosure @Sendable () -> String? = ollamaEnvironmentAPIKey(),
        keepAlive: TimeInterval? = nil,
        session: URLSession = URLSession(configuration: .default)
    ) -> SystemOneDecisionModel {
        var extraBody: [String: JSONValue] = [:]
        if let keepAlive {
            extraBody["keep_alive"] = .number(keepAlive)
        }
        return SystemOneDecisionModel(
            baseURL: baseURL,
            path: defaultPath,
            modelID: modelID,
            tokenProvider: tokenProvider,
            requiresAPIKey: false,
            headers: [:],
            capabilities: DecisionCapabilities(probabilitySource: .unspecified),
            extraBody: extraBody,
            session: session,
            retryPolicy: .never
        )
    }
}

// MARK: - Configuration defaults

// The default arguments of `jev(…)` and `ollama(…)` use these members,
// so they are `@usableFromInline`.
// Version 1.0 removes `JevDecisionModel` and `OllamaDecisionModel`,
// whose public `defaultBaseURL` and `environmentAPIKey(from:)` forward to them.

extension SystemOneDecisionModel {
    /// The default base URL for the TypeSafe Jev API.
    @usableFromInline
    static let jevDefaultBaseURL = URL(string: "https://api.typesafe.ai")!

    /// The environment variables that supply a Jev API key, in order of preference.
    static let jevAPIKeyEnvironmentVariables = ["TYPESAFE_AI_API_KEY", "TYPESAFE_API_KEY"]

    /// Returns the Jev API key from the environment, or `nil` if none is set.
    ///
    /// The first variable in ``jevAPIKeyEnvironmentVariables``
    /// that has a value other than whitespace supplies the key,
    /// without leading or trailing whitespace.
    ///
    /// - Parameter environment: The environment to read.
    @usableFromInline
    static func jevEnvironmentAPIKey(
        from environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String? {
        for name in jevAPIKeyEnvironmentVariables {
            if let value = environment[name]?.trimmingCharacters(in: .whitespacesAndNewlines), !value.isEmpty {
                return value
            }
        }
        return nil
    }

    /// The default base URL for a local Ollama server.
    @usableFromInline
    static let ollamaDefaultBaseURL = URL(string: "http://localhost:11434")!

    /// The environment variable that supplies an Ollama API key.
    static let ollamaAPIKeyEnvironmentVariable = "OLLAMA_API_KEY"

    /// Returns the Ollama API key from the environment, or `nil` if none is set.
    ///
    /// The key has no leading or trailing whitespace.
    ///
    /// - Parameter environment: The environment to read.
    @usableFromInline
    static func ollamaEnvironmentAPIKey(
        from environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> String? {
        guard
            let value = environment[ollamaAPIKeyEnvironmentVariable]?
                .trimmingCharacters(in: .whitespacesAndNewlines),
            !value.isEmpty
        else { return nil }
        return value
    }
}

// MARK: - Image encoding

extension SystemOneDecisionModel {
    /// How a System One model sends the images in a state.
    ///
    /// The model sends the images in a top-level `images` array, in segment order.
    /// The servers that read this array differ in the form of each image.
    #if hasAttribute(nonexhaustive)
        @nonexhaustive
    #endif
    public enum ImageEncoding: Hashable, Sendable {
        /// A data URL with the image's MIME type,
        /// such as `data:image/jpeg;base64,/9j/4AAQ...`.
        ///
        /// llama.cpp's `llama-server` reads this form,
        /// and Liquid's API documents it.
        case dataURL

        /// A base64-encoded string of the image bytes, with no prefix,
        /// such as `/9j/4AAQ...`.
        ///
        /// Ollama documents this form.
        case base64

        /// Returns an image attachment in this encoding.
        ///
        /// - Throws: ``DecisionError/unsupportedState(_:)``
        ///   if the attachment is not an image,
        ///   has a URL source,
        ///   or has no data.
        func encode(_ attachment: DecisionState.Attachment) throws -> String {
            guard attachment.kind == .image else {
                throw DecisionError.unsupportedState(
                    "SystemOneDecisionModel does not support \(attachment.kind.rawValue) attachments."
                )
            }
            switch attachment.source {
            case .url:
                throw DecisionError.unsupportedState(
                    "SystemOneDecisionModel does not send attachment URLs. Pass the image bytes as data."
                )
            case .data(let data, let mimeType):
                guard !data.isEmpty else {
                    throw DecisionError.unsupportedState(
                        "SystemOneDecisionModel does not send an empty image attachment."
                    )
                }
                switch self {
                case .dataURL:
                    return "data:\(mimeType);base64,\(data.base64EncodedString())"
                case .base64:
                    return data.base64EncodedString()
                }
            }
        }
    }
}

// MARK: - Request options

extension SystemOneDecisionModel {
    /// Options that a request adds to the model's defaults.
    ///
    /// Set them with ``DecisionOptions/subscript(custom:)``.
    /// A field in ``extraBody`` overrides a field in the model's
    /// ``SystemOneDecisionModel/extraBody`` with the same top-level key.
    /// A header in ``extraHeaders`` overrides a header in the model's
    /// ``SystemOneDecisionModel/headers`` with the same name in any letter case.
    /// The model's other defaults stay.
    /// A request whose options set a reserved key
    /// throws a ``DecisionError`` with the kind ``DecisionError/Kind/unsupportedOption``
    /// before it is sent.
    ///
    /// Options that belong to one server configuration,
    /// such as provider routing,
    /// belong on the model, not on the request,
    /// because every `SystemOneDecisionModel` reads the same request options.
    public struct CustomOptions: CustomDecisionOptions {
        /// Extra top-level fields to add to the request body.
        ///
        /// These fields cannot include a key in ``SystemOneDecisionModel/reservedBodyFields``.
        public var extraBody: [String: JSONValue]

        /// Extra request headers.
        ///
        /// These headers cannot include a name in ``SystemOneDecisionModel/reservedHeaders``,
        /// in any letter case.
        public var extraHeaders: [String: String]

        /// Creates request options.
        ///
        /// - Parameters:
        ///   - extraBody: Extra top-level fields to add to the request body.
        ///   - extraHeaders: Extra request headers.
        public init(extraBody: [String: JSONValue] = [:], extraHeaders: [String: String] = [:]) {
            self.extraBody = extraBody
            self.extraHeaders = extraHeaders
        }

        /// Adds these options to a model's default body fields and headers.
        ///
        /// - Throws: ``DecisionError`` with the kind ``DecisionError/Kind/unsupportedOption``
        ///   if ``extraBody`` sets a reserved field
        ///   or ``extraHeaders`` sets a reserved header.
        func apply(to body: inout [String: JSONValue], headers: inout [String: String]) throws {
            if let key = SystemOneDecisionModel.reservedBodyField(in: extraBody) {
                throw DecisionError.unsupportedOption(
                    "CustomOptions.extraBody cannot set the reserved field \"\(key)\"."
                )
            }
            if let name = SystemOneDecisionModel.reservedHeader(in: extraHeaders) {
                throw DecisionError.unsupportedOption(
                    "CustomOptions.extraHeaders cannot set the reserved header \"\(name)\"."
                )
            }
            body.merge(extraBody) { _, new in new }
            // Header names are case-insensitive,
            // so a request header replaces a default header
            // whose name differs only in letter case.
            // Sorted names make the result the same for the same options.
            for name in extraHeaders.keys.sorted() {
                for existing in headers.keys where existing.lowercased() == name.lowercased() {
                    headers.removeValue(forKey: existing)
                }
                headers[name] = extraHeaders[name]
            }
        }
    }
}

// MARK: - Configuration errors

extension SystemOneDecisionModel {
    /// An error in the configuration of a System One model.
    ///
    /// ``SystemOneDecisionModel/init(baseURL:path:modelID:apiKey:headers:capabilities:extraBody:session:retryPolicy:)``
    /// throws this error before it creates the model.
    /// A request whose ``SystemOneDecisionModel/CustomOptions`` set a reserved key
    /// throws a ``DecisionError`` with the kind ``DecisionError/Kind/unsupportedOption``
    /// before it is sent.
    public struct ConfigurationError: Error, Hashable, Sendable, LocalizedError, CustomStringConvertible {
        /// A kind of configuration error.
        #if hasAttribute(nonexhaustive)
            @nonexhaustive
        #endif
        public enum Kind: Hashable, Sendable {
            /// The model's `extraBody` sets a field in ``SystemOneDecisionModel/reservedBodyFields``.
            case reservedBodyField

            /// The model's `headers` sets a header in ``SystemOneDecisionModel/reservedHeaders``.
            case reservedHeader
        }

        /// The kind of error.
        public let kind: Kind

        /// The body field or header name that is not allowed.
        public let key: String

        /// Creates a configuration error.
        ///
        /// - Parameters:
        ///   - kind: The kind of error.
        ///   - key: The body field or header name that is not allowed.
        public init(kind: Kind, key: String) {
            self.kind = kind
            self.key = key
        }

        public var description: String {
            switch kind {
            case .reservedBodyField:
                return "extraBody cannot set the reserved field \"\(key)\"."
            case .reservedHeader:
                return "headers cannot set the reserved header \"\(key)\"."
            }
        }

        public var errorDescription: String? { description }
    }
}
