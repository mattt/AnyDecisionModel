import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

private let okResponse = """
    {"model": "served-model", "answers": {"0": {"type": "noul", "noul": 0.75}},
     "usage": {"input_tokens": 42, "output_tokens": 1}}
    """

private let fastRetries = RetryPolicy(
    strategy: .constant(duration: 0.001),
    maximumInterval: 0.01,
    maximumRetries: 3
)

private func makeModel(
    _ host: StubURLProtocol.Host,
    path: String = SystemOneDecisionModel.defaultPath,
    apiKey: String? = nil,
    headers: [String: String] = [:],
    capabilities: DecisionCapabilities = DecisionCapabilities(),
    extraBody: [String: JSONValue] = [:],
    retryPolicy: RetryPolicy = fastRetries
) throws -> SystemOneDecisionModel {
    try SystemOneDecisionModel(
        baseURL: host.baseURL,
        path: path,
        modelID: "my-model",
        apiKey: apiKey,
        headers: headers,
        capabilities: capabilities,
        extraBody: extraBody,
        session: StubURLProtocol.makeSession(),
        retryPolicy: retryPolicy
    )
}

private func requestBody(_ recorded: StubURLProtocol.Recorded) throws -> [String: Any] {
    try #require(try JSONSerialization.jsonObject(with: recorded.body) as? [String: Any])
}

/// Sends one batch through a model and returns the recorded request.
///
/// The response has no answers, so every decision fails.
private func record(
    _ questions: [Question],
    about state: DecisionState,
    with makeModel: (StubURLProtocol.Host) -> any DecisionModel
) async throws -> StubURLProtocol.Recorded {
    let host = StubURLProtocol.Host()
    host.enqueue(json: #"{"model": "m", "answers": {}}"#)
    _ = try? await DecisionSession(model: makeModel(host), state: state).decide(questions)
    return try #require(host.recorded.first)
}

@Suite("SystemOneDecisionModel")
struct SystemOneDecisionModelTests {
    // MARK: - Request

    @Test func sendsRequestToDefaultPath() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([.binary(instructions: "Is this urgent?")])

        #expect(response.modelID == "served-model")
        #expect(try response.answers() == [.binary(Binary(probability: 0.75))])
        #expect(response.usage == DecisionSession.Usage(inputTokenCount: 42, outputTokenCount: 1))

        let recorded = try #require(host.recorded.first)
        #expect(recorded.url?.path == "/v1/systemone")
        #expect(recorded.headers["Authorization"] == nil)
        #expect(recorded.headers["Content-Type"] == "application/json")
        let body = try requestBody(recorded)
        #expect(Set(body.keys) == ["model", "state", "questions"])
        #expect(body["model"] as? String == "my-model")
        #expect(body["state"] as? String == "ticket")
    }

    @Test(arguments: ["api/alpha/decisions", "/api/alpha/decisions/", "api//alpha/decisions"])
    func sendsRequestToCustomPath(path: String) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: try makeModel(host, path: path), state: "ticket")

        _ = try await session.probability(of: "Is this urgent?")

        let recorded = try #require(host.recorded.first)
        #expect(recorded.url?.absoluteString == "\(host.baseURL.absoluteString)/api/alpha/decisions")
    }

    @Test func sendsAPIKeyAsBearerToken() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let model = try makeModel(host, apiKey: "secret-value")
        let session = DecisionSession(model: model, state: "ticket")

        _ = try await session.probability(of: "Is this urgent?")

        let recorded = try #require(host.recorded.first)
        #expect(recorded.headers["Authorization"] == "Bearer secret-value")
        #expect(recorded.url?.absoluteString.contains("secret-value") == false)
        #expect(!recorded.body.contains(Data("secret-value".utf8)))
        #expect(!String(describing: model).contains("secret-value"))
        #expect(!String(reflecting: model).contains("secret-value"))
    }

    @Test func emptyAPIKeySendsNoAuthorization() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: try makeModel(host, apiKey: ""), state: "ticket")

        _ = try await session.probability(of: "Is this urgent?")

        let recorded = try #require(host.recorded.first)
        #expect(recorded.headers["Authorization"] == nil)
    }

    @Test func sendsExtraHeaders() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let model = try makeModel(
            host,
            apiKey: "key",
            headers: ["traceparent": "00-abc-def-01", "X-Title": "Example"]
        )
        let session = DecisionSession(model: model, state: "ticket")

        _ = try await session.probability(of: "Is this urgent?")

        let recorded = try #require(host.recorded.first)
        // FoundationNetworking can change the letter case of header names.
        let headers = Dictionary(uniqueKeysWithValues: recorded.headers.map { ($0.key.lowercased(), $0.value) })
        #expect(headers["traceparent"] == "00-abc-def-01")
        #expect(headers["x-title"] == "Example")
        #expect(recorded.headers["Authorization"] == "Bearer key")
        #expect(recorded.headers["Content-Type"] == "application/json")
    }

    @Test func mergesExtraBody() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let model = try makeModel(
            host,
            extraBody: [
                "cache_salt": "tenant-1",
                "provider": ["order": ["a", "b"]],
                "temperature": 0,
            ]
        )
        let session = DecisionSession(model: model, state: .json(["id": 7]))

        _ = try await session.probability(of: "Is this urgent?")

        let body = try requestBody(try #require(host.recorded.first))
        #expect(Set(body.keys) == ["model", "state", "questions", "cache_salt", "provider", "temperature"])
        #expect(body["model"] as? String == "my-model")
        #expect((body["state"] as? [String: Any])?["id"] as? Int == 7)
        #expect(body["cache_salt"] as? String == "tenant-1")
        #expect((body["provider"] as? [String: Any])?["order"] as? [String] == ["a", "b"])
        #expect((body["temperature"] as? NSNumber)?.doubleValue == 0)
    }

    @Test func requestEncodingIgnoresReservedExtraBodyFields() throws {
        // The initializer rejects these keys.
        // The encoder also skips them, so that no path can replace a core field.
        let request = SystemOneRequest(
            model: "my-model",
            state: "ticket",
            questions: ["0": SystemOneQuestion(.binary(instructions: "Q?"))],
            extraBody: ["model": "other", "state": "other", "questions": [:], "seed": 1]
        )
        let body = try #require(
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(request)) as? [String: Any]
        )
        #expect(body["model"] as? String == "my-model")
        #expect(body["state"] as? String == "ticket")
        #expect((body["questions"] as? [String: Any])?.keys.sorted() == ["0"])
        #expect((body["seed"] as? NSNumber)?.intValue == 1)
    }

    @Test func rejectsStateWithAttachments() async throws {
        let host = StubURLProtocol.Host()
        let state = DecisionState.segments([
            .text("Look at this."),
            .attachment(DecisionState.Attachment(imageData: Data([0x89]), mimeType: "image/png")),
        ])
        let session = DecisionSession(model: try makeModel(host), state: state)

        let expected = DecisionError.unsupportedState("SystemOneDecisionModel does not support image attachments.")
        await expectDecisionError(expected) {
            _ = try await session.probability(of: "Is this urgent?")
        }
        #expect(host.recorded.isEmpty)
    }

    // MARK: - Reserved fields

    @Test func findsReservedBodyFields() {
        #expect(SystemOneDecisionModel.reservedBodyField(in: [:]) == nil)
        #expect(SystemOneDecisionModel.reservedBodyField(in: ["keep_alive": 300, "Model": "x"]) == nil)
        #expect(SystemOneDecisionModel.reservedBodyField(in: ["model": "x"]) == "model")
        #expect(SystemOneDecisionModel.reservedBodyField(in: ["state": "x"]) == "state")
        #expect(SystemOneDecisionModel.reservedBodyField(in: ["questions": [:], "seed": 1]) == "questions")
    }

    @Test func findsReservedHeadersInAnyCase() {
        #expect(SystemOneDecisionModel.reservedHeader(in: [:]) == nil)
        #expect(SystemOneDecisionModel.reservedHeader(in: ["traceparent": "x", "Accept-Language": "en"]) == nil)
        #expect(SystemOneDecisionModel.reservedHeader(in: ["Authorization": "x"]) == "Authorization")
        #expect(SystemOneDecisionModel.reservedHeader(in: ["authorization": "x"]) == "authorization")
        #expect(SystemOneDecisionModel.reservedHeader(in: ["CONTENT-TYPE": "x"]) == "CONTENT-TYPE")
    }

    @Test(arguments: ["model", "state", "questions", "images"])
    func initializerThrowsForReservedBodyField(key: String) {
        #expect(throws: SystemOneDecisionModel.ConfigurationError(kind: .reservedBodyField, key: key)) {
            _ = try SystemOneDecisionModel(
                baseURL: URL(string: "https://example.invalid")!,
                modelID: "m",
                extraBody: [key: "x", "seed": 1]
            )
        }
    }

    @Test(arguments: ["Authorization", "authorization", "Content-Type", "CONTENT-TYPE"])
    func initializerThrowsForReservedHeader(name: String) {
        #expect(throws: SystemOneDecisionModel.ConfigurationError(kind: .reservedHeader, key: name)) {
            _ = try SystemOneDecisionModel(
                baseURL: URL(string: "https://example.invalid")!,
                modelID: "m",
                headers: [name: "x", "traceparent": "y"]
            )
        }
    }

    @Test func configurationErrorNamesKey() {
        let body = SystemOneDecisionModel.ConfigurationError(kind: .reservedBodyField, key: "model")
        let header = SystemOneDecisionModel.ConfigurationError(kind: .reservedHeader, key: "authorization")
        #expect(body.description == #"extraBody cannot set the reserved field "model"."#)
        #expect(header.localizedDescription == #"headers cannot set the reserved header "authorization"."#)
    }

    @Test func initializerAcceptsUnreservedKeys() throws {
        let model = try SystemOneDecisionModel(
            baseURL: URL(string: "https://example.invalid")!,
            modelID: "m",
            headers: ["Accept-Language": "en", "X-Model": "y"],
            extraBody: ["Model": "x", "keep_alive": 300]
        )
        #expect(model.headers == ["Accept-Language": "en", "X-Model": "y"])
        #expect(model.extraBody == ["Model": "x", "keep_alive": 300])
    }

    // MARK: - Capabilities

    @Test func sessionEnforcesCapabilitiesBeforeRequest() async throws {
        let host = StubURLProtocol.Host()
        let capabilities = DecisionCapabilities(
            maximumQuestions: 2,
            maximumChoiceOptions: 2,
            maximumScoreLevels: 3
        )
        let model = try makeModel(host, capabilities: capabilities)
        #expect(model.capabilities == capabilities)
        let session = DecisionSession(model: model, state: "ticket")

        await #expect(throws: DecisionError.self) {
            _ = try await session.decide([
                .binary(instructions: "A?"), .binary(instructions: "B?"), .binary(instructions: "C?"),
            ])
        }
        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(
                .choice(instructions: "Team?", options: [ChoiceOption("a"), ChoiceOption("b"), ChoiceOption("c")])
            )
        }
        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.score(instructions: "How?", levels: ["1", "2", "3", "4"]))
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func defaultCapabilitiesHaveNoLimits() throws {
        let model = try SystemOneDecisionModel(baseURL: URL(string: "https://example.invalid")!, modelID: "m")
        #expect(model.capabilities == DecisionCapabilities())
        #expect(model.capabilities.maximumQuestions == nil)
        #expect(model.capabilities.probabilitySource == .unspecified)
    }

    @Test func sessionRejectsUnsupportedQuestionKind() async throws {
        let host = StubURLProtocol.Host()
        let model = try makeModel(host, capabilities: DecisionCapabilities(questionKinds: [.binary]))
        let session = DecisionSession(model: model, state: "ticket")

        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.score(instructions: "How?", levels: ["1", "2"]))
        }
        #expect(host.recorded.isEmpty)
    }

    // MARK: - Retries

    @Test(arguments: [429, 503, 529])
    func retriesEligibleStatusCodes(statusCode: Int) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": "busy"}"#, statusCode: statusCode)
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let probability = try await session.probability(of: "Is this urgent?")

        #expect(probability == 0.75)
        #expect(host.recorded.count == 2)
    }

    @Test func neverPolicyDoesNotRetry() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": "busy"}"#, statusCode: 429)
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: try makeModel(host, retryPolicy: .never), state: "ticket")

        do {
            _ = try await session.probability(of: "Is this urgent?")
            Issue.record("Expected the request to fail.")
        } catch let error as DecisionError {
            #expect(error.kind == .rateLimited)
            #expect(error.response?.status.code == 429)
        }
        #expect(host.recorded.count == 1)
    }

    @Test func doesNotRetryClientErrors() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": "bad"}"#, statusCode: 400)
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        await #expect(throws: DecisionError.self) {
            _ = try await session.probability(of: "Is this urgent?")
        }
        #expect(host.recorded.count == 1)
    }

    // MARK: - Dialect additions

    @Test func passesConfidenceOnBinaryAnswerThrough() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"model": "m", "answers": {"0": {"type": "noul", "noul": 0.8, "confidence": 0.4}}}"#
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([.binary(instructions: "Is this urgent?")])

        #expect(try response.answers() == [.binary(Binary(probability: 0.8, confidence: 0.4))])
    }

    /// A binary confidence from -0.01 through 1.01 is kept as the server sent it.
    @Test(arguments: [-0.01, 0, 1, 1.01])
    func acceptsBinaryConfidenceWithinTolerance(confidence: Double) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"model": "m", "answers": {"0": {"type": "noul", "noul": 0.8, "confidence": \#(confidence)}}}"#
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let binary = try await session.binary("Is this urgent?")

        #expect(binary == Binary(probability: 0.8, confidence: confidence))
    }

    /// A binary confidence outside the tolerance fails only that answer's decision.
    /// The other answer in the batch succeeds.
    @Test(arguments: [-0.011, 1.011])
    func rejectsBinaryConfidenceOutsideTolerance(confidence: Double) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "m", "answers": {
                  "0": {"type": "noul", "noul": 0.8},
                  "1": {"type": "noul", "noul": 0.8, "confidence": \(confidence)}
                }}
                """
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([.binary(instructions: "A?"), .binary(instructions: "B?")])
        #expect(try response.decisions[0].answer == .binary(Binary(probability: 0.8)))
        expectDecisionError(
            DecisionError.invalidResponse(
                "Question at index 1: The confidence \(confidence) is not a probability.",
                questionIndex: 1
            )
        ) {
            try response.decisions[1].answer
        }
    }

    @Test func decodesNullBinaryConfidenceAsNil() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"model": "m", "answers": {"0": {"type": "noul", "noul": 0.8, "confidence": null}}}"#
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        #expect(try await session.binary("Is this urgent?") == Binary(probability: 0.8))
    }

    @Test func rejectsBinaryConfidenceThatIsNotANumber() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"model": "m", "answers": {"0": {"type": "noul", "noul": 0.8, "confidence": "high"}}}"#
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        await #expect {
            try await session.probability(of: "Is this urgent?")
        } throws: { error in
            (error as? DecisionError)?.kind == .decodingError
        }
    }

    @Test func readsLabelMassCachedTokensAndMetadata() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "m",
                 "answers": {
                   "0": {"type": "noul", "noul": 0.3, "label_mass": 0.97},
                   "1": {"type": "choice", "choice": "b", "probabilities": {"a": 0.4, "b": 0.6},
                         "confidence": 0.03}
                 },
                 "id": "resp-7",
                 "usage": {"input_tokens": 120, "output_tokens": 1, "cached_tokens": 96,
                           "cost": 0.00012, "cost_details": {"upstream": 0.0001}}}
                """
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([
            .binary(instructions: "Is this urgent?"),
            .choice(instructions: "Which?", options: [ChoiceOption("a"), ChoiceOption("b")]),
        ])

        #expect(
            try response.answers() == [
                .binary(Binary(probability: 0.3)),
                .choice(Choice("b", ["a": 0.4, "b": 0.6], confidence: 0.03)),
            ]
        )
        #expect(
            response.usage
                == DecisionSession.Usage(inputTokenCount: 120, outputTokenCount: 1, cachedInputTokenCount: 96)
        )
        #expect(response.decisions[0].diagnostics == DecisionSession.Diagnostics(allowedAnswerMass: 0.97))
        #expect(response.decisions[1].diagnostics == nil)
        #expect(
            response.metadata == [
                "id": "resp-7",
                "usage": ["cost": 0.00012, "cost_details": ["upstream": 0.0001]],
            ]
        )
    }

    @Test func leavesUsageCountsThatTheServerOmitsUnset() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "m", "answers": {"0": {"noul": 0.5}}, "usage": {"input_tokens": 9}}"#)
        host.enqueue(json: #"{"model": "m", "answers": {"0": {"noul": 0.5}}}"#)
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let partial = try await session.decide([.binary(instructions: "A?")])
        #expect(partial.usage == DecisionSession.Usage(inputTokenCount: 9))
        #expect(partial.usage.outputTokenCount == nil)
        #expect(partial.usage.cachedInputTokenCount == nil)
        #expect(partial.metadata.isEmpty)

        let missing = try await session.decide([.binary(instructions: "A?")])
        #expect(missing.usage == DecisionSession.Usage())
        #expect(missing.usage.inputTokenCount == nil)
        #expect(missing.usage.outputTokenCount == nil)
    }

    @Test(
        arguments: [
            (
                #"{"type": "refusal", "refusal": "I can't help with that."}"#,
                "The model refused to answer: I can't help with that."
            ),
            (#"{"refusal": "I can't help with that."}"#, "The model refused to answer: I can't help with that."),
            (#"{"type": "refusal"}"#, "The model refused to answer."),
        ]
    )
    func refusalFailsOnlyItsDecision(answer: String, message: String) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"model": "m", "answers": {"0": {"type": "noul", "noul": 0.5}, "1": \#(answer)}}"#
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([.binary(instructions: "A?"), .binary(instructions: "B?")])

        #expect(try response.decisions[0].answer == .binary(Binary(probability: 0.5)))
        expectDecisionError(DecisionError(kind: .refusal, message: message, questionIndex: 1)) {
            try response.decisions[1].answer
        }
        expectDecisionError(DecisionError(kind: .refusal, message: message, questionIndex: 1)) {
            try response.answers()
        }
    }

    // MARK: - Validation of a keyed response

    @Test func bodyThatDoesNotDecodeThrowsFromTheBatch() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "m", "answers": [0.5, 0.5]}"#)
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        await #expect {
            try await session.decide([.binary(instructions: "A?"), .binary(instructions: "B?")])
        } throws: { error in
            (error as? DecisionError)?.kind == .decodingError
        }
    }

    @Test func missingAnswerFailsOnlyItsDecision() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "m", "answers": {"0": {"type": "noul", "noul": 0.5}}}"#)
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([.binary(instructions: "A?"), .binary(instructions: "B?")])

        #expect(try response.decisions[0].answer == .binary(Binary(probability: 0.5)))
        expectDecisionError(
            DecisionError.invalidResponse("No answer for the question at index 1.", questionIndex: 1)
        ) {
            try response.decisions[1].answer
        }
    }

    /// A number outside the range of `Double` is valid JSON,
    /// but neither an answer nor ``JSONValue`` can hold it.
    @Test func answerThatNoValueCanHoldFailsOnlyItsDecision() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "m", "answers": {"0": {"noul": 0.5}, "1": {"noul": 1e400}}}"#)
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([.binary(instructions: "A?"), .binary(instructions: "B?")])

        #expect(try response.decisions[0].answer == .binary(Binary(probability: 0.5)))
        guard case .failure(let error) = response.decisions[1].result else {
            Issue.record("Expected a failed decision.")
            return
        }
        #expect(error.kind == .decodingError)
        #expect(error.questionIndex == 1)
        #expect(response.metadata.isEmpty)
    }

    @Test func unrequestedAnswerThatNoValueCanHoldIsIgnored() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "m", "answers": {"0": {"noul": 0.5}, "unexpected": {"noul": 1e400}}}"#)
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([.binary(instructions: "A?")])

        #expect(try response.answers() == [.binary(Binary(probability: 0.5))])
    }

    @Test func metadataLeavesOutAValueThatNoValueCanHold() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "m", "answers": {"0": {"noul": 0.5}}, "big": 1e400, "id": "r",
                 "usage": {"input_tokens": 3, "cost": 1e400, "cost_details": {"upstream": 0.1}}}
                """
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([.binary(instructions: "A?")])

        #expect(try response.answers() == [.binary(Binary(probability: 0.5))])
        #expect(response.usage.inputTokenCount == 3)
        #expect(response.metadata == ["id": "r", "usage": ["cost_details": ["upstream": 0.1]]])
    }

    @Test func answerForAKeyThatWasNotSentIsIgnored() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "m", "answers": {
                  "0": {"type": "noul", "noul": 0.5},
                  "7": {"type": "noul", "noul": 0.9},
                  "extra": {"type": "box", "box": [1]}
                }}
                """
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([.binary(instructions: "A?")])

        #expect(response.decisions.count == 1)
        #expect(try response.answers() == [.binary(Binary(probability: 0.5))])
    }

    @Test func answerOfTheWrongKindFailsOnlyItsDecision() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "m", "answers": {
                  "0": {"type": "noul", "noul": 0.5},
                  "1": {"type": "noul", "noul": 0.5}
                }}
                """
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([
            .binary(instructions: "A?"),
            .score(instructions: "B?", levels: ["low", "high"]),
        ])

        #expect(try response.decisions[0].answer == .binary(Binary(probability: 0.5)))
        expectDecisionError(
            DecisionError.invalidResponse("Question at index 1: Expected a score answer.", questionIndex: 1)
        ) {
            try response.decisions[1].answer
        }
    }

    @Test func choiceWithOtherOptionsFailsOnlyItsDecision() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "m", "answers": {
                  "0": {"type": "choice", "choice": "a", "probabilities": {"a": 0.6, "z": 0.4}, "confidence": 0.1},
                  "1": {"type": "noul", "noul": 0.5}
                }}
                """
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([
            .choice(instructions: "Which?", options: [ChoiceOption("a"), ChoiceOption("b")]),
            .binary(instructions: "B?"),
        ])

        expectDecisionError(
            DecisionError.invalidResponse(
                "Question at index 0: The probabilities do not match the options.",
                questionIndex: 0
            )
        ) {
            try response.decisions[0].answer
        }
        #expect(try response.decisions[1].answer == .binary(Binary(probability: 0.5)))
    }

    @Test func unknownAnswerTypeFailsOnlyItsDecision() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "m", "answers": {
                  "0": {"type": "box", "box": [0.1, 0.2, 0.3, 0.4]},
                  "1": {"type": "noul", "noul": 0.5}
                }}
                """
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let response = try await session.decide([
            .binary(instructions: "Where is the dog?"),
            .binary(instructions: "Is it a dog?"),
        ])

        guard case .failure(let error) = response.decisions[0].result else {
            Issue.record("Expected a failed decision.")
            return
        }
        #expect(error.kind == .decodingError)
        #expect(error.questionIndex == 0)
        #expect(error.underlyingError is DecodingError)
        #expect(try response.decisions[1].answer == .binary(Binary(probability: 0.5)))
    }

    @Test func unknownAnswerTypeThrowsDecodingErrorForOneQuestion() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"model": "m", "answers": {"0": {"type": "box", "box": [0.1, 0.2, 0.3, 0.4]}}}"#
        )
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        do {
            _ = try await session.decide(.binary(instructions: "Where is the dog?"))
            Issue.record("Expected an error.")
        } catch let error as DecisionError where error.kind == .decodingError {
            #expect(error.questionIndex == 0)
        }
    }

    // MARK: - Configurations

    @Test func jevFactoryMatchesJevDecisionModel() {
        let model = SystemOneDecisionModel.jev(apiKey: "key")
        #expect(model.baseURL == JevDecisionModel.defaultBaseURL)
        #expect(model.path == "v1/systemone")
        #expect(model.modelID == "jev-latest")
        #expect(model.headers.isEmpty)
        #expect(model.extraBody.isEmpty)
        #expect(model.retryPolicy == .default)
        #expect(model.requiresAPIKey)
        #expect(model.capabilities == JevDecisionModel(apiKey: "key").capabilities)
    }

    @Test func ollamaFactoryMatchesOllamaDecisionModel() {
        let model = SystemOneDecisionModel.ollama(modelID: "nimble", apiKey: nil)
        #expect(model.baseURL == OllamaDecisionModel.defaultBaseURL)
        #expect(model.path == "v1/systemone")
        #expect(model.modelID == "nimble")
        #expect(model.headers.isEmpty)
        #expect(model.extraBody.isEmpty)
        #expect(model.retryPolicy == .never)
        #expect(!model.requiresAPIKey)
        #expect(model.capabilities == OllamaDecisionModel(modelID: "nimble", apiKey: nil).capabilities)

        let keptAlive = SystemOneDecisionModel.ollama(modelID: "nimble", apiKey: nil, keepAlive: -1)
        #expect(keptAlive.extraBody == ["keep_alive": -1])
    }

    @Test func jevFactoryRequiresAPIKey() async throws {
        let host = StubURLProtocol.Host()
        let model = SystemOneDecisionModel.jev(
            baseURL: host.baseURL,
            apiKey: nil,
            session: StubURLProtocol.makeSession()
        )
        let session = DecisionSession(model: model, state: "ticket")

        await expectDecisionError(DecisionError.missingCredentials) {
            _ = try await session.probability(of: "Is this urgent?")
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func ollamaFactoryDoesNotRetry() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": "busy"}"#, statusCode: 503)
        host.enqueue(json: okResponse)
        let model = SystemOneDecisionModel.ollama(
            modelID: "nimble",
            baseURL: host.baseURL,
            apiKey: nil,
            session: StubURLProtocol.makeSession()
        )
        let session = DecisionSession(model: model, state: "ticket")

        await #expect(throws: DecisionError.self) {
            _ = try await session.probability(of: "Is this urgent?")
        }
        #expect(host.recorded.count == 1)
    }

    static let batches: [(DecisionState, [Question])] = [
        ("A 6 sided die rolled a 3.", [.binary(instructions: "Is the number odd?")]),
        (
            "Ticket: \"refund\" / urgent ✓",
            [
                .binary(
                    instructions: "Is it urgent?",
                    criteria: BinaryCriteria(whenTrue: "needs action today", whenFalse: "can wait")
                ),
                .choice(
                    instructions: "Which team?",
                    options: [
                        ChoiceOption("billing", description: "payments"),
                        ChoiceOption("sales"),
                        ChoiceOption("bug", description: "errors"),
                    ]
                ),
            ]
        ),
        (
            .json(["id": 7, "tags": ["a", "b"], "customer": ["tier": "gold", "since": 2019]]),
            [
                .score(instructions: "How urgent?", levels: ["Routine", "Soon", "Immediate"]),
                .binary(instructions: "A?"),
                .binary(instructions: "B?"),
            ]
        ),
    ]

    @Test(arguments: 0 ..< batches.count)
    func jevFactorySendsSameBytesAsJevDecisionModel(index: Int) async throws {
        let (state, questions) = Self.batches[index]
        let named = try await record(questions, about: state) { host in
            JevDecisionModel(baseURL: host.baseURL, apiKey: "key", session: StubURLProtocol.makeSession())
        }
        let factory = try await record(questions, about: state) { host in
            SystemOneDecisionModel.jev(baseURL: host.baseURL, apiKey: "key", session: StubURLProtocol.makeSession())
        }

        #expect(named.body == factory.body)
        #expect(named.headers == factory.headers)
        #expect(named.url?.path == factory.url?.path)
    }

    @Test(arguments: 0 ..< batches.count, [nil, 0, 300, -1, 0.5] as [TimeInterval?])
    func ollamaFactorySendsSameBytesAsOllamaDecisionModel(index: Int, keepAlive: TimeInterval?) async throws {
        let (state, questions) = Self.batches[index]
        let named = try await record(questions, about: state) { host in
            OllamaDecisionModel(
                modelID: "nimble",
                baseURL: host.baseURL,
                apiKey: "key",
                keepAlive: keepAlive,
                session: StubURLProtocol.makeSession()
            )
        }
        let factory = try await record(questions, about: state) { host in
            SystemOneDecisionModel.ollama(
                modelID: "nimble",
                baseURL: host.baseURL,
                apiKey: "key",
                keepAlive: keepAlive,
                session: StubURLProtocol.makeSession()
            )
        }

        #expect(named.body == factory.body)
        #expect(named.headers == factory.headers)
        #expect(named.url?.path == factory.url?.path)
    }

    // MARK: - Fixtures

    // These requests are written by hand from version 0.8's Jev and Ollama backends,
    // with the object keys in sorted order.
    // Version 0.8 sent the same fields and values,
    // with the keys in an order that could change between requests.

    /// The headers of a recorded request, with lowercase names.
    ///
    /// FoundationNetworking can change the letter case of header names.
    private func lowercasedHeaders(_ recorded: StubURLProtocol.Recorded) -> [String: String] {
        Dictionary(uniqueKeysWithValues: recorded.headers.map { ($0.key.lowercased(), $0.value) })
    }

    /// Records one request from each model builder
    /// and checks its URL, headers, and body bytes.
    private func expectRequest(
        _ questions: [Question],
        about state: DecisionState,
        from builders: [(StubURLProtocol.Host) -> any DecisionModel],
        headers expectedHeaders: [String: String],
        body expectedBody: String
    ) async throws {
        for build in builders {
            let host = StubURLProtocol.Host()
            host.enqueue(json: #"{"model": "m", "answers": {}}"#)
            _ = try? await DecisionSession(model: build(host), state: state).decide(questions)
            let recorded = try #require(host.recorded.first)
            #expect(recorded.url?.absoluteString == "https://\(host.name)/v1/systemone")
            // URLSession adds `Content-Length` for the body that the model sets.
            var headers = lowercasedHeaders(recorded)
            if let length = headers.removeValue(forKey: "content-length") {
                #expect(length == String(recorded.body.count))
            }
            #expect(headers == expectedHeaders)
            #expect(String(decoding: recorded.body, as: UTF8.self) == expectedBody)
        }
    }

    @Test func jevRequestMatchesFixture() async throws {
        try await expectRequest(
            [
                .choice(
                    instructions: "Which team?",
                    options: [ChoiceOption("billing", description: "payments"), ChoiceOption("sales")]
                ),
                .binary(
                    instructions: "Urgent?",
                    criteria: BinaryCriteria(whenTrue: "today", whenFalse: "can wait")
                ),
                .score(instructions: "How urgent?", levels: ["Low", "High"]),
            ],
            about: "Refund / urgent",
            from: [
                { JevDecisionModel(baseURL: $0.baseURL, apiKey: "test-key", session: StubURLProtocol.makeSession()) },
                {
                    SystemOneDecisionModel.jev(
                        baseURL: $0.baseURL,
                        apiKey: "test-key",
                        session: StubURLProtocol.makeSession()
                    )
                },
            ],
            headers: [
                "accept": "application/json",
                "authorization": "Bearer test-key",
                "content-type": "application/json",
            ],
            body: #"{"model":"jev-latest","questions":{"#
                + #""0":{"criteria":{"billing":"payments","sales":null},"instructions":"Which team?","type":"choice"},"#
                + #""1":{"criteria":{"false":"can wait","true":"today"},"instructions":"Urgent?","type":"noul"},"#
                + #""2":{"criteria":["Low","High"],"instructions":"How urgent?","type":"score"}"#
                + #"},"state":"Refund \/ urgent"}"#
        )
    }

    @Test func ollamaLocalRequestMatchesFixture() async throws {
        try await expectRequest(
            [.binary(instructions: "Is this urgent?")],
            about: .json(["id": 7, "tier": "gold"]),
            from: [
                {
                    OllamaDecisionModel(
                        modelID: "nimble",
                        baseURL: $0.baseURL,
                        apiKey: nil,
                        keepAlive: 300,
                        session: StubURLProtocol.makeSession()
                    )
                },
                {
                    SystemOneDecisionModel.ollama(
                        modelID: "nimble",
                        baseURL: $0.baseURL,
                        apiKey: nil,
                        keepAlive: 300,
                        session: StubURLProtocol.makeSession()
                    )
                },
            ],
            headers: [
                "accept": "application/json",
                "content-type": "application/json",
            ],
            body: #"{"keep_alive":300,"model":"nimble","#
                + #""questions":{"0":{"instructions":"Is this urgent?","type":"noul"}},"#
                + #""state":{"id":7,"tier":"gold"}}"#
        )
    }

    @Test func ollamaCloudRequestMatchesFixture() async throws {
        try await expectRequest(
            [.score(instructions: "How urgent?", levels: ["Low", "High"])],
            about: "ticket",
            from: [
                {
                    OllamaDecisionModel(
                        modelID: "clef:cloud",
                        baseURL: $0.baseURL,
                        apiKey: "ollama-key",
                        keepAlive: 0.5,
                        session: StubURLProtocol.makeSession()
                    )
                },
                {
                    SystemOneDecisionModel.ollama(
                        modelID: "clef:cloud",
                        baseURL: $0.baseURL,
                        apiKey: "ollama-key",
                        keepAlive: 0.5,
                        session: StubURLProtocol.makeSession()
                    )
                },
            ],
            headers: [
                "accept": "application/json",
                "authorization": "Bearer ollama-key",
                "content-type": "application/json",
            ],
            body: #"{"keep_alive":0.5,"model":"clef:cloud","#
                + #""questions":{"0":{"criteria":["Low","High"],"instructions":"How urgent?","type":"score"}},"#
                + #""state":"ticket"}"#
        )
    }
}

// MARK: - Request options

extension SystemOneDecisionModelTests {
    private func systemOneOptions(
        extraBody: [String: JSONValue] = [:],
        extraHeaders: [String: String] = [:]
    ) -> DecisionOptions {
        var options = DecisionOptions()
        options[custom: SystemOneDecisionModel.self] = .init(extraBody: extraBody, extraHeaders: extraHeaders)
        return options
    }

    @Test func requestOptionsOverrideDefaultsWithSameKey() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let model = try makeModel(
            host,
            headers: ["X-Title": "Example", "traceparent": "00-default-01"],
            extraBody: ["keep_alive": 300, "provider": ["order": ["a"]]]
        )
        let session = DecisionSession(model: model, state: "ticket")

        _ = try await session.decide(
            [.binary(instructions: "Is this urgent?")],
            options: systemOneOptions(
                extraBody: ["provider": ["order": ["b"]], "session_id": "s-1"],
                extraHeaders: ["traceparent": "00-request-01"]
            )
        )

        let recorded = try #require(host.recorded.first)
        let body = try requestBody(recorded)
        #expect(body["keep_alive"] as? Int == 300)
        #expect((body["provider"] as? [String: Any])?["order"] as? [String] == ["b"])
        #expect(body["session_id"] as? String == "s-1")
        #expect(body["model"] as? String == "my-model")
        let headers = Dictionary(uniqueKeysWithValues: recorded.headers.map { ($0.key.lowercased(), $0.value) })
        #expect(headers["x-title"] == "Example")
        #expect(headers["traceparent"] == "00-request-01")
    }

    @Test func sessionOptionsReachSystemOneRequest() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(
            model: try makeModel(host),
            state: "ticket",
            options: systemOneOptions(extraBody: ["session_id": "s-2"])
        )

        _ = try await session.probability(of: "Is this urgent?")

        let body = try requestBody(try #require(host.recorded.first))
        #expect(body["session_id"] as? String == "s-2")
    }

    @Test func requestHeaderReplacesDefaultHeaderInAnyCase() throws {
        var body: [String: JSONValue] = [:]
        var headers = ["X-Trace": "default", "X-Title": "Example"]
        let options = SystemOneDecisionModel.CustomOptions(extraHeaders: ["x-trace": "request"])

        try options.apply(to: &body, headers: &headers)

        #expect(headers == ["x-trace": "request", "X-Title": "Example"])
    }

    @Test func requestHeaderInOtherCaseReachesServer() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: try makeModel(host, headers: ["X-Trace": "default"]), state: "ticket")

        _ = try await session.decide(
            [.binary(instructions: "Is this urgent?")],
            options: systemOneOptions(extraHeaders: ["x-trace": "request"])
        )

        let recorded = try #require(host.recorded.first)
        let traces = recorded.headers.filter { $0.key.lowercased() == "x-trace" }
        #expect(traces.map(\.value) == ["request"])
    }

    @Test(arguments: ["model", "state", "questions", "images"])
    func requestOptionsRejectReservedBodyFieldBeforeRequest(key: String) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: try makeModel(host), state: "ticket")

        let expected = DecisionError.unsupportedOption(
            "CustomOptions.extraBody cannot set the reserved field \"\(key)\"."
        )
        await expectDecisionError(expected) {
            _ = try await session.decide(
                [.binary(instructions: "Is this urgent?")],
                options: systemOneOptions(extraBody: [key: "x", "seed": 1])
            )
        }
        #expect(host.recorded.isEmpty)
    }

    @Test(arguments: ["Authorization", "authorization", "Content-Type", "CONTENT-TYPE"])
    func requestOptionsRejectReservedHeaderBeforeRequest(name: String) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: try makeModel(host, apiKey: "secret"), state: "ticket")

        let expected = DecisionError.unsupportedOption(
            "CustomOptions.extraHeaders cannot set the reserved header \"\(name)\"."
        )
        await expectDecisionError(expected) {
            _ = try await session.decide(
                [.binary(instructions: "Is this urgent?")],
                options: systemOneOptions(extraHeaders: [name: "x", "traceparent": "y"])
            )
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func requestOptionsForAnotherModelTypeAreIgnored() async throws {
        var options = DecisionOptions(cacheKey: "c", userID: "u")
        options[custom: ThresholdDecisionModel.self] = .init(probability: 0.9)
        let build = { (host: StubURLProtocol.Host) -> any DecisionModel in
            try! makeModel(host, headers: ["X-Title": "Example"], extraBody: ["keep_alive": 300])
        }
        let questions: [Question] = [.binary(instructions: "Is this urgent?")]
        let plain = try await record(questions, about: "ticket", with: build)

        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "m", "answers": {}}"#)
        _ = try? await DecisionSession(model: build(host), state: "ticket", options: options).decide(questions)
        let withOptions = try #require(host.recorded.first)

        #expect(withOptions.body == plain.body)
        #expect(withOptions.headers == plain.headers)
    }

    @Test(arguments: 0 ..< batches.count)
    func jevAndOllamaIgnoreSystemOneRequestOptions(index: Int) async throws {
        let (state, questions) = Self.batches[index]
        let options = systemOneOptions(extraBody: ["seed": 1], extraHeaders: ["X-Title": "Example"])
        let builders: [(StubURLProtocol.Host) -> any DecisionModel] = [
            { host in JevDecisionModel(baseURL: host.baseURL, apiKey: "key", session: StubURLProtocol.makeSession()) },
            { host in
                OllamaDecisionModel(
                    modelID: "nimble",
                    baseURL: host.baseURL,
                    apiKey: "key",
                    keepAlive: 300,
                    session: StubURLProtocol.makeSession()
                )
            },
        ]
        for build in builders {
            let plain = try await record(questions, about: state, with: build)
            let host = StubURLProtocol.Host()
            host.enqueue(json: #"{"model": "m", "answers": {}}"#)
            _ = try? await DecisionSession(model: build(host), state: state, options: options).decide(questions)
            let withOptions = try #require(host.recorded.first)

            #expect(withOptions.body == plain.body)
            #expect(withOptions.headers == plain.headers)
        }
    }
}

// MARK: - Images

/// The bytes of a JPEG image's start marker, which encode as `/9j/`.
private let jpeg = Data([0xFF, 0xD8, 0xFF])

/// The bytes of a PNG image's signature, which encode as `iVBORw==`.
private let png = Data([0x89, 0x50, 0x4E, 0x47])

private func makeImageModel(
    _ host: StubURLProtocol.Host,
    imageEncoding: SystemOneDecisionModel.ImageEncoding?,
    capabilities: DecisionCapabilities = DecisionCapabilities(),
    extraBody: [String: JSONValue] = [:]
) throws -> SystemOneDecisionModel {
    try SystemOneDecisionModel(
        baseURL: host.baseURL,
        modelID: "my-model",
        capabilities: capabilities,
        imageEncoding: imageEncoding,
        extraBody: extraBody,
        session: StubURLProtocol.makeSession(),
        retryPolicy: .never
    )
}

@Suite("SystemOneDecisionModel images")
struct SystemOneDecisionModelImageTests {
    static let photoState = DecisionState.segments([
        .text("A photo from a customer's damage claim:"),
        .attachment(DecisionState.Attachment(imageData: jpeg, mimeType: "image/jpeg")),
    ])

    @Test func sendsDataURLImages() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(
            model: try makeImageModel(host, imageEncoding: .dataURL),
            state: Self.photoState
        )

        _ = try await session.probability(of: "Is the item damaged?")

        let recorded = try #require(host.recorded.first)
        let body = try #require(String(data: recorded.body, encoding: .utf8))
        #expect(
            body == #"{"images":["data:image\/jpeg;base64,\/9j\/"],"model":"my-model","#
                + #""questions":{"0":{"instructions":"Is the item damaged?","type":"noul"}},"#
                + #""state":"A photo from a customer's damage claim:"}"#
        )
    }

    @Test func sendsBase64Images() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(
            model: try makeImageModel(host, imageEncoding: .base64),
            state: Self.photoState
        )

        _ = try await session.probability(of: "Is the item damaged?")

        let body = try requestBody(try #require(host.recorded.first))
        #expect(body["images"] as? [String] == ["/9j/"])
        #expect(body["state"] as? String == "A photo from a customer's damage claim:")
    }

    @Test(arguments: [SystemOneDecisionModel.ImageEncoding.dataURL, .base64])
    func sendsSeveralImagesInSegmentOrder(encoding: SystemOneDecisionModel.ImageEncoding) async throws {
        let state = DecisionState.segments([
            .attachment(DecisionState.Attachment(imageData: png, mimeType: "image/png")),
            .text("Before:"),
            .text(""),
            .text("the box on arrival."),
            .attachment(DecisionState.Attachment(imageData: jpeg, mimeType: "image/jpeg")),
            .text("After: the box a day later."),
            .attachment(DecisionState.Attachment(imageData: png, mimeType: "image/png")),
        ])
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: try makeImageModel(host, imageEncoding: encoding), state: state)

        _ = try await session.probability(of: "Did the box get wetter?")

        let body = try requestBody(try #require(host.recorded.first))
        switch encoding {
        case .dataURL:
            #expect(
                body["images"] as? [String] == [
                    "data:image/png;base64,iVBORw==",
                    "data:image/jpeg;base64,/9j/",
                    "data:image/png;base64,iVBORw==",
                ]
            )
        default:
            #expect(body["images"] as? [String] == ["iVBORw==", "/9j/", "iVBORw=="])
        }
        // Text segments are joined by newlines, without empty segments,
        // as GeminiDecisionModel joins adjacent text segments.
        #expect(body["state"] as? String == "Before:\nthe box on arrival.\nAfter: the box a day later.")
    }

    @Test(arguments: [SystemOneDecisionModel.ImageEncoding.dataURL, .base64])
    func sendsStatesWithoutImagesUnchanged(encoding: SystemOneDecisionModel.ImageEncoding) async throws {
        let states: [DecisionState] = [
            "ticket",
            .json(["id": 7]),
            .segments([.text("A"), .text(""), .text("B")]),
        ]
        for state in states {
            let questions: [Question] = [.binary(instructions: "Is this urgent?")]
            let plain = try await record(questions, about: state) { try! makeImageModel($0, imageEncoding: nil) }
            let withImages = try await record(questions, about: state) {
                try! makeImageModel($0, imageEncoding: encoding)
            }
            #expect(withImages.body == plain.body)
        }
    }

    @Test func defaultRejectsImagesBeforeRequest() async throws {
        let host = StubURLProtocol.Host()
        let model = try makeImageModel(host, imageEncoding: nil)
        #expect(model.imageEncoding == nil)
        #expect(model.capabilities.supportedAttachmentKinds.isEmpty)
        let session = DecisionSession(model: model, state: Self.photoState)

        await expectDecisionError(
            DecisionError.unsupportedState("SystemOneDecisionModel does not support image attachments.")
        ) {
            _ = try await session.probability(of: "Is the item damaged?")
        }
        #expect(host.recorded.isEmpty)
    }

    @Test(arguments: [SystemOneDecisionModel.ImageEncoding.dataURL, .base64])
    func capabilitiesFollowImageEncoding(encoding: SystemOneDecisionModel.ImageEncoding) throws {
        let host = StubURLProtocol.Host()
        let declared = DecisionCapabilities(
            maximumQuestions: 8,
            supportedAttachmentKinds: Set(DecisionState.Attachment.Kind.allCases),
            maximumAttachments: 2
        )
        let sending = try makeImageModel(host, imageEncoding: encoding, capabilities: declared)
        #expect(sending.imageEncoding == encoding)
        #expect(sending.capabilities.supportedAttachmentKinds == [.image])
        #expect(sending.capabilities.maximumQuestions == 8)
        #expect(sending.capabilities.maximumAttachments == 2)

        let silent = try makeImageModel(host, imageEncoding: nil, capabilities: declared)
        #expect(silent.capabilities.supportedAttachmentKinds.isEmpty)
    }

    @Test(arguments: [DecisionState.Attachment.Kind.audio, .video, .document])
    func rejectsOtherAttachmentKindsBeforeRequest(kind: DecisionState.Attachment.Kind) async throws {
        let host = StubURLProtocol.Host()
        let state = DecisionState.segments([
            .text("Listen."),
            .attachment(
                DecisionState.Attachment(kind: kind, source: .data(jpeg, mimeType: "application/octet-stream"))
            ),
        ])
        let session = DecisionSession(model: try makeImageModel(host, imageEncoding: .dataURL), state: state)

        await expectDecisionError(
            DecisionError.unsupportedState(
                "SystemOneDecisionModel does not support \(kind.rawValue) attachments."
            )
        ) {
            _ = try await session.probability(of: "Is this urgent?")
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func rejectsImageURLBeforeRequest() async throws {
        let host = StubURLProtocol.Host()
        let state = DecisionState.segments([
            .attachment(
                DecisionState.Attachment(imageURL: URL(string: "https://example.com/a.jpg")!, mimeType: "image/jpeg")
            )
        ])
        let session = DecisionSession(model: try makeImageModel(host, imageEncoding: .dataURL), state: state)

        await expectDecisionError(
            DecisionError.unsupportedState(
                "SystemOneDecisionModel does not send attachment URLs. Pass the image bytes as data."
            )
        ) {
            _ = try await session.probability(of: "Is the item damaged?")
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func rejectsEmptyImageBeforeRequest() async throws {
        let host = StubURLProtocol.Host()
        let state = DecisionState.segments([
            .attachment(DecisionState.Attachment(imageData: Data(), mimeType: "image/jpeg"))
        ])
        let session = DecisionSession(model: try makeImageModel(host, imageEncoding: .base64), state: state)

        await expectDecisionError(
            DecisionError.unsupportedState("SystemOneDecisionModel does not send an empty image attachment.")
        ) {
            _ = try await session.probability(of: "Is the item damaged?")
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func reportsServerWithoutImageSupport() async throws {
        // llama.cpp returns 501 when the model or its projector does not read images.
        let host = StubURLProtocol.Host()
        host.enqueue(
            json:
                #"{"error": {"code": 501, "message": "image input is not supported", "type": "not_supported_error"}}"#,
            statusCode: 501
        )
        let session = DecisionSession(model: try makeImageModel(host, imageEncoding: .dataURL), state: Self.photoState)

        do {
            _ = try await session.probability(of: "Is the item damaged?")
            Issue.record("Expected the request to fail.")
        } catch let error as DecisionError {
            #expect(error.kind == .httpError)
            #expect(error.response?.status.code == 501)
            #expect(error.bodyText?.contains("image input is not supported") == true)
        }
        #expect(host.recorded.count == 1)
    }

    @Test func extraBodyCannotSetImages() async throws {
        let host = StubURLProtocol.Host()
        #expect(throws: SystemOneDecisionModel.ConfigurationError(kind: .reservedBodyField, key: "images")) {
            _ = try makeImageModel(host, imageEncoding: .dataURL, extraBody: ["images": ["data:,"]])
        }

        host.enqueue(json: okResponse)
        var options = DecisionOptions()
        options[custom: SystemOneDecisionModel.self] = .init(extraBody: ["images": ["data:,"]])
        let session = DecisionSession(model: try makeImageModel(host, imageEncoding: .dataURL), state: "ticket")
        let expected = DecisionError.unsupportedOption(
            "CustomOptions.extraBody cannot set the reserved field \"images\"."
        )
        await expectDecisionError(expected) {
            _ = try await session.probability(of: "Is this urgent?", options: options)
        }
        #expect(host.recorded.isEmpty)

        // The encoder also skips the field, so that no path can replace the images.
        let request = SystemOneRequest(
            model: "my-model",
            state: Self.photoState,
            questions: ["0": SystemOneQuestion(.binary(instructions: "Q?"))],
            imageEncoding: .base64,
            extraBody: ["images": ["other"]]
        )
        let body = try #require(
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(request)) as? [String: Any]
        )
        #expect(body["images"] as? [String] == ["/9j/"])
    }

    /// Decodes a response that llama.cpp's `llama-server` 1.0.0 returned
    /// for a picture of a red circle sent as a data URL,
    /// with `LiquidAI/d1-Omni-2B-GGUF:Q8_0`.
    @Test func decodesLlamaCppImageResponse() async throws {
        let url = try #require(
            Bundle.module.url(
                forResource: "llama-cpp-image-response",
                withExtension: "json",
                subdirectory: "Fixtures/SystemOne"
            )
        )
        let host = StubURLProtocol.Host()
        host.enqueue(json: String(decoding: try Data(contentsOf: url), as: UTF8.self))
        let session = DecisionSession(model: try makeImageModel(host, imageEncoding: .dataURL), state: Self.photoState)

        let response = try await session.decide([
            .binary(instructions: "Is the shape in the picture red?"),
            .choice(
                instructions: "What shape is in the picture?",
                options: [ChoiceOption("circle"), ChoiceOption("square"), ChoiceOption("triangle")]
            ),
        ])

        #expect(response.modelID == "LiquidAI/d1-Omni-2B-GGUF:Q8_0")
        #expect(
            try response.answers() == [
                .binary(Binary(probability: 0.9365451169408922)),
                .choice(
                    Choice(
                        "circle",
                        [
                            "circle": 0.9717115522001465,
                            "square": 0.01730959556979208,
                            "triangle": 0.010978852230061429,
                        ],
                        confidence: 0.9717115522001465
                    )
                ),
            ]
        )
        #expect(response.usage == DecisionSession.Usage(inputTokenCount: 210, outputTokenCount: 0))
    }

    @Test func jevAndOllamaSendNoImages() {
        #expect(SystemOneDecisionModel.jev(apiKey: "key").imageEncoding == nil)
        #expect(SystemOneDecisionModel.ollama(modelID: "nimble", apiKey: nil).imageEncoding == nil)
        #expect(JevDecisionModel(apiKey: "key").capabilities.supportedAttachmentKinds.isEmpty)
        #expect(OllamaDecisionModel(modelID: "nimble", apiKey: nil).capabilities.supportedAttachmentKinds.isEmpty)
    }
}
