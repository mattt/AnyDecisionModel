import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

private let okResponse = """
    {"model": "jev-1.13.0", "answers": {"0": {"noul": 0.75}}, "usage": {"input_tokens": 42, "output_tokens": 0}}
    """

private let fastRetries = RetryPolicy(
    strategy: .constant(duration: 0.001),
    maximumInterval: 0.01,
    maximumRetries: 3
)

private func makeModel(
    _ host: StubURLProtocol.Host,
    apiKey: String? = "test-key",
    retryPolicy: RetryPolicy = fastRetries
) -> SystemOneDecisionModel {
    SystemOneDecisionModel.jev(
        baseURL: host.baseURL,
        apiKey: apiKey,
        session: StubURLProtocol.makeSession(),
        retryPolicy: retryPolicy
    )
}

/// Sends questions through a Jev model and returns the request body.
private func requestBody(
    state: DecisionState = "state",
    questions: [Question]
) async throws -> [String: Any] {
    let host = StubURLProtocol.Host()
    // The response has no answers, so every decision fails after the request is recorded.
    host.enqueue(json: #"{"model": "m", "answers": {}}"#)
    _ = try? await DecisionSession(model: makeModel(host), state: state).decide(questions)
    let recorded = try #require(host.recorded.first)
    return try #require(try JSONSerialization.jsonObject(with: recorded.body) as? [String: Any])
}

private func requestQuestion(_ question: Question) async throws -> [String: Any] {
    let body = try await requestBody(questions: [question])
    let questions = try #require(body["questions"] as? [String: [String: Any]])
    return try #require(questions["0"])
}

@Suite("SystemOneDecisionModel.jev")
struct SystemOneJevTests {
    @Test func sendsRequestAndDecodesAnswer() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: makeModel(host), state: .text("A 6 sided die rolled a 3."))

        let probability = try await session.probability(of: "Is the number rolled odd?")
        #expect(probability == 0.75)

        let recorded = try #require(host.recorded.first)
        #expect(recorded.headers["Authorization"] == "Bearer test-key")
        let body = try #require(try JSONSerialization.jsonObject(with: recorded.body) as? [String: Any])
        #expect(body["model"] as? String == "jev-latest")
        #expect(body["state"] as? String == "A 6 sided die rolled a 3.")
        let questions = try #require(body["questions"] as? [String: [String: Any]])
        #expect(questions["0"]?["type"] as? String == "noul")
    }

    @Test func batchResponseIncludesModelAndUsage() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "jev-1.13.0",
                 "answers": {
                   "0": {"choice": "billing", "probabilities": {"billing": 0.8, "sales": 0.2}, "confidence": 0.65},
                   "1": {"noul": 0.9}
                 },
                 "usage": {"input_tokens": 99, "output_tokens": 0}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")
        let response = try await session.decide([
            .choice(instructions: "Team?", options: [ChoiceOption("billing"), ChoiceOption("sales")]),
            .binary(instructions: "Urgent?"),
        ])
        #expect(response.modelID == "jev-1.13.0")
        #expect(response.usage.inputTokenCount == 99)
        guard case .choice(let choice) = try response.answers()[0] else {
            Issue.record("Expected a choice answer.")
            return
        }
        // Remote confidence is kept as it is.
        #expect(choice.confidence == 0.65)
        #expect(try response.answers()[1] == .binary(Binary(probability: 0.9)))
    }

    @Test func typedChoicePreservesRemoteConfidence() async throws {
        enum Coin: String, Choosable {
            case heads, tails
        }
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "jev", "answers": {"0": {"choice": "tails", "probabilities": {"heads": 0.4, "tails": 0.6}, "confidence": 0.02}}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "I flipped a coin.")
        let result = try await session.choice("How did the coin land?", from: Coin.self)
        #expect(result.value == .tails)
        #expect(result.probability(of: .heads) == 0.4)
        #expect(result.distribution.map(\.option) == [.heads, .tails])
        #expect(result.confidence == 0.02)
    }

    // MARK: - Wire format

    @Test func binaryQuestionUsesNoulWireName() async throws {
        let object = try await requestQuestion(.binary(instructions: "Is the number odd?"))
        #expect(object["type"] as? String == "noul")
        #expect(object["instructions"] as? String == "Is the number odd?")
        #expect(object["criteria"] == nil)
    }

    @Test func binaryCriteriaUseTrueAndFalseKeys() async throws {
        let object = try await requestQuestion(
            .binary(
                instructions: "Is it urgent?",
                criteria: BinaryCriteria(whenTrue: "needs action today", whenFalse: "can wait")
            )
        )
        let criteria = try #require(object["criteria"] as? [String: String])
        #expect(criteria == ["true": "needs action today", "false": "can wait"])
    }

    @Test func choiceCriteriaMapOptionsToDescriptionsOrNull() async throws {
        let object = try await requestQuestion(
            .choice(
                instructions: "Route this ticket.",
                options: [ChoiceOption("billing", description: "payments"), ChoiceOption("sales")]
            )
        )
        #expect(object["type"] as? String == "choice")
        let criteria = try #require(object["criteria"] as? [String: Any])
        #expect(criteria["billing"] as? String == "payments")
        #expect(criteria["sales"] is NSNull)
    }

    @Test func scoreCriteriaAreAnOrderedArray() async throws {
        let object = try await requestQuestion(
            .score(instructions: "How frustrated?", levels: ["Calm", "Frustrated", "Very angry"])
        )
        #expect(object["type"] as? String == "score")
        #expect(object["criteria"] as? [String] == ["Calm", "Frustrated", "Very angry"])
    }

    @Test func structuredStateIsSentAsJSON() async throws {
        let body = try await requestBody(
            state: .json(["ticket": "charged twice", "priority": 2, "tags": ["billing"]]),
            questions: [.binary(instructions: "Urgent?")]
        )
        #expect(body["model"] as? String == "jev-latest")

        let state = try #require(body["state"] as? [String: Any])
        #expect(state["ticket"] as? String == "charged twice")
        #expect(state["priority"] as? Int == 2)
        #expect(state["tags"] as? [String] == ["billing"])
    }

    @Test func textStateIsSentAsString() async throws {
        let body = try await requestBody(state: .text("hello"), questions: [.binary(instructions: "x")])
        #expect(body["state"] as? String == "hello")
    }

    @Test func questionsAreKeyedByPosition() async throws {
        let body = try await requestBody(
            questions: [
                .binary(instructions: "First?"),
                .score(instructions: "Second?", levels: ["low", "high"]),
            ]
        )
        let questions = try #require(body["questions"] as? [String: [String: Any]])
        #expect(questions.keys.sorted() == ["0", "1"])
        #expect(questions["0"]?["instructions"] as? String == "First?")
        #expect(questions["1"]?["instructions"] as? String == "Second?")
    }

    @Test func decodesJevResponse() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {
                  "model": "jev-1.13.0",
                  "answers": {
                    "2": {"score": 1.5, "legend": ["Calm", "Frustrated", "Very angry"],
                          "probabilities": {"0": 0.1, "1": 0.3, "2": 0.6}, "confidence": 0.4},
                    "0": {"noul": 0.97},
                    "1": {"choice": "billing", "probabilities": {"billing": 0.9, "sales": 0.1}, "confidence": 0.8}
                  },
                  "usage": {"input_tokens": 120, "output_tokens": 0},
                  "latency_ms": 31
                }
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "state")
        let response = try await session.decide([
            .binary(instructions: "Odd?"),
            .choice(instructions: "Team?", options: [ChoiceOption("billing"), ChoiceOption("sales")]),
            .score(instructions: "Anger?", levels: ["Calm", "Frustrated", "Very angry"]),
        ])
        #expect(response.modelID == "jev-1.13.0")
        #expect(response.usage == DecisionSession.Usage(inputTokenCount: 120, outputTokenCount: 0))
        #expect(
            try response.answers() == [
                .binary(Binary(probability: 0.97)),
                .choice(Choice("billing", ["billing": 0.9, "sales": 0.1], confidence: 0.8)),
                .score(
                    Score(
                        value: 1.5,
                        probabilities: [0.1, 0.3, 0.6],
                        confidence: 0.4,
                        levels: ["Calm", "Frustrated", "Very angry"]
                    )
                ),
            ]
        )
        #expect(response.testDiagnostics.isEmpty)
    }

    /// The answer's levels come from the question, so the decoder ignores the legend.
    @Test func ignoresLegendThatIsNotAListOfStrings() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "m", "answers": {"0": {"score": 0.5, "legend": [{"level": 0}, {"level": 1}],
                                                 "probabilities": {"0": 0.5, "1": 0.5}, "confidence": 0}}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "state")
        let answer = try await session.decide(.score(instructions: "x", levels: ["low", "high"]))
        #expect(
            answer == .score(Score(value: 0.5, probabilities: [0.5, 0.5], confidence: 0, levels: ["low", "high"]))
        )
    }

    @Test func missingUsageDecodesAsNil() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "m", "answers": {"0": {"noul": 0.5}}}"#)
        let session = DecisionSession(model: makeModel(host), state: "state")
        let response = try await session.decide([.binary(instructions: "x")])
        #expect(response.usage == DecisionSession.Usage())
    }

    @Test(
        arguments: [
            #"{"model": "m", "answers": {"0": {"probabilities": {}}}}"#,
            #"{"model": "m", "answers": {"0": {"noul": "high"}}}"#,
            #"{"model": "m", "answers": {"0": {"score": 1, "probabilities": {"1": 0.5, "2": 0.5}, "confidence": 0}}}"#,
            #"{"model": "m", "answers": {"0": {"choice": "a", "probabilities": {"a": 1}}}}"#,
            #"{"answers": {}}"#,
        ]
    )
    func rejectsResponsesThatDoNotDecode(json: String) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: json)
        let session = DecisionSession(model: makeModel(host), state: "state")
        do {
            _ = try await session.decide(.binary(instructions: "x"))
            Issue.record("Expected an error.")
        } catch let error as DecisionError where error.kind == .decodingError {
            // The response fails to decode, before it is checked against the question.
            #expect(!error.message.hasPrefix("Invalid response: Question"))
            #expect(error.underlyingError is DecodingError)
        }
    }

    // MARK: - Errors and retries

    @Test(arguments: [401, 422, 500])
    func reportsHTTPErrorsWithoutRetry(statusCode: Int) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": "nope"}"#, statusCode: statusCode, headers: ["X-Request-Id": "abc"])
        let session = DecisionSession(model: makeModel(host), state: "state")

        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.kind == (statusCode == 401 ? .authenticationFailed : .httpError))
            #expect(error.response?.status.code == statusCode)
            #expect(error.bodyText?.contains("nope") == true)
            #expect(error.header("x-request-id") == "abc")
        }
        #expect(host.recorded.count == 1)
    }

    @Test(arguments: [429, 503, 529])
    func retriesRateLimitAndOverload(statusCode: Int) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: "{}", statusCode: statusCode, headers: ["Retry-After": "0"])
        host.enqueue(json: "{}", statusCode: statusCode)
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: makeModel(host), state: "state")

        let probability = try await session.probability(of: "Question?")
        #expect(probability == 0.75)
        #expect(host.recorded.count == 3)
    }

    @Test func stopsAfterMaximumRetries() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": "first"}"#, statusCode: 529, headers: ["Retry-After": "1"])
        host.enqueue(json: #"{"error": "second"}"#, statusCode: 529, headers: ["Retry-After": "1"])
        host.enqueue(
            json: #"{"error": "final"}"#,
            statusCode: 529,
            headers: ["Retry-After": "1", "X-Attempt": "final"]
        )
        host.enqueue(json: okResponse)
        let policy = RetryPolicy(
            strategy: .constant(duration: 0.001),
            maximumInterval: 0.001,
            maximumRetries: 2
        )
        let model = makeModel(host, retryPolicy: policy)
        let session = DecisionSession(model: model, state: "state")

        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.kind == .httpError)
            #expect(error.isRetryable)
            #expect(error.retryAfter == .seconds(1))
            #expect(error.response?.status.code == 529)
            #expect(error.bodyText == #"{"error": "final"}"#)
            #expect(error.header("retry-after") == "1")
            #expect(error.header("x-attempt") == "final")
        }
        #expect(host.recorded.count == 3)
    }

    /// Jev retries the same status codes as version 0.9,
    /// which retried an HTTP failure whose status code is in the policy's `retryableStatusCodes`
    /// and ignored every other error.
    @Test(
        arguments: [
            Set([429, 503, 529]),
            Set([401, 402, 403, 408, 500, 502, 504]),
            Set<Int>(),
        ]
    )
    func retriesTheSameStatusCodesAsVersionZeroNine(retryableStatusCodes: Set<Int>) async throws {
        let policy = RetryPolicy(
            strategy: .constant(duration: 60),
            maximumInterval: 0.001,
            maximumRetries: 1,
            retryableStatusCodes: retryableStatusCodes
        )
        for statusCode in 300 ..< 600 {
            let host = StubURLProtocol.Host()
            host.enqueue(json: #"{"error": "x"}"#, statusCode: statusCode, headers: ["Retry-After": "0"])
            host.enqueue(json: okResponse)
            let session = DecisionSession(model: makeModel(host, retryPolicy: policy), state: "state")

            let retried = retryableStatusCodes.contains(statusCode)
            do {
                let probability = try await session.probability(of: "Question?")
                #expect(retried, "status \(statusCode)")
                #expect(probability == 0.75)
            } catch let error as DecisionError {
                #expect(!retried, "status \(statusCode)")
                #expect(error.response?.status.code == statusCode)
            }
            #expect(host.recorded.count == (retried ? 2 : 1), "status \(statusCode)")
        }
    }

    /// The default policy keeps its 0.9 status codes,
    /// so a timeout status is not retried even though the error is retryable.
    @Test(arguments: [408, 504])
    func defaultPolicyDoesNotRetryTimeoutStatus(statusCode: Int) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: "{}", statusCode: statusCode)
        host.enqueue(json: okResponse)
        let session = DecisionSession(
            model: makeModel(host, retryPolicy: .default),
            state: "state"
        )

        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.kind == .timedOut)
            #expect(error.isRetryable)
        }
        #expect(host.recorded.count == 1)
    }

    /// A request that fails on the way throws the URL session's own error,
    /// and it is not retried, as in version 0.9.
    @Test(arguments: [URLError.Code.timedOut, .networkConnectionLost, .cannotFindHost, .cancelled])
    func urlErrorsPassThroughWithoutRetry(failure: URLError.Code) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(failure: failure)
        host.enqueue(json: okResponse)
        let session = DecisionSession(model: makeModel(host), state: "state")

        await #expect {
            _ = try await session.probability(of: "Question?")
        } throws: { error in
            (error as? URLError)?.code == failure
        }
        #expect(host.recorded.count == 1)
    }

    @Test func eachRequestUsesIndependentRetrier() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: "{}", statusCode: 429)
        host.enqueue(json: okResponse)
        host.enqueue(json: "{}", statusCode: 429)
        host.enqueue(json: okResponse)
        let policy = RetryPolicy(
            strategy: .constant(duration: 0),
            maximumRetries: 1
        )
        let session = DecisionSession(
            model: makeModel(host, retryPolicy: policy),
            state: "state"
        )

        _ = try await session.probability(of: "First question?")
        _ = try await session.probability(of: "Second question?")

        #expect(host.recorded.count == 4)
    }

    @Test func neverPolicyDoesNotRetry() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": "busy"}"#, statusCode: 429)
        host.enqueue(json: okResponse)
        let session = DecisionSession(
            model: makeModel(host, retryPolicy: .never),
            state: "state"
        )

        await #expect(throws: DecisionError.self) {
            _ = try await session.probability(of: "Question?")
        }
        #expect(host.recorded.count == 1)
    }

    @Test func retriesCustomStatusCode() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: "{}", statusCode: 502)
        host.enqueue(json: okResponse)
        let policy = RetryPolicy(
            strategy: .constant(duration: 0),
            maximumRetries: 1,
            retryableStatusCodes: [502]
        )
        let session = DecisionSession(
            model: makeModel(host, retryPolicy: policy),
            state: "state"
        )

        let probability = try await session.probability(of: "Question?")
        #expect(probability == 0.75)
        #expect(host.recorded.count == 2)
    }

    @Test func retryAfterSecondsReplacesGeneratedDelay() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: "{}", statusCode: 429, headers: ["Retry-After": "0"])
        host.enqueue(json: okResponse)
        let policy = RetryPolicy(
            strategy: .constant(duration: 60),
            maximumRetries: 1
        )
        let session = DecisionSession(
            model: makeModel(host, retryPolicy: policy),
            state: "state"
        )

        let probability = try await session.probability(of: "Question?")
        #expect(probability == 0.75)
        #expect(host.recorded.count == 2)
    }

    @Test func retryAfterHTTPDateReplacesGeneratedDelay() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: "{}",
            statusCode: 529,
            headers: ["Retry-After": "Wed, 21 Oct 2015 07:27:00 GMT"]
        )
        host.enqueue(json: okResponse)
        let policy = RetryPolicy(
            strategy: .constant(duration: 60),
            maximumRetries: 1
        )
        let session = DecisionSession(
            model: makeModel(host, retryPolicy: policy),
            state: "state"
        )

        let probability = try await session.probability(of: "Question?")
        #expect(probability == 0.75)
        #expect(host.recorded.count == 2)
    }

    @Test func rejectsMalformedResponseBody() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: "not json")
        let session = DecisionSession(model: makeModel(host), state: "state")
        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError where error.kind == .decodingError {
        }
    }

    @Test func rejectsResponseThatDoesNotMatchQuestions() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "jev", "answers": {"other": {"noul": 0.5}}}"#)
        let session = DecisionSession(model: makeModel(host), state: "state")
        await expectDecisionError(
            DecisionError.invalidResponse("No answer for the question at index 0.", questionIndex: 0)
        ) {
            _ = try await session.probability(of: "Question?")
        }
    }

    @Test func missingCredentialsFailBeforeRequest() async throws {
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: makeModel(host, apiKey: nil), state: "state")
        await expectDecisionError(DecisionError.missingCredentials) {
            _ = try await session.probability(of: "Question?")
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func cancellationPropagates() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: okResponse, delay: 120)
        let session = DecisionSession(model: makeModel(host), state: "state")

        let task = Task { try await session.probability(of: "Question?") }
        defer { task.cancel() }
        // The stub delays its response for two minutes,
        // so the request is still in flight when the test cancels it.
        try await host.waitForRequests()
        // The URL session reports a request that is cancelled in flight with its own error.
        await #expect {
            _ = try await task.valueAfterCancellation()
        } throws: { error in
            (error as? URLError)?.code == .cancelled
        }
    }

    @Test func cancellationStopsRetryBackoff() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: "{}", statusCode: 429, headers: ["Retry-After": "3600"])
        let policy = RetryPolicy(
            strategy: .constant(duration: 3_600),
            maximumInterval: 3_600,
            maximumRetries: 3
        )
        let model = makeModel(host, retryPolicy: policy)
        let session = DecisionSession(model: model, state: "state")

        let task = Task { try await session.probability(of: "Question?") }
        try await host.waitForRequests()
        // The stub answers the first request at once with a 429,
        // so after this short pause the model is usually in its one-hour backoff.
        // If the runner is slow and the request is still in flight,
        // cancellation stops it there, and the test still passes.
        try await Task.sleep(for: .milliseconds(100))
        await #expect {
            _ = try await task.valueAfterCancellation()
        } throws: { error in
            // A cancelled backoff throws `CancellationError`;
            // a request still in flight throws the URL session's `URLError`.
            error is CancellationError || (error as? URLError)?.code == .cancelled
        }
        #expect(host.recorded.count == 1)
    }

    @Test func environmentKeyPrefersTypesafeAIVariable() {
        #expect(
            SystemOneDecisionModel.jevEnvironmentAPIKey(from: ["TYPESAFE_AI_API_KEY": "a", "TYPESAFE_API_KEY": "b"])
                == "a"
        )
        #expect(SystemOneDecisionModel.jevEnvironmentAPIKey(from: ["TYPESAFE_API_KEY": "b"]) == "b")
        #expect(
            SystemOneDecisionModel.jevEnvironmentAPIKey(from: ["TYPESAFE_AI_API_KEY": " ", "TYPESAFE_API_KEY": "b"])
                == "b"
        )
        #expect(SystemOneDecisionModel.jevEnvironmentAPIKey(from: [:]) == nil)
    }

    @Test func descriptionOmitsAPIKey() {
        let model = SystemOneDecisionModel.jev(apiKey: "secret-value")
        #expect(!String(describing: model).contains("secret-value"))
        #expect(!String(reflecting: model).contains("secret-value"))
    }
}
