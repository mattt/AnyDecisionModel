import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

private func makeModel(
    _ host: StubURLProtocol.Host,
    apiKey: String? = nil,
    modelID: String = "nimble",
    keepAlive: TimeInterval? = nil,
    retryPolicy: RetryPolicy? = nil
) -> SystemOneDecisionModel {
    guard let retryPolicy else {
        // Leave the argument out, so the tests use the factory's default.
        return SystemOneDecisionModel.ollama(
            modelID: modelID,
            baseURL: host.baseURL,
            apiKey: apiKey,
            keepAlive: keepAlive,
            session: StubURLProtocol.makeSession()
        )
    }
    return SystemOneDecisionModel.ollama(
        modelID: modelID,
        baseURL: host.baseURL,
        apiKey: apiKey,
        keepAlive: keepAlive,
        session: StubURLProtocol.makeSession(),
        retryPolicy: retryPolicy
    )
}

private func requestBody(_ host: StubURLProtocol.Host) throws -> [String: Any] {
    let recorded = try #require(host.recorded.first)
    return try #require(try JSONSerialization.jsonObject(with: recorded.body) as? [String: Any])
}

@Suite("SystemOneDecisionModel.ollama")
struct SystemOneOllamaTests {
    @Test func sendsRequestAndDecodesAnswers() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "nimble",
                 "answers": {
                   "0": {"type": "choice", "choice": "bug",
                         "probabilities": {"billing": 0.0125, "bug": 0.9781, "account": 0.0094},
                         "confidence": 0.8906},
                   "1": {"type": "noul", "noul": 0.959}
                 },
                 "usage": {"input_tokens": 174, "output_tokens": 1}}
                """
        )
        let session = DecisionSession(
            model: makeModel(host),
            state: .text("Our checkout has returned 500 errors since 9am.")
        )

        let response = try await session.decide([
            .choice(
                instructions: "Which label fits this ticket?",
                options: [
                    ChoiceOption("billing", description: "Payments and refunds"),
                    ChoiceOption("bug", description: "Software errors"),
                    ChoiceOption("account"),
                ]
            ),
            .binary(instructions: "Is the customer requesting a refund?"),
        ])

        #expect(response.modelID == "nimble")
        #expect(response.usage.inputTokenCount == 174)
        #expect(response.usage.outputTokenCount == 1)
        #expect(
            try response.answers()[0]
                == .choice(Choice("bug", ["billing": 0.0125, "bug": 0.9781, "account": 0.0094], confidence: 0.8906))
        )
        #expect(try response.answers()[1] == .binary(Binary(probability: 0.959)))

        let recorded = try #require(host.recorded.first)
        #expect(recorded.headers["Authorization"] == nil)

        let body = try requestBody(host)
        #expect(body["model"] as? String == "nimble")
        #expect(body["state"] as? String == "Our checkout has returned 500 errors since 9am.")
        #expect(body["keep_alive"] == nil)
        let questions = try #require(body["questions"] as? [String: [String: Any]])
        #expect(questions["0"]?["type"] as? String == "choice")
        #expect(questions["1"]?["type"] as? String == "noul")
        let criteria = try #require(questions["0"]?["criteria"] as? [String: Any])
        #expect(criteria["billing"] as? String == "Payments and refunds")
        #expect(criteria["account"] is NSNull)
    }

    @Test func decodesScoreLegendObject() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "nimble",
                 "answers": {
                   "0": {"type": "score", "score": 0.8308,
                         "legend": {"0": "Routine", "1": "Soon", "2": "Immediate"},
                         "probabilities": {"0": 0.25, "1": 0.6692, "2": 0.0808},
                         "confidence": 0.1234}
                 },
                 "usage": {"input_tokens": 200, "output_tokens": 2}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        let response = try await session.decide([
            .score(instructions: "How urgent is this?", levels: ["Routine", "Soon", "Immediate"])
        ])

        #expect(
            try response.answers()[0]
                == .score(
                    Score(
                        value: 0.8308,
                        probabilities: [0.25, 0.6692, 0.0808],
                        confidence: 0.1234,
                        levels: ["Routine", "Soon", "Immediate"]
                    )
                )
        )
    }

    @Test func sendsAPIKeyAndKeepAlive() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "clef:cloud", "answers": {"0": {"type": "noul", "noul": 0.5}},
                 "usage": {"input_tokens": 10, "output_tokens": 1}}
                """
        )
        let model = makeModel(host, apiKey: "test-key", modelID: "clef:cloud", keepAlive: 300)
        let session = DecisionSession(model: model, state: "ticket")

        let probability = try await session.probability(of: "Is this urgent?")
        #expect(probability == 0.5)

        let recorded = try #require(host.recorded.first)
        #expect(recorded.headers["Authorization"] == "Bearer test-key")
        #expect(!model.description.contains("test-key"))

        let body = try requestBody(host)
        #expect(body["model"] as? String == "clef:cloud")
        #expect((body["keep_alive"] as? NSNumber)?.doubleValue == 300)
    }

    @Test func sendsZeroKeepAlive() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "nimble", "answers": {"0": {"type": "noul", "noul": 0.5}}}"#)
        let session = DecisionSession(model: makeModel(host, keepAlive: 0), state: "ticket")

        _ = try await session.probability(of: "Is this urgent?")

        let recorded = try #require(host.recorded.first)
        // Zero unloads the model, while a missing field uses the server's setting.
        #expect(String(decoding: recorded.body, as: UTF8.self).contains(#""keep_alive":0,"#))
    }

    @Test func environmentAPIKey() {
        #expect(SystemOneDecisionModel.ollamaEnvironmentAPIKey(from: ["OLLAMA_API_KEY": " abc "]) == "abc")
        #expect(SystemOneDecisionModel.ollamaEnvironmentAPIKey(from: ["OLLAMA_API_KEY": "  "]) == nil)
        #expect(SystemOneDecisionModel.ollamaEnvironmentAPIKey(from: [:]) == nil)
    }

    @Test func errorResponse() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": "model 'nope' not found"}"#, statusCode: 404)
        let session = DecisionSession(model: makeModel(host, modelID: "nope"), state: "ticket")

        do {
            _ = try await session.probability(of: "Is this urgent?")
            Issue.record("Expected the request to fail.")
        } catch let error as DecisionError {
            #expect(error.kind == .httpError)
            #expect(error.response?.status.code == 404)
            #expect(error.bodyText?.contains("not found") == true)
        }
    }

    @Test func defaultDoesNotRetry() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": "server busy"}"#, statusCode: 503, headers: ["Retry-After": "0"])
        host.enqueue(json: #"{"model": "nimble", "answers": {}}"#)
        let model = makeModel(host)
        #expect(model.retryPolicy == .never)
        let session = DecisionSession(model: model, state: "ticket")

        do {
            _ = try await session.probability(of: "Is this urgent?")
            Issue.record("Expected the request to fail.")
        } catch let error as DecisionError {
            #expect(error.response?.status.code == 503)
        }
        #expect(host.recorded.count == 1)
    }

    @Test func retriesWithPolicy() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": "server busy"}"#, statusCode: 503, headers: ["Retry-After": "0"])
        host.enqueue(
            json: #"{"model": "nimble", "answers": {"0": {"type": "noul", "noul": 0.6}}}"#
        )
        let policy = RetryPolicy(strategy: .constant(duration: 0.001), maximumRetries: 1)
        let session = DecisionSession(model: makeModel(host, retryPolicy: policy), state: "ticket")

        let probability = try await session.probability(of: "Is this urgent?")

        #expect(probability == 0.6)
        #expect(host.recorded.count == 2)
    }

    @Test func missingAnswer() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "nimble", "answers": {}, "usage": {"input_tokens": 1, "output_tokens": 0}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        await expectDecisionError(
            DecisionError.invalidResponse("No answer for the question at index 0.", questionIndex: 0)
        ) {
            _ = try await session.probability(of: "Is this urgent?")
        }
    }

    @Test func returnsRoundedProbabilitiesUnchanged() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "nimble",
                 "answers": {
                   "0": {"type": "score", "score": 1.12,
                         "probabilities": {"0": 0.03, "1": 0.83, "2": 0.15},
                         "confidence": 0.61},
                   "1": {"type": "choice", "choice": "bug",
                         "probabilities": {"billing": 0.03, "bug": 0.83, "account": 0.15},
                         "confidence": 0.61}
                 },
                 "usage": {"input_tokens": 200, "output_tokens": 2}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        let response = try await session.decide([
            .score(instructions: "How urgent is this?", levels: ["Routine", "Soon", "Immediate"]),
            .choice(
                instructions: "Which label fits this ticket?",
                options: [ChoiceOption("billing"), ChoiceOption("bug"), ChoiceOption("account")]
            ),
        ])

        #expect(
            try response.answers() == [
                .score(
                    Score(
                        value: 1.12,
                        probabilities: [0.03, 0.83, 0.15],
                        confidence: 0.61,
                        levels: ["Routine", "Soon", "Immediate"]
                    )
                ),
                .choice(Choice("bug", ["billing": 0.03, "bug": 0.83, "account": 0.15], confidence: 0.61)),
            ]
        )
    }

    @Test func returnsRoundedScoreUnchanged() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "nimble",
                 "answers": {
                   "0": {"type": "score", "score": 1.12,
                         "probabilities": {"0": 0.03, "1": 0.83, "2": 0.15},
                         "confidence": 0.61}
                 },
                 "usage": {"input_tokens": 200, "output_tokens": 2}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        let score = try await session.score("How urgent is this?", levels: ["Routine", "Soon", "Immediate"])

        #expect(score.value == 1.12)
        #expect(score.probabilities == [0.03, 0.83, 0.15])
        #expect(score.confidence == 0.61)
        #expect(score.mostLikelyLevelIndex == 1)
    }

    @Test func rejectsProbabilitiesFarFromOne() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "nimble",
                 "answers": {
                   "0": {"type": "score", "score": 1.12,
                         "probabilities": {"0": 0.25, "1": 0.75, "2": 0.5},
                         "confidence": 0.61}
                 },
                 "usage": {"input_tokens": 200, "output_tokens": 2}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        await expectDecisionError(
            DecisionError.invalidResponse("Question at index 0: The probabilities sum to 1.5, not 1.", questionIndex: 0)
        ) {
            _ = try await session.score("How urgent is this?", levels: ["Routine", "Soon", "Immediate"])
        }
    }
}
