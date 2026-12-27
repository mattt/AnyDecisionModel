import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

private let fastRetries = RetryPolicy(
    strategy: .constant(duration: 0.001),
    maximumInterval: 0.01,
    maximumRetries: 3
)

private let predicateResponse = #"{"answers": {"0": {"type": "noul", "noul": 0.75, "confidence": 0.75}}}"#

private func makeModel(
    _ host: StubURLProtocol.Host,
    apiKey: String? = "test-key",
    retryPolicy: RetryPolicy = fastRetries
) -> GeminiDecisionModel {
    GeminiDecisionModel(
        baseURL: host.baseURL,
        apiKey: apiKey,
        session: StubURLProtocol.makeSession(),
        retryPolicy: retryPolicy
    )
}

/// Sends questions through a Gemini model and returns the raw request body.
private func requestData(
    model: ((StubURLProtocol.Host) -> GeminiDecisionModel)? = nil,
    state: DecisionState = "state",
    questions: [Question],
    options: DecisionOptions = DecisionOptions()
) async throws -> Data {
    let host = StubURLProtocol.Host()
    // The response has no answers, so every decision fails after the request is recorded.
    host.enqueue(json: #"{"answers": {}}"#)
    let model = model?(host) ?? makeModel(host)
    _ = try? await DecisionSession(model: model, state: state, options: options).decide(questions)
    return try #require(host.recorded.first).body
}

/// Sends questions through a Gemini model and returns the request body.
private func requestBody(
    state: DecisionState = "state",
    questions: [Question],
    options: DecisionOptions = DecisionOptions()
) async throws -> [String: Any] {
    let data = try await requestData(state: state, questions: questions, options: options)
    return try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
}

/// Returns JSON text with sorted keys, no whitespace, and unescaped slashes.
///
/// Tests compare request bodies in this form when the escaping of slashes doesn't matter.
private func canonicalJSON(_ data: Data) throws -> String {
    let object = try JSONSerialization.jsonObject(with: data)
    let sorted = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes])
    return String(decoding: sorted, as: UTF8.self)
}

/// A state with text and one attachment of each kind.
private let mixedState = DecisionState.segments([
    .text("Look:"),
    .attachment(DecisionState.Attachment(imageData: Data([1, 2]), mimeType: "image/png")),
    .attachment(DecisionState.Attachment(audioData: Data([3]), mimeType: "audio/wav")),
    .attachment(DecisionState.Attachment(videoURL: URL(string: "https://example.com/v.mp4")!, mimeType: "video/mp4")),
    .attachment(DecisionState.Attachment(documentData: Data([4]))),
])

/// The request body for ``mixedState`` and one binary question, in canonical form,
/// as version 0.11 sends it with a model identifier in place of `MODEL`.
private let mixedStateBody =
    #"{"input":[{"text":"Look:","type":"text"},"#
    + #"{"data":"AQI=","mime_type":"image/png","type":"image"},"#
    + #"{"data":"Aw==","mime_type":"audio/wav","type":"audio"},"#
    + #"{"mime_type":"video/mp4","type":"video","uri":"https://example.com/v.mp4"},"#
    + #"{"data":"BA==","mime_type":"application/pdf","type":"document"}],"#
    + #""model":"MODEL","questions":{"0":{"instructions":"Urgent?","type":"noul"}}}"#

private func requestQuestion(_ question: Question) async throws -> [String: Any] {
    let body = try await requestBody(questions: [question])
    let questions = try #require(body["questions"] as? [String: [String: Any]])
    return try #require(questions["0"])
}

/// A response with answers to a binary, a choice, and a score question, keyed "0" to "2".
private let batchResponse = """
    {
      "answers": {
        "0": {"type": "noul", "noul": 0.93, "confidence": 0.93},
        "1": {"type": "choice", "choice": "billing",
              "probabilities": {"billing": 0.85, "technical": 0.1, "sales": 0.05},
              "confidence": 0.85},
        "2": {"type": "score", "score": 1.4,
              "probabilities": {"0": 0.1, "1": 0.4, "2": 0.5},
              "legend": {"0": "Calm", "1": "Frustrated", "2": "Very angry"},
              "confidence": 0.5}
      },
      "usage": {
        "total_input_tokens": 512,
        "input_tokens_by_modality": [{"modality": "text", "tokens": 512}],
        "total_output_tokens": 0,
        "total_tokens": 512
      }
    }
    """

private let teamOptions = [
    ChoiceOption("billing", description: "payments, charges, refunds"),
    ChoiceOption("technical"),
    ChoiceOption("sales", description: "pricing questions"),
]

private let angerLevels = ["Calm", "Frustrated", "Very angry"]

@Suite("GeminiDecisionModel")
struct GeminiDecisionModelTests {
    // MARK: - Requests

    @Test func sendsRequestToDecisionsEndpointWithAPIKeyHeader() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"answers": {"0": {"type": "noul", "noul": 0.75, "confidence": 0.75}}}"#)
        let session = DecisionSession(model: makeModel(host), state: .text("A 6 sided die rolled a 3."))

        let probability = try await session.probability(of: "Is the number rolled odd?")
        #expect(probability == 0.75)

        let recorded = try #require(host.recorded.first)
        // FoundationNetworking on Linux changes the case of header names.
        let headers = Dictionary(uniqueKeysWithValues: recorded.headers.map { ($0.key.lowercased(), $0.value) })
        #expect(headers["x-goog-api-key"] == "test-key")
        #expect(headers["authorization"] == nil)
        #expect(headers["content-type"] == "application/json")

        let body = try #require(try JSONSerialization.jsonObject(with: recorded.body) as? [String: Any])
        #expect(body["model"] as? String == "gemini-decision-2")
        #expect(body["input"] as? String == "A 6 sided die rolled a 3.")
        #expect(body["state"] == nil)
    }

    @Test func requestURLIsDecisionsEndpointWithoutAPIKey() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"answers": {"0": {"type": "noul", "noul": 0.5, "confidence": 0.5}}}"#)
        let session = DecisionSession(model: makeModel(host), state: "state")
        _ = try await session.probability(of: "Question?")

        let url = try #require(host.recorded.first?.url)
        #expect(url.path == "/v1beta/decisions")
        #expect(url.query == nil)
        #expect(!url.absoluteString.contains("test-key"))
    }

    @Test func binaryQuestionUsesNoulAndDescriptionKeys() async throws {
        let object = try await requestQuestion(
            .binary(
                instructions: "Urgent?",
                criteria: BinaryCriteria(whenTrue: "Needs action today", whenFalse: "Can wait")
            )
        )
        #expect(object["type"] as? String == "noul")
        #expect(object["instructions"] as? String == "Urgent?")
        let criteria = try #require(object["criteria"] as? [String: Any])
        #expect(criteria.keys.sorted() == ["false_description", "true_description"])
        #expect(criteria["true_description"] as? String == "Needs action today")
        #expect(criteria["false_description"] as? String == "Can wait")
    }

    @Test func binaryQuestionWithoutCriteriaOmitsThem() async throws {
        let object = try await requestQuestion(.binary(instructions: "Urgent?"))
        #expect(object["criteria"] == nil)
    }

    @Test func choiceCriteriaMapOptionsToDescriptionsOrEmptyString() async throws {
        let object = try await requestQuestion(.choice(instructions: "Team?", options: teamOptions))
        #expect(object["type"] as? String == "choice")
        let criteria = try #require(object["criteria"] as? [String: Any])
        #expect(criteria["billing"] as? String == "payments, charges, refunds")
        #expect(criteria["technical"] as? String == "")
        #expect(criteria["sales"] as? String == "pricing questions")
    }

    @Test func scoreCriteriaAreAnOrderedArray() async throws {
        let object = try await requestQuestion(.score(instructions: "Anger?", levels: angerLevels))
        #expect(object["type"] as? String == "score")
        #expect(object["criteria"] as? [String] == angerLevels)
    }

    @Test func structuredStateIsSentAsJSONText() async throws {
        let body = try await requestBody(
            state: .json(["ticket": "charged twice", "priority": 2, "tags": ["billing"]]),
            questions: [.binary(instructions: "Urgent?")]
        )
        #expect(body["input"] as? String == #"{"priority":2,"tags":["billing"],"ticket":"charged twice"}"#)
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

    // MARK: - Responses

    @Test func decodesAnswersAndUsage() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: batchResponse)
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        let response = try await session.decide([
            .binary(instructions: "Urgent?"),
            .choice(instructions: "Team?", options: teamOptions),
            .score(instructions: "Anger?", levels: angerLevels),
        ])

        #expect(response.modelID == "gemini-decision-2")
        #expect(
            response.usage
                == DecisionSession.Usage(
                    inputTokenCount: 512,
                    outputTokenCount: 0,
                    inputTokenCountsByModality: ["text": 512]
                )
        )
        #expect(
            try response.answers() == [
                .binary(Binary(probability: 0.93, confidence: 0.93)),
                .choice(Choice("billing", ["billing": 0.85, "technical": 0.1, "sales": 0.05], confidence: 0.85)),
                .score(
                    Score(
                        value: 1.4,
                        probabilities: [0.1, 0.4, 0.5],
                        confidence: 0.5,
                        levels: angerLevels.map { ScoreLevel($0) }
                    )
                ),
            ]
        )
        #expect(response.testDiagnostics.isEmpty)
    }

    @Test func decodesUsageByModality() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"answers": {"0": {"type": "noul", "noul": 0.5, "confidence": 0.5}},
                 "usage": {"total_input_tokens": 900,
                           "input_tokens_by_modality": [
                             {"modality": "text", "tokens": 120},
                             {"modality": "image", "tokens": 520},
                             {"modality": "audio", "tokens": 200},
                             {"modality": "image", "tokens": 60}
                           ],
                           "total_output_tokens": 0,
                           "total_tokens": 900}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "state")
        let response = try await session.decide([.binary(instructions: "x")])
        #expect(response.usage.inputTokenCount == 900)
        #expect(response.usage.outputTokenCount == 0)
        // Gemini lists a modality once, but repeated entries are added.
        #expect(response.usage.inputTokenCountsByModality == ["text": 120, "image": 580, "audio": 200])
    }

    /// Sends one binary question and returns the response for a usage object.
    private func response(usage: String) async throws -> DecisionSession.Response {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"answers": {"0": {"type": "noul", "noul": 0.5, "confidence": 0.5}}, "usage": "#
                + usage + "}"
        )
        let session = DecisionSession(model: makeModel(host), state: "state")
        return try await session.decide([.binary(instructions: "x")])
    }

    @Test(
        arguments: [
            // The ordinary duplicate is added.
            (#"[{"modality": "text", "tokens": 4}, {"modality": "text", "tokens": 6}]"#, ["text": 10]),
            // An explicit zero is a count.
            (#"[{"modality": "text", "tokens": 0}, {"modality": "image", "tokens": 5}]"#, ["text": 0, "image": 5]),
            // An omitted or null count is not zero, so it makes the breakdown invalid.
            (#"[{"modality": "text"}, {"modality": "image", "tokens": 5}]"#, [:]),
            (#"[{"modality": "text", "tokens": null}, {"modality": "image", "tokens": 5}]"#, [:]),
            // A negative count makes the breakdown invalid.
            (#"[{"modality": "text", "tokens": 12}, {"modality": "image", "tokens": -2}]"#, [:]),
            // A sum that overflows makes the breakdown invalid instead of trapping.
            (#"[{"modality": "image", "tokens": 9223372036854775807}, {"modality": "image", "tokens": 1}]"#, [:]),
        ]
    )
    func addsModalityCountsAndDropsAnInvalidBreakdown(breakdown: String, expected: [String: Int]) async throws {
        let response = try await response(
            usage: #"{"total_input_tokens": 10, "input_tokens_by_modality": \#(breakdown), "total_output_tokens": 0}"#
        )
        #expect(response.usage.inputTokenCount == 10)
        #expect(response.usage.outputTokenCount == 0)
        #expect(response.usage.inputTokenCountsByModality == expected)
    }

    /// Breakdowns that don't match Gemini's documented shape.
    static let malformedBreakdowns = [
        #"[{"tokens": 1}]"#,
        #"[{"modality": null, "tokens": 1}]"#,
        #"[null]"#,
        #"[{"modality": "text", "tokens": "1"}]"#,
        #"[{"modality": 7, "tokens": 1}]"#,
        #"{"text": 1}"#,
        #""text""#,
    ]

    @Test(arguments: malformedBreakdowns)
    func malformedModalityBreakdownKeepsTheAnswers(breakdown: String) async throws {
        let response = try await response(
            usage: #"{"total_input_tokens": 3, "input_tokens_by_modality": \#(breakdown), "total_output_tokens": 0}"#
        )
        #expect(try response.answers() == [.binary(Binary(probability: 0.5, confidence: 0.5))])
        #expect(response.usage == DecisionSession.Usage(inputTokenCount: 3, outputTokenCount: 0))
    }

    @Test(arguments: malformedBreakdowns)
    func malformedModalityBreakdownKeepsTheBlockedInput(breakdown: String) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"prompt_feedback": {"block_reason": "safety"}, "#
                + #""usage": {"input_tokens_by_modality": \#(breakdown)}}"#
        )
        let session = DecisionSession(model: makeModel(host), state: "state")
        await expectDecisionError(DecisionError.guardrailViolation(reason: "safety", message: nil)) {
            _ = try await session.probability(of: "Question?")
        }
    }

    @Test func usageWithoutModalitiesHasEmptyDictionary() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"answers": {"0": {"type": "noul", "noul": 0.5, "confidence": 0.5}},
                 "usage": {"total_input_tokens": 12, "total_output_tokens": 0, "total_tokens": 12}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "state")
        let response = try await session.decide([.binary(instructions: "x")])
        #expect(response.usage == DecisionSession.Usage(inputTokenCount: 12, outputTokenCount: 0))
        // Gemini's total has no typed property, so it is kept in the metadata.
        #expect(response.metadata == ["usage": ["total_tokens": 12]])
    }

    /// Gemini Decision 2 returns binary probabilities from 0 through 1, without the clamp of Decision 1.
    @Test(arguments: [0.0, 1.0])
    func decodesBinaryProbabilityAtTheEndsOfTheRange(probability: Double) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"answers": {"0": {"type": "noul", "noul": \#(probability), "confidence": 1.0}}}"#
        )
        let session = DecisionSession(model: makeModel(host), state: "state")
        let answer = try await session.decide(.binary(instructions: "x"))
        #expect(answer == .binary(Binary(probability: probability, confidence: 1.0)))
    }

    @Test func missingUsageDecodesAsNil() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"answers": {"0": {"type": "noul", "noul": 0.5, "confidence": 0.5}}}"#)
        host.enqueue(
            json:
                #"{"answers": {"0": {"type": "noul", "noul": 0.5, "confidence": 0.5}}, "usage": {"total_input_tokens": 4}}"#
        )
        let session = DecisionSession(model: makeModel(host), state: "state")

        let response = try await session.decide([.binary(instructions: "x")])
        #expect(response.usage == DecisionSession.Usage())
        #expect(response.usage.inputTokenCount == nil)
        #expect(response.usage.outputTokenCount == nil)
        #expect(response.metadata.isEmpty)

        let partial = try await session.decide([.binary(instructions: "x")])
        #expect(partial.usage.inputTokenCount == 4)
        #expect(partial.usage.outputTokenCount == nil)
    }

    @Test func batchOrderDoesNotChangeAnswers() async throws {
        let questions: [Question] = [
            .binary(instructions: "Urgent?"),
            .choice(instructions: "Team?", options: teamOptions),
            .score(instructions: "Anger?", levels: angerLevels),
        ]
        let answers: [String] = [
            #"{"type": "noul", "noul": 0.93, "confidence": 0.93}"#,
            #"""
            {"type": "choice", "choice": "billing",
             "probabilities": {"billing": 0.85, "technical": 0.1, "sales": 0.05}, "confidence": 0.85}
            """#,
            #"""
            {"type": "score", "score": 1.4, "probabilities": {"0": 0.1, "1": 0.4, "2": 0.5},
             "legend": {"0": "Calm", "1": "Frustrated", "2": "Very angry"}, "confidence": 0.5}
            """#,
        ]

        func run(_ order: [Int]) async throws -> [Answer] {
            let host = StubURLProtocol.Host()
            // Return the answers in reverse key order to check that keys, not order, matter.
            let entries = order.indices.reversed().map { position in
                "\"\(position)\": \(answers[order[position]])"
            }
            host.enqueue(json: #"{"answers": {"# + entries.joined(separator: ", ") + "}}")
            let session = DecisionSession(model: makeModel(host), state: "ticket")
            let response = try await session.decide(order.map { questions[$0] })

            let recorded = try #require(host.recorded.first)
            let body = try #require(try JSONSerialization.jsonObject(with: recorded.body) as? [String: Any])
            let sent = try #require(body["questions"] as? [String: [String: Any]])
            for (position, index) in order.enumerated() {
                #expect(sent[String(position)]?["instructions"] as? String == questions[index].instructions)
            }

            // Put the answers back in the original question order.
            var byQuestion = [Answer?](repeating: nil, count: questions.count)
            for (position, index) in order.enumerated() {
                byQuestion[index] = try response.answers()[position]
            }
            return byQuestion.compactMap { $0 }
        }

        let forward = try await run([0, 1, 2])
        let shuffled = try await run([2, 0, 1])
        #expect(forward.count == 3)
        #expect(forward == shuffled)
    }

    // MARK: - Blocked input and errors

    @Test func blockedInputWithPromptFeedback() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"answers": {},
                 "prompt_feedback": {"block_reason": "safety",
                                     "block_reason_message": "The input was blocked for safety."},
                 "usage": {"total_input_tokens": 12, "total_output_tokens": 0, "total_tokens": 12}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "state")
        await expectDecisionError(
            DecisionError.guardrailViolation(reason: "safety", message: "The input was blocked for safety.")
        ) {
            _ = try await session.probability(of: "Question?")
        }
    }

    @Test func blockedInputWithPromptFeedbackAndNoAnswers() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"prompt_feedback": {"block_reason": "blocklist"}}"#)
        let session = DecisionSession(model: makeModel(host), state: "state")
        await expectDecisionError(DecisionError.guardrailViolation(reason: "blocklist", message: nil)) {
            _ = try await session.probability(of: "Question?")
        }
    }

    @Test func blockedInputWithHTTP400() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"error": {"code": "safety",
                           "message": "Request blocked due to safety violations (harmful content)."}}
                """,
            statusCode: 400
        )
        let session = DecisionSession(model: makeModel(host), state: "state")
        await expectDecisionError(
            DecisionError.guardrailViolation(
                reason: "safety",
                message: "Request blocked due to safety violations (harmful content)."
            )
        ) {
            _ = try await session.probability(of: "Question?")
        }
    }

    @Test func blockedInputWithHTTP400KeepsTheResponse() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": {"code": "safety", "message": "Blocked."}}"#, statusCode: 400)
        let session = DecisionSession(model: makeModel(host), state: "state")

        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.kind == .guardrailViolation)
            #expect(error.reason == "safety")
            #expect(error.response?.status.code == 400)
            #expect(error.bodyText?.contains("Blocked.") == true)
        }
    }

    @Test(
        arguments: [
            (400, DecisionError.Kind.httpError),
            (401, .authenticationFailed),
            (429, .rateLimited),
            (500, .httpError),
        ]
    )
    func reportsHTTPErrors(statusCode: Int, kind: DecisionError.Kind) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"error": {"code": \#(statusCode), "message": "Too many questions."}}"#,
            statusCode: statusCode,
            headers: ["X-Request-Id": "abc"]
        )
        // This test checks how each status maps to an error, so it turns retries off.
        let session = DecisionSession(model: makeModel(host, retryPolicy: .never), state: "state")

        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.kind == kind)
            #expect(error.response?.status.code == statusCode)
            #expect(error.bodyText?.contains("Too many questions.") == true)
            #expect(!error.message.contains("test-key"))
            #expect(error.header("x-request-id") == "abc")
        }
        #expect(host.recorded.count == 1)
    }

    @Test func badRequestWithOtherStringCodeIsRequestFailed() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"error": {"code": "invalid_argument", "message": "Question key is invalid."}}"#,
            statusCode: 400
        )
        let session = DecisionSession(model: makeModel(host), state: "state")
        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.kind == .httpError)
            #expect(error.response?.status.code == 400)
            #expect(error.bodyText?.contains("invalid_argument") == true)
        }
    }

    @Test(
        arguments: [
            "not JSON",
            #"{"usage": {"total_input_tokens": 3, "total_output_tokens": 0, "total_tokens": 3}}"#,
        ]
    )
    func rejectsResponseThatDoesNotDecode(json: String) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: json)
        let session = DecisionSession(model: makeModel(host), state: "state")
        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError where error.kind == .decodingError {
            #expect(!error.message.hasPrefix("Invalid response: No answer"))
        }
    }

    @Test func answerThatNoValueCanHoldFailsOnlyItsDecision() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"answers": {"0": {"type": "noul", "noul": 0.5}, "1": {"type": "noul", "noul": 1e400}}}"#
        )
        let session = DecisionSession(model: makeModel(host), state: "state")

        let response = try await session.decide([.binary(instructions: "A?"), .binary(instructions: "B?")])

        #expect(try response.decisions[0].answer == .binary(Binary(probability: 0.5)))
        guard case .failure(let error) = response.decisions[1].result else {
            Issue.record("Expected a failed decision.")
            return
        }
        #expect(error.kind == .decodingError)
        #expect(error.questionIndex == 1)
    }

    @Test func unrequestedAnswerThatNoValueCanHoldIsIgnored() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"answers": {"0": {"type": "noul", "noul": 0.5}, "unexpected": {"type": "noul", "noul": 1e400}}}"#
        )
        let session = DecisionSession(model: makeModel(host), state: "state")

        let response = try await session.decide([.binary(instructions: "A?")])

        #expect(try response.answers() == [.binary(Binary(probability: 0.5))])
    }

    @Test func missingAnswer() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"answers": {"other": {"type": "noul", "noul": 0.5, "confidence": 0.5}}}"#)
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

    // MARK: - Retries

    @Test(arguments: [429, 503, 529])
    func retriesEligibleStatusCodes(statusCode: Int) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"error": {"code": \#(statusCode), "message": "Try again later."}}"#,
            statusCode: statusCode
        )
        host.enqueue(json: predicateResponse)
        let session = DecisionSession(model: makeModel(host), state: "state")

        let probability = try await session.probability(of: "Question?")

        #expect(probability == 0.75)
        #expect(host.recorded.count == 2)
        #expect(host.recorded.map(\.body) == [host.recorded[0].body, host.recorded[0].body])
    }

    @Test(arguments: [400, 401, 500])
    func ineligibleStatusCodesAreNotRetried(statusCode: Int) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"error": {"code": \#(statusCode), "message": "No."}}"#,
            statusCode: statusCode
        )
        host.enqueue(json: predicateResponse)
        let session = DecisionSession(model: makeModel(host), state: "state")

        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.response?.status.code == statusCode)
        }
        #expect(host.recorded.count == 1)
    }

    @Test func blockedInputIsNotRetried() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"error": {"code": "safety", "message": "Blocked."}}"#,
            statusCode: 400
        )
        host.enqueue(json: predicateResponse)
        let session = DecisionSession(model: makeModel(host), state: "state")

        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.kind == .guardrailViolation)
        }
        #expect(host.recorded.count == 1)
    }

    @Test func retryAfterReplacesGeneratedDelay() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: "{}", statusCode: 429, headers: ["Retry-After": "0"])
        host.enqueue(json: predicateResponse)
        // The generated delay is an hour,
        // and the policy's one-hour limit leaves it unchanged,
        // so the second request arrives while the test waits
        // only if the zero-second `Retry-After` value replaces it.
        let policy = RetryPolicy(
            strategy: .constant(duration: 3_600),
            maximumInterval: 3_600,
            maximumRetries: 1
        )
        let session = DecisionSession(model: makeModel(host, retryPolicy: policy), state: "state")

        let task = Task { try await session.probability(of: "Question?") }
        defer { task.cancel() }
        try await host.waitForRequests(count: 2)

        #expect(try await task.value == 0.75)
        #expect(host.recorded.count == 2)
    }

    @Test func lastRetryableErrorIsThrown() async throws {
        let host = StubURLProtocol.Host()
        for attempt in 1 ... 4 {
            host.enqueue(
                json: "{}",
                statusCode: 503,
                headers: ["Retry-After": "0", "X-Attempt": "\(attempt)"]
            )
        }
        let session = DecisionSession(model: makeModel(host), state: "state")

        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.response?.status.code == 503)
            #expect(error.header("x-attempt") == "4")
        }
        #expect(host.recorded.count == 4)
    }

    @Test func neverPolicyDoesNotRetry() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"error": {"code": 429, "message": "Slow down."}}"#,
            statusCode: 429,
            headers: ["Retry-After": "7"]
        )
        host.enqueue(json: predicateResponse)
        let session = DecisionSession(model: makeModel(host, retryPolicy: .never), state: "state")

        do {
            _ = try await session.probability(of: "Question?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.kind == .rateLimited)
            #expect(error.retryAfter == .seconds(7))
        }
        #expect(host.recorded.count == 1)
    }

    @Test func cancellationStopsRetryBackoff() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: "{}", statusCode: 503, headers: ["Retry-After": "3600"])
        host.enqueue(json: predicateResponse)
        let policy = RetryPolicy(
            strategy: .constant(duration: 3_600),
            maximumInterval: 3_600,
            maximumRetries: 3
        )
        let session = DecisionSession(model: makeModel(host, retryPolicy: policy), state: "state")

        let task = Task { try await session.probability(of: "Question?") }
        try await host.waitForRequests()
        // The stub answers the first request at once with a 503,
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

    // MARK: - Limits

    @Test func rejectsTooManyQuestionsBeforeRequest() async throws {
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: makeModel(host), state: "state")
        let questions = Array(repeating: Question.binary(instructions: "x"), count: 1001)
        do {
            _ = try await session.decide(questions)
            Issue.record("Expected an error.")
        } catch let error as DecisionError where error.kind == .unsupportedQuestion {
            #expect(error.questionIndex == 1000)
        }
        #expect(host.recorded.isEmpty)
    }

    /// Gemini lists the attachment kinds that it reads,
    /// so a kind that a later version adds is not claimed without a check.
    @Test func capabilitiesListTheFourAttachmentKinds() {
        #expect(GeminiDecisionModel().capabilities.supportedAttachmentKinds == [.image, .audio, .video, .document])
    }

    @Test func questionLimitIsACapability() async throws {
        let host = StubURLProtocol.Host()
        let model = makeModel(host)
        let question = Question.binary(instructions: "x")
        try model.capabilities.validate(Array(repeating: question, count: 1000), about: "state")

        let session = DecisionSession(model: model, state: "state")
        await expectDecisionError(
            DecisionError.unsupportedQuestion(
                index: 1000,
                reason: "GeminiDecisionModel accepts at most 1000 questions in one request, not 1001."
            )
        ) {
            _ = try await session.decide(Array(repeating: question, count: 1001))
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func executorRejectsTooManyQuestionsBeforeRequest() async throws {
        let host = StubURLProtocol.Host()
        let executor = makeModel(host).makeExecutor()
        let questions = Array(repeating: Question.binary(instructions: "x"), count: 1001)
        await expectDecisionError(
            DecisionError.unsupportedQuestion(
                index: 1000,
                reason: "Gemini accepts at most 1000 questions in one request, not 1001."
            )
        ) {
            _ = try await executor.decide(DecisionRequest(state: "state", questions: questions))
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func executorChecksStateBeforeQuestionCount() async throws {
        let host = StubURLProtocol.Host()
        let executor = makeModel(host).makeExecutor()
        let questions = Array(repeating: Question.binary(instructions: "x"), count: 1001)
        await expectDecisionError(DecisionError.unsupportedState("Gemini does not accept empty input.")) {
            _ = try await executor.decide(DecisionRequest(state: "  ", questions: questions))
        }
        #expect(host.recorded.isEmpty)
    }

    @Test(arguments: [Double.nan, .infinity, -.infinity])
    func rejectsJSONStateThatIsNotFinite(number: Double) async throws {
        let host = StubURLProtocol.Host()
        let state = DecisionState.json(["temperature": .double(number), "ticket": "Checkout is down"])
        let session = DecisionSession(model: makeModel(host), state: state)
        let expected = DecisionError.unsupportedState(
            "The JSON state has NaN or an infinity, which JSON can't represent. "
                + "Replace the number with null or a string, or leave it out."
        )
        await expectDecisionError(expected) {
            _ = try await session.probability(of: "Is this urgent?")
        }
        expectDecisionError(expected) { try GeminiInput(state) }
        #expect(host.recorded.isEmpty)
    }

    @Test func sessionChecksQuestionCountBeforeGeminiState() async throws {
        // A session checks capabilities before the executor's state checks,
        // so the count error comes first, unlike a direct executor call.
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: makeModel(host), state: "  ")
        let questions = Array(repeating: Question.binary(instructions: "x"), count: 1001)
        await expectDecisionError(
            DecisionError.unsupportedQuestion(
                index: 1000,
                reason: "GeminiDecisionModel accepts at most 1000 questions in one request, not 1001."
            )
        ) {
            _ = try await session.decide(questions)
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func rejectsChoiceWithOneOption() async throws {
        let host = StubURLProtocol.Host()
        let model = makeModel(host)
        let question = Question.choice(instructions: "x", options: [ChoiceOption("only")])

        // The session rejects the question for every model.
        let session = DecisionSession(model: model, state: "state")
        let invalid = DecisionError.invalidQuestion(index: 0, reason: "A choice needs at least two options, not 1.")
        #expect(invalid.questionIndex == 0)
        await expectDecisionError(invalid) {
            _ = try await session.decide(question)
        }

        // The executor also rejects it for callers that skip the session.
        let executor = model.makeExecutor()
        await expectDecisionError(
            .unsupportedQuestion(index: 0, reason: "Gemini needs at least 2 choice options, not 1.")
        ) {
            _ = try await executor.decide(DecisionRequest(state: "state", questions: [question]))
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func rejectsTooManyOptionsAndLevels() async throws {
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: makeModel(host), state: "state")
        let options = (0 ..< 256).map { ChoiceOption("option\($0)") }
        let levels = (0 ..< 256).map { "level \($0)" }

        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.choice(instructions: "x", options: options))
        }
        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.score(instructions: "x", levels: levels))
        }
        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.score(instructions: "x", levels: ["low", ""]))
        }
        #expect(host.recorded.isEmpty)
    }

    @Test(
        arguments: [
            "",
            String(repeating: "a", count: 129),
            " leading",
            "trailing ",
            "tab\tinside",
            "no\u{00A0}break",
        ]
    )
    func rejectsInvalidOptionNames(name: String) {
        #expect(GeminiDecisionModel.invalidOptionNameReason(name) != nil)
    }

    @Test func acceptsValidOptionNames() {
        #expect(GeminiDecisionModel.invalidOptionNameReason("billing") == nil)
        #expect(GeminiDecisionModel.invalidOptionNameReason("other team") == nil)
        #expect(GeminiDecisionModel.invalidOptionNameReason(String(repeating: "a", count: 128)) == nil)
        // 128 four-byte characters are 512 bytes, the limit.
        #expect(GeminiDecisionModel.invalidOptionNameReason(String(repeating: "\u{1F600}", count: 128)) == nil)
    }

    // MARK: - Attachments

    @Test(arguments: DecisionState.Attachment.Kind.allCases)
    func sendsInlineAttachmentAsBase64Block(kind: DecisionState.Attachment.Kind) async throws {
        let mimeType = try #require(GeminiDecisionModel.supportedMIMETypes[kind]?.sorted().first)
        let bytes = Data([0x01, 0x02, 0x03, 0xFF])
        let body = try await requestBody(
            state: .segments([
                .text("Look at this:"),
                .attachment(DecisionState.Attachment(kind: kind, source: .data(bytes, mimeType: mimeType))),
            ]),
            questions: [.binary(instructions: "Urgent?")]
        )
        let input = try #require(body["input"] as? [[String: String]])
        #expect(
            input == [
                ["type": "text", "text": "Look at this:"],
                ["type": kind.rawValue, "data": bytes.base64EncodedString(), "mime_type": mimeType],
            ]
        )
    }

    @Test(arguments: DecisionState.Attachment.Kind.allCases)
    func sendsURLAttachmentAsURIBlock(kind: DecisionState.Attachment.Kind) async throws {
        let mimeType = try #require(GeminiDecisionModel.supportedMIMETypes[kind]?.sorted().first)
        let url = URL(string: "https://example.com/media/file?sig=abc")!
        let body = try await requestBody(
            state: .segments([
                .attachment(DecisionState.Attachment(kind: kind, source: .url(url, mimeType: mimeType)))
            ]),
            questions: [.binary(instructions: "Urgent?")]
        )
        let input = try #require(body["input"] as? [[String: String]])
        #expect(input == [["type": kind.rawValue, "uri": url.absoluteString, "mime_type": mimeType]])
    }

    @Test func joinsAdjacentTextSegmentsWithNewline() async throws {
        let image = DecisionState.Attachment(imageData: Data([1]), mimeType: "image/png")
        let body = try await requestBody(
            state: .segments([
                .text("Ticket 1"),
                .text(""),
                .text("Ticket 2"),
                .attachment(image),
                .text(""),
                .attachment(image),
                .text("End"),
            ]),
            questions: [.binary(instructions: "Urgent?")]
        )
        let input = try #require(body["input"] as? [[String: String]])
        #expect(input.map { $0["type"] } == ["text", "image", "image", "text"])
        #expect(input[0]["text"] == "Ticket 1\nTicket 2")
        #expect(input[3]["text"] == "End")
    }

    @Test func textOnlySegmentsAreSentAsString() async throws {
        let body = try await requestBody(
            state: .segments([.text("first"), .text("second")]),
            questions: [.binary(instructions: "Urgent?")]
        )
        #expect(body["input"] as? String == "first\nsecond")
    }

    @Test(
        arguments: [
            DecisionState.Attachment(imageData: Data([1]), mimeType: "image/svg+xml"),
            DecisionState.Attachment(imageData: Data([1]), mimeType: "application/octet-stream"),
            DecisionState.Attachment(audioData: Data([1]), mimeType: "video/mp4"),
            DecisionState.Attachment(documentData: Data([1]), mimeType: "text/csv"),
            DecisionState.Attachment(videoData: Data([1]), mimeType: "video/mpg"),
            DecisionState.Attachment(imageURL: URL(string: "http://example.com/a.png")!, mimeType: "image/png"),
            DecisionState.Attachment(imageURL: URL(fileURLWithPath: "/tmp/a.png"), mimeType: "image/png"),
        ]
    )
    func rejectsUnsupportedAttachmentsBeforeRequest(attachment: DecisionState.Attachment) async throws {
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: makeModel(host), state: .segments([.attachment(attachment)]))
        do {
            _ = try await session.probability(of: "Urgent?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError where error.kind == .unsupportedState {
        }
        #expect(host.recorded.isEmpty)
    }

    @Test(
        arguments: [
            DecisionState.text(""),
            DecisionState.text(" \n\t "),
            DecisionState.json(""),
            DecisionState.segments([]),
            DecisionState.segments([.text("")]),
            DecisionState.segments([.text(" "), .text("\n")]),
            DecisionState.segments([.attachment(DecisionState.Attachment(imageData: Data(), mimeType: "image/png"))]),
            DecisionState.segments([
                .text("A document:"),
                .attachment(DecisionState.Attachment(documentData: Data())),
            ]),
        ]
    )
    func rejectsEmptyInputBeforeRequest(state: DecisionState) async throws {
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: makeModel(host), state: state)
        do {
            _ = try await session.probability(of: "Urgent?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError where error.kind == .unsupportedState {
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func acceptsMIMETypeWithParametersAndCase() throws {
        try GeminiDecisionModel.check(
            .segments([
                .attachment(DecisionState.Attachment(audioData: Data([1]), mimeType: "audio/L16; rate=16000")),
                .attachment(DecisionState.Attachment(imageData: Data([1]), mimeType: "IMAGE/PNG")),
            ])
        )
    }

    @Test func checksInlineSizeLimits() throws {
        let megabyte = 1024 * 1024
        func state(_ attachments: DecisionState.Attachment...) -> DecisionState {
            .segments(attachments.map { .attachment($0) })
        }

        // The total of all inline data can be at most 100 MB.
        try GeminiDecisionModel.check(
            state(DecisionState.Attachment(videoData: Data(count: 100 * megabyte), mimeType: "video/mp4"))
        )
        #expect(throws: DecisionError.self) {
            try GeminiDecisionModel.check(
                state(
                    DecisionState.Attachment(videoData: Data(count: 60 * megabyte), mimeType: "video/mp4"),
                    DecisionState.Attachment(imageData: Data(count: 40 * megabyte + 1), mimeType: "image/png")
                )
            )
        }

        // Each inline PDF can be at most 50 MB.
        try GeminiDecisionModel.check(state(DecisionState.Attachment(documentData: Data(count: 50 * megabyte))))
        try GeminiDecisionModel.check(
            state(
                DecisionState.Attachment(documentData: Data(count: 30 * megabyte)),
                DecisionState.Attachment(documentData: Data(count: 30 * megabyte))
            )
        )
        #expect(throws: DecisionError.self) {
            try GeminiDecisionModel.check(
                state(DecisionState.Attachment(documentData: Data(count: 50 * megabyte + 1)))
            )
        }
        #expect(throws: DecisionError.self) {
            try GeminiDecisionModel.check(
                state(
                    DecisionState.Attachment(documentData: Data(count: 50 * megabyte)),
                    DecisionState.Attachment(documentData: Data(count: 50 * megabyte)),
                    DecisionState.Attachment(imageData: Data(count: 1), mimeType: "image/png")
                )
            )
        }

        // URLs do not count toward the inline limits.
        try GeminiDecisionModel.check(
            state(
                DecisionState.Attachment(videoData: Data(count: 100 * megabyte), mimeType: "video/mp4"),
                DecisionState.Attachment(
                    videoURL: URL(string: "https://example.com/v.mp4")!,
                    mimeType: "video/mp4"
                )
            )
        )
    }

    @Test func requestForExistingCallersChangesOnlyTheModelID() async throws {
        let data = try await requestData(state: mixedState, questions: [.binary(instructions: "Urgent?")])
        #expect(
            try canonicalJSON(data) == mixedStateBody.replacingOccurrences(of: "MODEL", with: "gemini-decision-2")
        )
    }

    @Test func pinnedDecisionOneModelSendsTheVersionZeroElevenRequest() async throws {
        let data = try await requestData(
            model: { host in
                GeminiDecisionModel(
                    baseURL: host.baseURL,
                    apiKey: "test-key",
                    modelID: "gemini-decision-1",
                    session: StubURLProtocol.makeSession()
                )
            },
            state: mixedState,
            questions: [.binary(instructions: "Urgent?")]
        )
        #expect(
            try canonicalJSON(data) == mixedStateBody.replacingOccurrences(of: "MODEL", with: "gemini-decision-1")
        )
    }

    @Test func emptyCustomOptionsSendNoResolution() async throws {
        var options = DecisionOptions()
        options[custom: GeminiDecisionModel.self] = .init()
        let data = try await requestData(
            state: mixedState,
            questions: [.binary(instructions: "Urgent?")],
            options: options
        )
        #expect(
            try canonicalJSON(data) == mixedStateBody.replacingOccurrences(of: "MODEL", with: "gemini-decision-2")
        )
    }

    @Test func sendsResolutionForEachKindExceptAudio() async throws {
        var options = DecisionOptions()
        options[custom: GeminiDecisionModel.self] = .init(
            imageResolution: .ultraHigh,
            videoResolution: .low,
            documentResolution: .medium
        )
        let data = try await requestData(
            state: mixedState,
            questions: [.binary(instructions: "Urgent?")],
            options: options
        )
        let expected =
            #"{"input":[{"text":"Look:","type":"text"},"#
            + #"{"data":"AQI=","mime_type":"image/png","resolution":"ultra_high","type":"image"},"#
            + #"{"data":"Aw==","mime_type":"audio/wav","type":"audio"},"#
            + #"{"mime_type":"video/mp4","resolution":"low","type":"video","uri":"https://example.com/v.mp4"},"#
            + #"{"data":"BA==","mime_type":"application/pdf","resolution":"medium","type":"document"}],"#
            + #""model":"gemini-decision-2","questions":{"0":{"instructions":"Urgent?","type":"noul"}}}"#
        #expect(try canonicalJSON(data) == expected)
        // The model sorts the keys of each block and escapes slashes.
        let escaped = expected.replacingOccurrences(of: "/", with: #"\/"#)
        #expect(String(decoding: data, as: UTF8.self) == escaped)
    }

    @Test func sendsResolutionOnlyForTheKindsItSets() async throws {
        var options = DecisionOptions()
        options[custom: GeminiDecisionModel.self] = .init(imageResolution: .high)
        let body = try await requestBody(
            state: mixedState,
            questions: [.binary(instructions: "Urgent?")],
            options: options
        )
        let input = try #require(body["input"] as? [[String: String]])
        #expect(input.map { $0["resolution"] } == [nil, "high", nil, nil, nil])
    }

    @Test(
        arguments: [
            GeminiDecisionModel.CustomOptions(videoResolution: .ultraHigh),
            GeminiDecisionModel.CustomOptions(documentResolution: .ultraHigh),
        ]
    )
    func rejectsUltraHighResolutionForVideoAndDocumentsBeforeRequest(
        custom: GeminiDecisionModel.CustomOptions
    ) async throws {
        let host = StubURLProtocol.Host()
        var options = DecisionOptions()
        options[custom: GeminiDecisionModel.self] = custom
        let session = DecisionSession(model: makeModel(host), state: mixedState, options: options)
        do {
            _ = try await session.probability(of: "Urgent?")
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.kind == .unsupportedOption)
        }
        #expect(host.recorded.isEmpty)
    }

    /// A resolution is checked only for the kinds of attachment that the request sends.
    @Test(
        arguments: [
            DecisionState.text("A ticket."),
            DecisionState.segments([
                .text("Look:"),
                .attachment(DecisionState.Attachment(imageData: Data([1]), mimeType: "image/png")),
                .attachment(DecisionState.Attachment(audioData: Data([3]), mimeType: "audio/wav")),
            ]),
        ]
    )
    func unusedUltraHighVideoAndDocumentResolutionsAreIgnored(state: DecisionState) async throws {
        var options = DecisionOptions()
        options[custom: GeminiDecisionModel.self] = .init(videoResolution: .ultraHigh, documentResolution: .ultraHigh)
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"answers": {"0": {"type": "noul", "noul": 0.5, "confidence": 0.5}}}"#)
        let session = DecisionSession(model: makeModel(host), state: state, options: options)
        #expect(try await session.probability(of: "Urgent?") == 0.5)
        let body = try #require(host.recorded.first).body
        #expect(!String(decoding: body, as: UTF8.self).contains("resolution"))
    }

    @Test func sendsNormalizedMIMEType() async throws {
        let body = try await requestBody(
            state: .segments([
                .attachment(DecisionState.Attachment(audioData: Data([1]), mimeType: "Audio/L16; rate=16000")),
                .attachment(
                    DecisionState.Attachment(imageURL: URL(string: "https://example.com/a.png")!, mimeType: "IMAGE/PNG")
                ),
            ]),
            questions: [.binary(instructions: "Urgent?")]
        )
        let input = try #require(body["input"] as? [[String: String]])
        #expect(input.map { $0["mime_type"] } == ["audio/l16; rate=16000", "image/png"])
    }

    // MARK: - Configuration

    @Test func environmentAPIKey() {
        #expect(GeminiDecisionModel.environmentAPIKey(from: ["GEMINI_API_KEY": " abc "]) == "abc")
        #expect(GeminiDecisionModel.environmentAPIKey(from: ["GEMINI_API_KEY": "  "]) == nil)
        #expect(GeminiDecisionModel.environmentAPIKey(from: [:]) == nil)
    }

    @Test func descriptionOmitsAPIKey() {
        let model = GeminiDecisionModel(apiKey: "secret-value")
        #expect(!String(describing: model).contains("secret-value"))
        #expect(!String(reflecting: model).contains("secret-value"))
        #expect(model.modelID == "gemini-decision-2")
        #expect(GeminiDecisionModel.defaultModelID == "gemini-decision-2")
        #expect(model.baseURL == URL(string: "https://generativelanguage.googleapis.com")!)
    }

    @Test func retryPolicyDefaultsToDefault() {
        #expect(GeminiDecisionModel(apiKey: "key").retryPolicy == .default)
        #expect(GeminiDecisionModel(apiKey: "key", retryPolicy: .never).retryPolicy == .never)
    }
}

// MARK: - Live

@Suite(
    "GeminiDecisionModel live",
    .enabled(if: GeminiDecisionModel.environmentAPIKey() != nil)
)
struct GeminiDecisionModelLiveTests {
    @Test func binaryChoiceAndScore() async throws {
        let session = DecisionSession(
            model: GeminiDecisionModel(),
            state: .text("Our checkout has returned 500 errors since 9am. Customers cannot pay.")
        )

        let response = try await session.decide([
            .binary(instructions: "Is this ticket about a software error?"),
            .choice(instructions: "Which team should handle this ticket?", options: teamOptions),
            .score(instructions: "How urgent is this ticket?", levels: ["Routine", "Soon", "Immediate"]),
        ])

        guard case .binary(let binary) = try response.answers()[0] else {
            Issue.record("Expected a binary answer.")
            return
        }
        // Gemini Decision 2 returns probabilities from 0 through 1.
        #expect((0 ... 1).contains(binary.probability))
        #expect((response.usage.inputTokenCount ?? 0) > 0)
    }

    @Test func image() async throws {
        // A 16 by 16 pixel PNG image filled with red.
        let png = try #require(
            Data(
                base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAFklEQVR42mP4z8BAEmIY1TCqYfhqAACQ"
                    + "+f8B8u7oVwAAAABJRU5ErkJggg=="
            )
        )
        let session = DecisionSession(
            model: GeminiDecisionModel(),
            state: .segments([
                .text("An image:"),
                .attachment(DecisionState.Attachment(imageData: png, mimeType: "image/png")),
            ])
        )

        let red = try await session.probability(of: "Is the image red?")
        #expect(red > 0.5)
    }
}
