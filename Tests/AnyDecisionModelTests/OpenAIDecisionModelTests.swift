import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

// Recorded fixtures, in Fixtures/OpenAI:
//
// - gpt-6-luna-response.json is the body of a response
//   that `POST /v1/decisions` returned on December 17, 2026,
//   for the three questions in `recordedQuestions`.
//   The capture script parsed the body and wrote it again as indented JSON,
//   so its whitespace and number formats are not the bytes that OpenAI sent.
// - invalid-question-type-error.json is the body of an HTTP 400 response
//   from the same day, for a question of the type "nonsense".
//
// The other fixtures are synthetic.
// They follow the examples in OpenAI's Decisions guide and API reference:
// the "damaged" predicate, the "department" choice, and the "severity" score.
// Each answer has `"name": null`, as the recorded response has.
// The probabilities and token counts of the batch fixture are chosen for these tests,
// including the nonzero cache counts, which the recorded response does not have,
// and the other error bodies follow OpenAI's error format.

private let fastRetries = RetryPolicy(
    strategy: .constant(duration: 0.001),
    maximumInterval: 0.01,
    maximumRetries: 3
)

private func makeModel(
    _ host: StubURLProtocol.Host,
    apiKey: String? = "test-key",
    retryPolicy: RetryPolicy = fastRetries
) -> OpenAIDecisionModel {
    OpenAIDecisionModel(
        baseURL: host.baseURL.appendingPathComponent("v1"),
        apiKey: apiKey,
        session: StubURLProtocol.makeSession(),
        retryPolicy: retryPolicy
    )
}

/// Sends questions through an OpenAI model and returns the request body as text.
private func requestText(
    state: DecisionState = "The package arrived with a broken screen.",
    questions: [Question],
    options: DecisionOptions = DecisionOptions()
) async throws -> String {
    let host = StubURLProtocol.Host()
    // The response has no answers, so the request fails after it is recorded.
    host.enqueue(json: #"{"model": "gpt-6-luna", "answers": []}"#)
    _ = try? await DecisionSession(model: makeModel(host), state: state, options: options).decide(questions)
    return String(decoding: try #require(host.recorded.first).body, as: UTF8.self)
}

/// The documented example response for one predicate question.
private let predicateResponse = """
    {
      "model": "gpt-6-luna",
      "answers": [{"type": "predicate", "name": null, "probability": 0.95}],
      "usage": {
        "input_tokens": 42,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 42
      }
    }
    """

private let damaged = Question.binary(instructions: "Does the customer report a damaged item?")

private let department = Question.choice(
    instructions: "Which department should handle this?",
    options: [ChoiceOption("billing", description: "payments, charges, refunds"), ChoiceOption("technical")]
)

private let severity = Question.score(
    instructions: "How severe is the problem?",
    levels: [ScoreLevel("Minor", description: "cosmetic"), "Moderate", "Severe"]
)

private let predicateAnswer = #"{"type": "predicate", "name": null, "probability": 0.95}"#

private let choiceAnswer = """
    {"type": "choice", "name": null, "choice": "billing",
     "probabilities": [{"value": "billing", "probability": 0.93}, {"value": "technical", "probability": 0.07}],
     "confidence": 0.93}
    """

private let scoreAnswer = """
    {"type": "score", "name": null, "score": 1.1,
     "probabilities": [
       {"value": 0, "label": "Minor", "probability": 0.2},
       {"value": 1, "label": "Moderate", "probability": 0.5},
       {"value": 2, "label": "Severe", "probability": 0.3}
     ],
     "confidence": 0.55}
    """

/// Returns a response with the answers and no usage.
private func response(_ answers: String...) -> String {
    #"{"model": "gpt-6-luna", "answers": ["# + answers.joined(separator: ",") + "]}"
}

/// A 16 by 16 pixel PNG image filled with red.
private let redPNG = Data(
    base64Encoded: "iVBORw0KGgoAAAANSUhEUgAAABAAAAAQCAIAAACQkWg2AAAAFklEQVR42mP4z8BAEmIY1TCqYfhqAACQ"
        + "+f8B8u7oVwAAAABJRU5ErkJggg=="
)!

@Suite("OpenAIDecisionModel")
struct OpenAIDecisionModelTests {
    // MARK: - Requests

    @Test func sendsRequestToDecisionsEndpointWithBearerToken() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: predicateResponse)
        let session = DecisionSession(model: makeModel(host), state: "The package arrived with a broken screen.")

        let probability = try await session.probability(of: "Does the customer report a damaged item?")
        #expect(probability == 0.95)

        let recorded = try #require(host.recorded.first)
        #expect(recorded.url?.path == "/v1/decisions")
        #expect(recorded.url?.query == nil)
        // FoundationNetworking on Linux changes the case of header names.
        let headers = Dictionary(uniqueKeysWithValues: recorded.headers.map { ($0.key.lowercased(), $0.value) })
        #expect(headers["authorization"] == "Bearer test-key")
        #expect(headers["content-type"] == "application/json")
    }

    @Test func defaultEndpoint() {
        let model = OpenAIDecisionModel(apiKey: "key")
        #expect(model.endpoint.absoluteString == "https://api.openai.com/v1/decisions")
    }

    @Test func predicateRequestBytes() async throws {
        let text = try await requestText(questions: [damaged])
        #expect(
            text == #"{"input":"The package arrived with a broken screen.","model":"gpt-6-luna","#
                + #""questions":[{"instructions":"Does the customer report a damaged item?","type":"predicate"}]}"#
        )
    }

    @Test func choiceRequestBytes() async throws {
        let text = try await requestText(questions: [department])
        #expect(
            text == #"{"input":"The package arrived with a broken screen.","model":"gpt-6-luna","#
                + #""questions":[{"choices":[{"description":"payments, charges, refunds","value":"billing"},"#
                + #"{"value":"technical"}],"instructions":"Which department should handle this?","type":"choice"}]}"#
        )
    }

    @Test func scoreRequestBytes() async throws {
        let text = try await requestText(questions: [severity])
        #expect(
            text == #"{"input":"The package arrived with a broken screen.","model":"gpt-6-luna","#
                + #""questions":[{"instructions":"How severe is the problem?","#
                + #""levels":[{"description":"cosmetic","label":"Minor"},{"label":"Moderate"},{"label":"Severe"}],"#
                + #""type":"score"}]}"#
        )
    }

    @Test func requestBytesWithOptions() async throws {
        var options = DecisionOptions(cacheKey: "triage-v3", userID: "user-hash")
        options[custom: OpenAIDecisionModel.self] = .init(
            extraBody: ["prompt_cache_options": ["mode": "implicit"]]
        )
        let text = try await requestText(questions: [damaged, department], options: options)
        #expect(
            text == #"{"input":"The package arrived with a broken screen.","model":"gpt-6-luna","#
                + #""prompt_cache_key":"triage-v3","prompt_cache_options":{"mode":"implicit"},"#
                + #""questions":[{"instructions":"Does the customer report a damaged item?","type":"predicate"},"#
                + #"{"choices":[{"description":"payments, charges, refunds","value":"billing"},"#
                + #"{"value":"technical"}],"instructions":"Which department should handle this?","type":"choice"}],"#
                + #""safety_identifier":"user-hash"}"#
        )
    }

    @Test func requestBytesWithImages() async throws {
        var options = DecisionOptions()
        options[custom: OpenAIDecisionModel.self] = .init(imageDetail: .high)
        let text = try await requestText(
            state: .segments([
                .text("A photo"),
                .text("from a claim:"),
                .attachment(DecisionState.Attachment(imageData: Data([1, 2]), mimeType: "image/png")),
                .text(""),
                .attachment(
                    DecisionState.Attachment(
                        imageURL: URL(string: "https://example.com/a.jpg")!,
                        mimeType: "image/jpeg"
                    )
                ),
            ]),
            questions: [damaged],
            options: options
        )
        #expect(
            text == #"{"input":[{"content":[{"text":"A photo\nfrom a claim:","type":"input_text"},"#
                + #"{"detail":"high","image_url":"data:image/png;base64,AQI=","type":"input_image"},"#
                + #"{"detail":"high","image_url":"https://example.com/a.jpg","type":"input_image"}],"#
                + #""role":"user"}],"model":"gpt-6-luna","#
                + #""questions":[{"instructions":"Does the customer report a damaged item?","type":"predicate"}]}"#
        )
    }

    @Test func imageWithoutDetailOmitsIt() async throws {
        let text = try await requestText(
            state: .segments([.attachment(DecisionState.Attachment(imageData: Data([1, 2]), mimeType: "image/png"))]),
            questions: [damaged]
        )
        #expect(
            text.hasPrefix(
                #"{"input":[{"content":[{"image_url":"data:image/png;base64,AQI=","type":"input_image"}],"role":"user"}],"#
            )
        )
    }

    @Test func jsonObjectStateIsInputJSON() async throws {
        let text = try await requestText(
            state: .json(["ticket": "charged twice", "order": 7]),
            questions: [damaged]
        )
        #expect(
            text.hasPrefix(
                #"{"input":[{"content":[{"data":{"order":7,"ticket":"charged twice"},"type":"input_json"}],"#
                    + #""role":"user"}],"#
            )
        )
    }

    @Test func jsonArrayOfObjectsIsInputJSON() async throws {
        let text = try await requestText(state: .json([["a": 1], ["b": 2]]), questions: [damaged])
        #expect(text.hasPrefix(#"{"input":[{"content":[{"data":[{"a":1},{"b":2}],"type":"input_json"}],"#))
    }

    @Test func otherJSONIsCompactText() async throws {
        let text = try await requestText(state: .json([1, "two"]), questions: [damaged])
        #expect(text.hasPrefix(#"{"input":"[1,\"two\"]","#))
    }

    @Test func textSegmentsAreOneString() async throws {
        let text = try await requestText(state: .segments([.text("a"), .text("b")]), questions: [damaged])
        #expect(text.hasPrefix(#"{"input":"a\nb","#))
    }

    @Test func jsonThatCannotBeEncodedThrowsBeforeSending() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: response(predicateAnswer))
        let session = DecisionSession(model: makeModel(host), state: .json([1, .double(.infinity)]))

        do {
            _ = try await session.decide([damaged])
            Issue.record("Expected the request to fail.")
        } catch let error as DecisionError {
            #expect(error.kind == .invalidRequest)
            #expect(error.underlyingError is EncodingError)
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func jsonStringIsSentAsItsText() async throws {
        let string = try await requestText(state: .json(.string("true")), questions: [damaged])
        let bool = try await requestText(state: .json(.bool(true)), questions: [damaged])
        #expect(string.hasPrefix(#"{"input":"true","#))
        #expect(string == bool)
    }

    // MARK: - Recorded responses

    /// The questions of the request that produced the recorded response.
    private static let recordedQuestions: [Question] = [
        .binary(instructions: "Is the package damaged?"),
        .choice(instructions: "Which department?", options: [ChoiceOption("shipping"), ChoiceOption("billing")]),
        .score(instructions: "How severe?", levels: ["minor", "moderate", "severe"]),
    ]

    /// The body of the request that produced the recorded response.
    private static let recordedRequest = """
        {"model": "gpt-6-luna", "input": "The package arrived with a crushed corner and a torn label.",
         "questions": [{"type": "predicate", "instructions": "Is the package damaged?"},
           {"type": "choice", "instructions": "Which department?",
            "choices": [{"value": "shipping"}, {"value": "billing"}]},
           {"type": "score", "instructions": "How severe?",
            "levels": [{"label": "minor"}, {"label": "moderate"}, {"label": "severe"}]}]}
        """

    private static func fixture(_ name: String) throws -> String {
        let url = try #require(
            Bundle.module.url(forResource: name, withExtension: "json", subdirectory: "Fixtures/OpenAI")
        )
        return String(decoding: try Data(contentsOf: url), as: UTF8.self)
    }

    @Test func decodesRecordedResponse() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: try Self.fixture("gpt-6-luna-response"))
        let session = DecisionSession(
            model: makeModel(host),
            state: "The package arrived with a crushed corner and a torn label."
        )

        let response = try await session.decide(Self.recordedQuestions)

        // The request has the same fields and values as the one that was recorded.
        let sent = try JSONSerialization.jsonObject(with: try #require(host.recorded.first).body) as? NSDictionary
        let recorded = try JSONSerialization.jsonObject(with: Data(Self.recordedRequest.utf8)) as? NSDictionary
        #expect(sent != nil)
        #expect(sent == recorded)

        let answers = try response.answers()
        guard case .binary(let binary) = answers[0],
            case .choice(let choice) = answers[1],
            case .score(let score) = answers[2]
        else {
            Issue.record("Expected binary, choice, and score answers.")
            return
        }
        #expect(binary.probability == 1)
        #expect(binary.confidence == nil)
        #expect(choice.value == "shipping")
        #expect(choice.distribution.map(\.option) == ["shipping", "billing"])
        #expect(choice.distribution.map(\.probability) == [1, 0])
        #expect(choice.confidence == 1)
        #expect(score.value == 0.5)
        #expect(score.probabilities == [0.5, 0.5, 0])
        #expect(score.confidence == 0.25)
        #expect(score.levels.map(\.label) == ["minor", "moderate", "severe"])

        #expect(response.modelID == "gpt-6-luna")
        #expect(response.usage.inputTokenCount == 369)
        #expect(response.usage.outputTokenCount == 0)
        #expect(response.usage.cachedInputTokenCount == 0)
        #expect(
            response.metadata == [
                "usage": [
                    "input_tokens_details": ["cache_write_tokens": 0],
                    "output_tokens_details": ["reasoning_tokens": 0],
                    "total_tokens": 369,
                ]
            ]
        )
    }

    @Test func recordedErrorIsNotRetried() async throws {
        let body = try Self.fixture("invalid-question-type-error")
        let host = StubURLProtocol.Host()
        host.enqueue(json: body, statusCode: 400)
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        do {
            _ = try await session.decide([damaged])
            Issue.record("Expected the request to fail.")
        } catch let error as DecisionError {
            #expect(error.kind == .httpError)
            #expect(error.response?.status.code == 400)
            #expect(error.bodyText == body)
            #expect(error.message == "HTTP error (status 400): \(body)")
            #expect(!error.isRetryable)
        }
        #expect(host.recorded.count == 1)
    }

    // MARK: - Answers

    @Test func decodesEachAnswerKind() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {
                  "model": "gpt-6-luna",
                  "answers": [\(predicateAnswer), \(choiceAnswer), \(scoreAnswer)],
                  "usage": {
                    "input_tokens": 128,
                    "input_tokens_details": {"cached_tokens": 64, "cache_write_tokens": 32},
                    "output_tokens": 0,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 128
                  },
                  "service_tier": "default"
                }
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "The package arrived with a broken screen.")

        let response = try await session.decide([damaged, department, severity])
        let answers = try response.answers()

        guard case .binary(let binary) = answers[0] else {
            Issue.record("Expected a binary answer.")
            return
        }
        #expect(binary.probability == 0.95)
        #expect(binary.confidence == nil)

        guard case .choice(let choice) = answers[1] else {
            Issue.record("Expected a choice answer.")
            return
        }
        #expect(choice.value == "billing")
        #expect(choice.confidence == 0.93)
        #expect(choice.distribution.map(\.option) == ["billing", "technical"])
        #expect(choice.distribution.map(\.probability) == [0.93, 0.07])

        guard case .score(let score) = answers[2] else {
            Issue.record("Expected a score answer.")
            return
        }
        #expect(score.value == 1.1)
        #expect(score.probabilities == [0.2, 0.5, 0.3])
        #expect(score.confidence == 0.55)
        #expect(score.levels.map(\.label) == ["Minor", "Moderate", "Severe"])

        #expect(response.modelID == "gpt-6-luna")
        #expect(response.usage.inputTokenCount == 128)
        #expect(response.usage.outputTokenCount == 0)
        #expect(response.usage.cachedInputTokenCount == 64)
        #expect(
            response.metadata == [
                "service_tier": "default",
                "usage": [
                    "input_tokens_details": ["cache_write_tokens": 32],
                    "output_tokens_details": ["reasoning_tokens": 0],
                    "total_tokens": 128,
                ],
            ]
        )
    }

    @Test func scoreProbabilitiesAreOrderedByValue() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: response(
                """
                {"type": "score", "name": null, "score": 1.1, "confidence": 0.55,
                 "probabilities": [
                   {"value": 2, "label": "Severe", "probability": 0.3},
                   {"value": 0, "label": "Minor", "probability": 0.2},
                   {"value": 1, "label": "Moderate", "probability": 0.5}
                 ]}
                """
            )
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")
        let score = try await session.score("How severe is the problem?", levels: ["Minor", "Moderate", "Severe"])
        #expect(score.probabilities == [0.2, 0.5, 0.3])
    }

    @Test func choiceOutcomesFollowQuestionOrder() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: response(
                """
                {"type": "choice", "name": null, "choice": "billing", "confidence": 0.93,
                 "probabilities": [{"value": "technical", "probability": 0.07}, {"value": "billing", "probability": 0.93}]}
                """
            )
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")
        let choice = try await session.choice(
            "Which department?",
            from: [ChoiceOption("billing"), ChoiceOption("technical")]
        )
        #expect(choice.distribution.map(\.option) == ["billing", "technical"])
    }

    @Test func refusalBetweenTwoAnswersFailsOnlyItsDecision() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: response(predicateAnswer, #"{"type": "refusal", "name": null}"#, scoreAnswer))
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        let response = try await session.decide([damaged, department, severity])

        #expect(response.decisions.count == 3)
        #expect(throws: Never.self) { try response.decisions[0].answer }
        #expect(throws: Never.self) { try response.decisions[2].answer }
        guard case .failure(let error) = response.decisions[1].result else {
            Issue.record("Expected a refusal.")
            return
        }
        #expect(error.kind == .refusal)
        #expect(error.questionIndex == 1)
        #expect(error.message == "The model refused to answer.")
    }

    @Test(
        arguments: [
            // An unknown answer type.
            #"{"type": "box", "name": null}"#,
            // A missing probability.
            #"{"type": "predicate", "name": null}"#,
            // A Boolean choice value, which this client does not read.
            """
            {"type": "choice", "name": null, "choice": true, "confidence": 0.9,
             "probabilities": [{"value": true, "probability": 0.9}, {"value": false, "probability": 0.1}]}
            """,
            // A repeated score level.
            """
            {"type": "score", "name": null, "score": 0, "confidence": 0.5,
             "probabilities": [{"value": 0, "label": "a", "probability": 0.5}, {"value": 0, "label": "a", "probability": 0.5}]}
            """,
            // A score level outside the scale.
            """
            {"type": "score", "name": null, "score": 0, "confidence": 0.5,
             "probabilities": [{"value": 0, "label": "a", "probability": 0.5}, {"value": 5, "label": "b", "probability": 0.5}]}
            """,
        ]
    )
    func malformedAnswerFailsOnlyItsDecision(answer: String) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: response(predicateAnswer, answer, predicateAnswer))
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        let response = try await session.decide([damaged, damaged, damaged])

        #expect(throws: Never.self) { try response.decisions[0].answer }
        #expect(throws: Never.self) { try response.decisions[2].answer }
        guard case .failure(let error) = response.decisions[1].result else {
            Issue.record("Expected a failed decision.")
            return
        }
        #expect(error.kind == .decodingError)
        #expect(error.questionIndex == 1)
    }

    @Test func booleanChoiceValueNamesTheStringSubset() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: response(
                """
                {"type": "choice", "name": null, "choice": "billing", "confidence": 0.9,
                 "probabilities": [{"value": "billing", "probability": 0.9}, {"value": false, "probability": 0.1}]}
                """
            )
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")
        let response = try await session.decide([department])
        guard case .failure(let error) = response.decisions[0].result else {
            Issue.record("Expected a failed decision.")
            return
        }
        #expect(error.message.contains("string choice values only"))
    }

    @Test func answerOfWrongKindFailsOnlyItsDecision() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: response(predicateAnswer, predicateAnswer))
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        let response = try await session.decide([damaged, department])

        #expect(throws: Never.self) { try response.decisions[0].answer }
        guard case .failure(let error) = response.decisions[1].result else {
            Issue.record("Expected a failed decision.")
            return
        }
        #expect(error.kind == .invalidResponse)
    }

    @Test func wrongNumberOfAnswersThrows() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: response(predicateAnswer))
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        await expectDecisionError(.invalidResponse("Expected 2 answers, not 1.")) {
            try await session.decide([damaged, damaged])
        }
    }

    @Test func omittedUsageHasNoCounts() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: response(predicateAnswer))
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        let response = try await session.decide([damaged])

        #expect(response.usage == DecisionSession.Usage())
        #expect(response.usage.inputTokenCount == nil)
        #expect(response.usage.cachedInputTokenCount == nil)
        #expect(response.metadata.isEmpty)
    }

    @Test func usageWithoutCachedTokensKeepsOtherDetails() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: """
                {"model": "gpt-6-luna", "answers": [\(predicateAnswer)],
                 "usage": {"input_tokens": 10, "input_tokens_details": {"cache_write_tokens": 4}}}
                """
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        let response = try await session.decide([damaged])

        #expect(response.usage.inputTokenCount == 10)
        #expect(response.usage.outputTokenCount == nil)
        #expect(response.usage.cachedInputTokenCount == nil)
        #expect(response.metadata == ["usage": ["input_tokens_details": ["cache_write_tokens": 4]]])
    }

    @Test func missingModelUsesConfiguredModelID() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"answers": [\#(predicateAnswer)]}"#)
        let session = DecisionSession(model: makeModel(host), state: "ticket")
        let response = try await session.decide([damaged])
        #expect(response.modelID == "gpt-6-luna")
    }

    @Test func bodyWithoutAnswersThrowsDecodingError() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "gpt-6-luna"}"#)
        let session = DecisionSession(model: makeModel(host), state: "ticket")
        do {
            _ = try await session.decide([damaged])
            Issue.record("Expected the request to fail.")
        } catch let error as DecisionError {
            #expect(error.kind == .decodingError)
        }
    }

    // MARK: - HTTP errors and retries

    @Test(arguments: [429, 503, 529])
    func retriesEligibleStatusCodes(statusCode: Int) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"error": {"message": "Rate limit reached.", "type": "requests", "code": "rate_limit_exceeded"}}"#,
            statusCode: statusCode
        )
        host.enqueue(json: predicateResponse)
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        let probability = try await session.probability(of: "Is the item damaged?")

        #expect(probability == 0.95)
        #expect(host.recorded.count == 2)
        #expect(host.recorded.map(\.body) == [host.recorded[0].body, host.recorded[0].body])
    }

    @Test func neverPolicyDoesNotRetry() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": {"message": "Slow down."}}"#, statusCode: 429, headers: ["Retry-After": "7"])
        let session = DecisionSession(model: makeModel(host, retryPolicy: .never), state: "ticket")

        do {
            _ = try await session.probability(of: "Is the item damaged?")
            Issue.record("Expected the request to fail.")
        } catch let error as DecisionError {
            #expect(error.kind == .rateLimited)
            #expect(error.retryAfter == .seconds(7))
            #expect(error.isRetryable)
        }
        #expect(host.recorded.count == 1)
    }

    @Test func authenticationFailureIsNotRetriedAndRedactsKey() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(
            json: #"{"error": {"message": "Incorrect API key provided: test-key.", "code": "invalid_api_key"}}"#,
            statusCode: 401
        )
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        do {
            _ = try await session.probability(of: "Is the item damaged?")
            Issue.record("Expected the request to fail.")
        } catch let error as DecisionError {
            #expect(error.kind == .authenticationFailed)
            #expect(error.response?.status.code == 401)
            #expect(error.bodyText?.contains("test-key") == false)
            #expect(!error.message.contains("test-key"))
        }
        #expect(host.recorded.count == 1)
    }

    @Test func badRequestIsNotRetried() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"error": {"message": "Invalid value."}}"#, statusCode: 400)
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        do {
            _ = try await session.probability(of: "Is the item damaged?")
            Issue.record("Expected the request to fail.")
        } catch let error as DecisionError {
            #expect(error.kind == .httpError)
        }
        #expect(host.recorded.count == 1)
    }

    @Test func missingAPIKeyThrowsBeforeSending() async throws {
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: makeModel(host, apiKey: nil), state: "ticket")

        await expectDecisionError(.missingCredentials) {
            try await session.probability(of: "Is the item damaged?")
        }
        let emptyKey = DecisionSession(model: makeModel(host, apiKey: ""), state: "ticket")
        await expectDecisionError(.missingCredentials) {
            try await emptyKey.probability(of: "Is the item damaged?")
        }
        #expect(host.recorded.isEmpty)
    }

    // MARK: - Limits

    @Test func capabilities() {
        let capabilities = OpenAIDecisionModel(apiKey: "key").capabilities
        #expect(capabilities.maximumQuestions == 400)
        #expect(capabilities.maximumChoiceOptions == 255)
        #expect(capabilities.maximumScoreLevels == 10)
        #expect(capabilities.supportedAttachmentKinds == [.image])
        #expect(capabilities.maximumAttachments == nil)
        #expect(capabilities.questionKinds == [.binary, .choice, .score])
        #expect(capabilities.probabilitySource == .unspecified)
    }

    @Test func acceptsBatchAtTheLimits() async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: response())
        let options = (0 ..< 255).map { ChoiceOption("option \($0)") }
        let levels = (0 ..< 10).map { ScoreLevel("level \($0)") }
        var questions = Array(repeating: damaged, count: 398)
        questions.append(.choice(instructions: "Which?", options: options))
        questions.append(.score(instructions: "How much?", levels: levels))

        // The empty response fails the batch after the request is sent.
        _ = try? await DecisionSession(model: makeModel(host), state: "ticket").decide(questions)
        #expect(host.recorded.count == 1)
    }

    @Test func rejectsBatchesOverTheLimitsBeforeSending() async throws {
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        await expectDecisionError(
            .unsupportedQuestion(
                index: 400,
                reason: "OpenAIDecisionModel accepts at most 400 questions in one request, not 401."
            )
        ) {
            try await session.decide(Array(repeating: damaged, count: 401))
        }
        await expectDecisionError(
            .unsupportedQuestion(index: 0, reason: "The model supports at most 255 choice options, not 256.")
        ) {
            try await session.decide(
                .choice(instructions: "Which?", options: (0 ..< 256).map { ChoiceOption("option \($0)") })
            )
        }
        await expectDecisionError(
            .unsupportedQuestion(index: 0, reason: "The model supports at most 10 score levels, not 11.")
        ) {
            try await session.decide(.score(instructions: "How much?", levels: (0 ..< 11).map { "level \($0)" }))
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func executorChecksLimitsWithoutSession() async throws {
        let host = StubURLProtocol.Host()
        let executor = makeModel(host).makeExecutor()

        await expectDecisionError(
            .unsupportedQuestion(
                index: 400,
                reason: "OpenAI accepts at most 400 questions in one request, not 401."
            )
        ) {
            try await executor.decide(
                DecisionRequest(state: "ticket", questions: Array(repeating: damaged, count: 401))
            )
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func rejectsBinaryCriteria() async throws {
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: makeModel(host), state: "ticket")

        await expectDecisionError(
            .unsupportedQuestion(
                index: 0,
                reason: "OpenAI predicate questions have no criteria. Put the criteria in the instructions."
            )
        ) {
            try await session.decide(
                .binary(instructions: "Urgent?", criteria: BinaryCriteria(whenTrue: "today", whenFalse: "later"))
            )
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func rejectsUnsupportedAttachmentsBeforeSending() async throws {
        let host = StubURLProtocol.Host()
        let model = makeModel(host)
        let cases: [(DecisionState.Attachment, DecisionError)] = [
            (
                DecisionState.Attachment(audioData: Data([1]), mimeType: "audio/wav"),
                .unsupportedState("OpenAIDecisionModel does not support audio attachments.")
            ),
            (
                DecisionState.Attachment(documentData: Data([1])),
                .unsupportedState("OpenAIDecisionModel does not support document attachments.")
            ),
            (
                DecisionState.Attachment(imageURL: URL(fileURLWithPath: "/tmp/a.png"), mimeType: "image/png"),
                .unsupportedState(
                    "OpenAI reads image URLs over HTTP and HTTPS only. Pass the bytes of a local file as data."
                )
            ),
            (
                DecisionState.Attachment(imageData: Data(), mimeType: "image/png"),
                .unsupportedState("OpenAI does not accept an empty image attachment.")
            ),
        ]
        for (attachment, expected) in cases {
            let session = DecisionSession(model: model, state: .segments([.attachment(attachment)]))
            await expectDecisionError(expected) {
                try await session.decide([damaged])
            }
        }
        #expect(host.recorded.isEmpty)
    }

    @Test(arguments: ["model", "input", "questions", "prompt_cache_key", "safety_identifier"])
    func rejectsReservedExtraBodyFields(key: String) async throws {
        let host = StubURLProtocol.Host()
        var options = DecisionOptions()
        options[custom: OpenAIDecisionModel.self] = .init(extraBody: [key: "x"])
        let session = DecisionSession(model: makeModel(host), state: "ticket", options: options)

        await expectDecisionError(
            .unsupportedOption("CustomOptions.extraBody cannot set the reserved field \"\(key)\".")
        ) {
            try await session.decide([damaged])
        }
        #expect(host.recorded.isEmpty)
    }

    /// A grapheme cluster of two Unicode scalars: "e" and a combining acute accent.
    private static let accentedE = "e\u{301}"

    @Test func acceptsCacheKeyAndUserIDAtTheLimits() async throws {
        // 64 and 128 Unicode scalars, in 32 and 64 grapheme clusters.
        let cacheKey = String(repeating: Self.accentedE, count: 32)
        let userID = String(repeating: Self.accentedE, count: 64)
        #expect(cacheKey.unicodeScalars.count == 64)
        #expect(userID.unicodeScalars.count == 128)

        let text = try await requestText(
            questions: [damaged],
            options: DecisionOptions(cacheKey: cacheKey, userID: userID)
        )
        let body = try #require(try JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any])
        #expect(body["prompt_cache_key"] as? String == cacheKey)
        #expect(body["safety_identifier"] as? String == userID)
    }

    @Test func rejectsCacheKeyAndUserIDOverTheLimits() async throws {
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: makeModel(host), state: "ticket")
        // 65 and 129 Unicode scalars, in 33 and 65 grapheme clusters.
        let cacheKey = String(repeating: Self.accentedE, count: 32) + "k"
        let userID = String(repeating: Self.accentedE, count: 64) + "u"

        await expectDecisionError(
            .unsupportedOption("OpenAI accepts a cache key of at most 64 Unicode scalars, not 65.")
        ) {
            try await session.decide([damaged], options: DecisionOptions(cacheKey: cacheKey))
        }
        await expectDecisionError(
            .unsupportedOption("OpenAI accepts a user ID of at most 128 Unicode scalars, not 129.")
        ) {
            try await session.decide([damaged], options: DecisionOptions(userID: userID))
        }
        await expectDecisionError(
            .unsupportedOption("OpenAI accepts a cache key of at most 64 Unicode scalars, not 65.")
        ) {
            try await session.decide([damaged], options: DecisionOptions(cacheKey: String(repeating: "k", count: 65)))
        }
        #expect(host.recorded.isEmpty)
    }

    @Test func ignoresOptionsForOtherModels() async throws {
        var options = DecisionOptions()
        options[custom: SystemOneDecisionModel.self] = .init(extraBody: ["model": "other"])
        let text = try await requestText(questions: [damaged], options: options)
        #expect(text.contains(#""model":"gpt-6-luna""#))
        #expect(!text.contains("other"))
    }

    // MARK: - Configuration

    @Test func environmentAPIKey() {
        #expect(OpenAIDecisionModel.environmentAPIKey(from: ["OPENAI_API_KEY": " abc "]) == "abc")
        #expect(OpenAIDecisionModel.environmentAPIKey(from: ["OPENAI_API_KEY": "  "]) == nil)
        #expect(OpenAIDecisionModel.environmentAPIKey(from: [:]) == nil)
    }

    @Test func descriptionOmitsAPIKey() {
        let model = OpenAIDecisionModel(apiKey: "secret-value")
        #expect(!String(describing: model).contains("secret-value"))
        #expect(!String(reflecting: model).contains("secret-value"))
        #expect(model.modelID == "gpt-6-luna")
        #expect(OpenAIDecisionModel.defaultModelID == "gpt-6-luna")
        #expect(model.baseURL == URL(string: "https://api.openai.com/v1/")!)
        #expect(model.retryPolicy == .default)
    }
}

// MARK: - Live

@Suite(
    "OpenAIDecisionModel live",
    .enabled(if: OpenAIDecisionModel.environmentAPIKey() != nil)
)
struct OpenAIDecisionModelLiveTests {
    @Test func binaryChoiceAndScore() async throws {
        let session = DecisionSession(
            model: OpenAIDecisionModel(),
            state: .text("Our checkout has returned 500 errors since 9am. Customers cannot pay.")
        )

        let response = try await session.decide([
            .binary(instructions: "Is this ticket about a software error?"),
            .choice(
                instructions: "Which team should handle this ticket?",
                options: [ChoiceOption("billing"), ChoiceOption("technical"), ChoiceOption("sales")]
            ),
            .score(
                instructions: "How urgent is this ticket?",
                levels: [ScoreLevel("Routine"), ScoreLevel("Soon"), ScoreLevel("Immediate", description: "now")]
            ),
        ])

        let answers = try response.answers()
        guard case .binary(let binary) = answers[0] else {
            Issue.record("Expected a binary answer.")
            return
        }
        #expect((0 ... 1).contains(binary.probability))
        #expect(binary.confidence == nil)
        #expect((response.usage.inputTokenCount ?? 0) > 0)
    }

    @Test func image() async throws {
        let session = DecisionSession(
            model: OpenAIDecisionModel(),
            state: .segments([
                .text("An image:"),
                .attachment(DecisionState.Attachment(imageData: redPNG, mimeType: "image/png")),
            ])
        )

        let red = try await session.probability(of: "Is the image red?")
        #expect(red > 0.5)
    }
}
