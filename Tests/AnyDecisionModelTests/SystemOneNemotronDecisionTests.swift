import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// Tests the System One configuration that the README documents
/// for NVIDIA Nemotron 3.5 Decision on vLLM and SGLang.
///
/// No server has been run for these tests.
/// The request follows `decision_utils.py` in the model's repository
/// and the request models of vLLM and SGLang,
/// and the response fixture follows the response that vLLM documents.
@Suite("SystemOneDecisionModel with Nemotron 3.5 Decision")
struct SystemOneNemotronDecisionTests {
    static let modelID = "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16"

    /// The limits of the checkpoint's `decision.json`,
    /// which vLLM and SGLang apply.
    static let capabilities = DecisionCapabilities(
        maximumQuestions: 512,
        maximumChoiceOptions: 256,
        maximumScoreLevels: 256,
        probabilitySource: .native
    )

    static let throughputMode: [String: JSONValue] = [
        "read_kwargs": ["decision_attention_layout": "state_sees_no_questions"]
    ]

    static func makeModel(
        _ host: StubURLProtocol.Host,
        extraBody: [String: JSONValue] = [:]
    ) throws -> SystemOneDecisionModel {
        try SystemOneDecisionModel(
            baseURL: host.baseURL,
            modelID: modelID,
            capabilities: capabilities,
            extraBody: extraBody,
            session: StubURLProtocol.makeSession(),
            retryPolicy: .never
        )
    }

    /// The questions of the model card's vLLM example,
    /// with one option without a description.
    static let questions: [Question] = [
        .choice(
            instructions: "Which team should handle this ticket?",
            options: [ChoiceOption("billing", description: "Payments and invoices"), ChoiceOption("operations")]
        ),
        .binary(instructions: "Does the ticket need urgent attention?"),
        .score(
            instructions: "How severe is the service impact?",
            levels: ["Low impact", "Degraded service", "Service unavailable"]
        ),
    ]

    static let questionsJSON =
        #"{"0":{"criteria":{"billing":"Payments and invoices","operations":null},"#
        + #""instructions":"Which team should handle this ticket?","type":"choice"},"#
        + #""1":{"instructions":"Does the ticket need urgent attention?","type":"noul"},"#
        + #""2":{"criteria":["Low impact","Degraded service","Service unavailable"],"#
        + #""instructions":"How severe is the service impact?","type":"score"}}"#

    private func recordBody(
        _ questions: [Question],
        about state: DecisionState,
        model: (StubURLProtocol.Host) throws -> SystemOneDecisionModel,
        options: DecisionOptions = DecisionOptions()
    ) async throws -> String {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "m", "answers": {}}"#)
        _ = try? await DecisionSession(model: try model(host), state: state).decide(questions, options: options)
        let recorded = try #require(host.recorded.first)
        #expect(recorded.url?.path == "/v1/systemone")
        return String(decoding: recorded.body, as: UTF8.self)
    }

    // MARK: - Request

    /// The default request reads each question with the state,
    /// which is the checkpoint's accuracy mode.
    ///
    /// An option without a description is sent with a `null` meaning,
    /// which `decision_utils.py` writes into the prompt as `null`
    /// and vLLM documents for a choice without a description.
    /// A binary question without criteria sends no criteria,
    /// so the server uses the checkpoint's default meanings.
    @Test func accuracyModeRequestMatchesFixture() async throws {
        let body = try await recordBody(
            Self.questions,
            about: .json(["ticket": "The service is down."]),
            model: { try Self.makeModel($0) }
        )
        #expect(
            body
                == #"{"model":"nvidia\/NVIDIA-Nemotron-3.5-Decision-8B-BF16","questions":"#
                + Self.questionsJSON
                + #","state":{"ticket":"The service is down."}}"#
        )
    }

    /// vLLM and SGLang read `read_kwargs.decision_attention_layout` for each request.
    @Test func throughputModeRequestMatchesFixture() async throws {
        let body = try await recordBody(
            Self.questions,
            about: "The service is down.",
            model: { try Self.makeModel($0, extraBody: Self.throughputMode) }
        )
        #expect(
            body
                == #"{"model":"nvidia\/NVIDIA-Nemotron-3.5-Decision-8B-BF16","questions":"#
                + Self.questionsJSON
                + #","read_kwargs":{"decision_attention_layout":"state_sees_no_questions"},"#
                + #""state":"The service is down."}"#
        )
    }

    /// A request option selects the mode for one request
    /// and replaces the model's `read_kwargs`.
    @Test func requestOptionSelectsModeForOneRequest() async throws {
        var options = DecisionOptions()
        options[custom: SystemOneDecisionModel.self] = .init(extraBody: Self.throughputMode)

        let body = try await recordBody(
            [.binary(instructions: "Is it down?")],
            about: "The service is down.",
            model: {
                try Self.makeModel(
                    $0,
                    extraBody: ["read_kwargs": ["decision_attention_layout": "state_sees_own_question"]]
                )
            },
            options: options
        )
        #expect(
            body
                == #"{"model":"nvidia\/NVIDIA-Nemotron-3.5-Decision-8B-BF16","#
                + #""questions":{"0":{"instructions":"Is it down?","type":"noul"}},"#
                + #""read_kwargs":{"decision_attention_layout":"state_sees_no_questions"},"#
                + #""state":"The service is down."}"#
        )
    }

    /// Binary criteria use only the keys `false` and `true`,
    /// which are the only keys that the checkpoint accepts.
    @Test func binaryCriteriaUseTrueAndFalseKeys() async throws {
        let body = try await recordBody(
            [.binary(instructions: "Urgent?", criteria: BinaryCriteria(whenTrue: "today", whenFalse: "can wait"))],
            about: "ticket",
            model: { try Self.makeModel($0) }
        )
        #expect(
            body.contains(#"{"criteria":{"false":"can wait","true":"today"},"instructions":"Urgent?","type":"noul"}"#)
        )
    }

    /// The request has only the fields that the servers accept:
    /// they reject unknown top-level fields and unknown question fields.
    @Test func requestHasOnlyKnownFields() async throws {
        let body = try await recordBody(
            Self.questions,
            about: "ticket",
            model: { try Self.makeModel($0, extraBody: Self.throughputMode) }
        )
        let object = try #require(try JSONSerialization.jsonObject(with: Data(body.utf8)) as? [String: Any])
        #expect(Set(object.keys) == ["model", "state", "questions", "read_kwargs"])
        let questions = try #require(object["questions"] as? [String: [String: Any]])
        for question in questions.values {
            #expect(Set(question.keys).isSubset(of: ["type", "instructions", "criteria"]))
        }
    }

    // MARK: - Limits

    @Test func capabilitiesRejectBatchesOverCheckpointLimitsBeforeRequest() async throws {
        let host = StubURLProtocol.Host()
        let session = DecisionSession(model: try Self.makeModel(host), state: "ticket")
        let options = (0 ..< 257).map { ChoiceOption("option \($0)") }
        let levels = (0 ..< 257).map { "level \($0)" }
        let questions = (0 ..< 513).map { Question.binary(instructions: "Question \($0)?") }

        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.choice(instructions: "Which?", options: options))
        }
        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.score(instructions: "How much?", levels: levels))
        }
        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(questions)
        }
        #expect(host.recorded.isEmpty)
    }

    // MARK: - Response

    /// Decodes a response in the shape that vLLM documents,
    /// with the fields that the model card says vLLM adds:
    /// `probabilities` and `confidence` for a binary answer.
    ///
    /// The fixture was written by hand from the model card and vLLM's documentation,
    /// not recorded from a server.
    @Test func decodesDocumentedVLLMResponse() async throws {
        let url = try #require(
            Bundle.module.url(
                forResource: "nemotron-decision-vllm-documented-response",
                withExtension: "json",
                subdirectory: "Fixtures/SystemOne"
            )
        )
        let host = StubURLProtocol.Host()
        host.enqueue(json: String(decoding: try Data(contentsOf: url), as: UTF8.self))
        let session = DecisionSession(model: try Self.makeModel(host), state: "The service is down.")

        let response = try await session.decide(Self.questions)

        #expect(response.modelID == Self.modelID)
        #expect(
            try response.answers() == [
                .choice(Choice("operations", ["billing": 0.03, "operations": 0.97], confidence: 0.97)),
                .binary(Binary(probability: 0.92, confidence: 0.92)),
                .score(
                    Score(
                        value: 1.8,
                        probabilities: [0.05, 0.1, 0.85],
                        confidence: 0.85,
                        levels: ["Low impact", "Degraded service", "Service unavailable"]
                    )
                ),
            ]
        )
        #expect(response.usage == DecisionSession.Usage(inputTokenCount: 312, outputTokenCount: 0))
    }
}
