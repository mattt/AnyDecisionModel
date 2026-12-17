import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A remote backend whose request body the wire format tests record.
enum WireBackend: String, CaseIterable, CustomTestStringConvertible {
    case systemOne
    case jev
    case ollama
    case gemini

    var testDescription: String { rawValue }

    func makeModel(_ host: StubURLProtocol.Host) throws -> any DecisionModel {
        let session = StubURLProtocol.makeSession()
        switch self {
        case .systemOne:
            return try SystemOneDecisionModel(baseURL: host.baseURL, modelID: "my-model", session: session)
        case .jev:
            return SystemOneDecisionModel.jev(baseURL: host.baseURL, apiKey: "test-key", session: session)
        case .ollama:
            return SystemOneDecisionModel.ollama(
                modelID: "nimble",
                baseURL: host.baseURL,
                apiKey: nil,
                session: session
            )
        case .gemini:
            return GeminiDecisionModel(baseURL: host.baseURL, apiKey: "test-key", session: session)
        }
    }

    /// Sends questions and returns the request body.
    func requestBody(for questions: [Question]) async throws -> Data {
        let host = StubURLProtocol.Host()
        // The response has no answers, so every decision fails after the request is recorded.
        host.enqueue(json: #"{"model": "m", "answers": {}}"#)
        let session = DecisionSession(model: try makeModel(host), state: "The checkout is down.")
        _ = try? await session.decide(questions)
        return try #require(host.recorded.first).body
    }

    /// Checks a request body against the expected JSON text, byte for byte.
    ///
    /// Every model sends questions in batch order,
    /// choice options in the question's order,
    /// and other object keys sorted.
    func expectBody(
        _ body: Data,
        systemOneQuestions: String,
        geminiQuestions: String,
        sourceLocation: SourceLocation = #_sourceLocation
    ) throws {
        let expected: String
        switch self {
        case .systemOne:
            expected = #"{"model":"my-model","questions":\#(systemOneQuestions),"state":"The checkout is down."}"#
        case .jev:
            expected = #"{"model":"jev-latest","questions":\#(systemOneQuestions),"state":"The checkout is down."}"#
        case .ollama:
            expected = #"{"model":"nimble","questions":\#(systemOneQuestions),"state":"The checkout is down."}"#
        case .gemini:
            expected = #"{"input":"The checkout is down.","model":"gemini-decision-2","questions":\#(geminiQuestions)}"#
        }
        #expect(body == Data(expected.utf8), sourceLocation: sourceLocation)
    }

    /// The questions that version 0.11 sends for ``WireFormatTests/questions``,
    /// in the System One dialect.
    static let systemOneQuestions =
        #"{"0":{"instructions":"Is this urgent?","type":"noul"},"#
        + #""1":{"criteria":{"false":"The customer asks for anything else.","#
        + #""true":"The customer asks for money back."},"instructions":"Is this a refund request?","type":"noul"},"#
        + #""2":{"criteria":{"billing":"payments, refunds","technical":null},"#
        + #""instructions":"Which team?","type":"choice"},"#
        + #""3":{"criteria":["Calm","Frustrated","Very angry"],"instructions":"How angry?","type":"score"}}"#

    /// The questions that version 0.11 sends for ``WireFormatTests/questions``,
    /// in the Gemini dialect.
    static let geminiQuestions =
        #"{"0":{"instructions":"Is this urgent?","type":"noul"},"#
        + #""1":{"criteria":{"false_description":"The customer asks for anything else.","#
        + #""true_description":"The customer asks for money back."},"#
        + #""instructions":"Is this a refund request?","type":"noul"},"#
        + #""2":{"criteria":{"billing":"payments, refunds","technical":""},"#
        + #""instructions":"Which team?","type":"choice"},"#
        + #""3":{"criteria":["Calm","Frustrated","Very angry"],"instructions":"How angry?","type":"score"}}"#
}

/// Checks that the built-in HTTP backends send the request bodies that version 0.11 sends.
///
/// The expected bodies were checked against `main` before questions had payloads and identifiers.
/// Version 0.11 sent Gemini's keys in an order that depended on hashing;
/// the Gemini model now sorts them as the System One model does.
/// Positions stay the wire keys, so a question's identifier never reaches the server.
@Suite("Wire format")
struct WireFormatTests {
    static let questions: [Question] = [
        .binary(instructions: "Is this urgent?"),
        .binary(
            instructions: "Is this a refund request?",
            criteria: BinaryCriteria(
                whenTrue: "The customer asks for money back.",
                whenFalse: "The customer asks for anything else."
            )
        ),
        .choice(
            instructions: "Which team?",
            options: [ChoiceOption("billing", description: "payments, refunds"), ChoiceOption("technical")]
        ),
        .score(instructions: "How angry?", levels: ["Calm", "Frustrated", "Very angry"]),
    ]

    /// The same questions, built from payloads with identifiers.
    static let identifiedQuestions: [Question] = [
        .binary(BinaryQuestion(instructions: "Is this urgent?", id: "urgent")),
        .binary(
            BinaryQuestion(
                instructions: "Is this a refund request?",
                criteria: BinaryCriteria(
                    whenTrue: "The customer asks for money back.",
                    whenFalse: "The customer asks for anything else."
                ),
                id: "refund"
            )
        ),
        .choice(
            ChoiceQuestion(
                instructions: "Which team?",
                options: [ChoiceOption("billing", description: "payments, refunds"), ChoiceOption("technical")],
                id: "team"
            )
        ),
        .score(instructions: "How angry?", levels: [ScoreLevel("Calm"), "Frustrated", "Very angry"], id: "anger"),
    ]

    @Test(arguments: WireBackend.allCases)
    func bodyMatchesVersionZeroEleven(backend: WireBackend) async throws {
        try backend.expectBody(
            try await backend.requestBody(for: Self.questions),
            systemOneQuestions: WireBackend.systemOneQuestions,
            geminiQuestions: WireBackend.geminiQuestions
        )
    }

    @Test(arguments: WireBackend.allCases)
    func identifiersDoNotReachTheServer(backend: WireBackend) async throws {
        try backend.expectBody(
            try await backend.requestBody(for: Self.identifiedQuestions),
            systemOneQuestions: WireBackend.systemOneQuestions,
            geminiQuestions: WireBackend.geminiQuestions
        )
    }

    /// A level description changes the level's text on the wire;
    /// an identifier changes nothing.
    @Test(arguments: WireBackend.allCases)
    func bodyWithIdentifierAndLevelDescription(backend: WireBackend) async throws {
        let questions: [Question] = [
            .binary(instructions: "Is this urgent?", id: "urgent"),
            .score(
                instructions: "How angry?",
                levels: ["Calm", ScoreLevel("Angry", description: "The customer threatens to leave.")],
                id: "anger"
            ),
        ]
        let wireQuestions =
            #"{"0":{"instructions":"Is this urgent?","type":"noul"},"#
            + #""1":{"criteria":["Calm","Angry: The customer threatens to leave."],"#
            + #""instructions":"How angry?","type":"score"}}"#
        try backend.expectBody(
            try await backend.requestBody(for: questions),
            systemOneQuestions: wireQuestions,
            geminiQuestions: wireQuestions
        )
    }

    /// A choice question's options keep the caller's order,
    /// which is not the order of their names.
    @Test(arguments: WireBackend.allCases)
    func choiceOptionsKeepTheQuestionOrder(backend: WireBackend) async throws {
        let questions: [Question] = [
            .choice(
                instructions: "Which team?",
                options: [
                    ChoiceOption("technical"),
                    ChoiceOption("billing", description: "payments, refunds"),
                    ChoiceOption("Sales"),
                    ChoiceOption("account_management", description: "renewals"),
                ]
            )
        ]
        try backend.expectBody(
            try await backend.requestBody(for: questions),
            systemOneQuestions:
                #"{"0":{"criteria":{"technical":null,"billing":"payments, refunds","Sales":null,"#
                + #""account_management":"renewals"},"instructions":"Which team?","type":"choice"}}"#,
            geminiQuestions:
                #"{"0":{"criteria":{"technical":"","billing":"payments, refunds","Sales":"","#
                + #""account_management":"renewals"},"instructions":"Which team?","type":"choice"}}"#
        )
    }

    /// An executor called without a session doesn't send a choice
    /// whose option names repeat,
    /// because the names would be duplicate keys in one object.
    @Test(arguments: WireBackend.allCases)
    func executorRejectsDuplicateOptionNames(backend: WireBackend) async throws {
        let host = StubURLProtocol.Host()
        host.enqueue(json: #"{"model": "m", "answers": {}}"#)
        let executor = try backend.makeModel(host).makeExecutor()
        let questions: [Question] = [
            .binary(instructions: "Is this urgent?"),
            .choice(
                instructions: "Which team?",
                options: [
                    ChoiceOption("a", description: "first"),
                    ChoiceOption("a", description: "second"),
                    ChoiceOption("b"),
                ]
            ),
        ]
        await expectDecisionError(
            DecisionError.invalidQuestion(index: 1, reason: #"The option name "a" occurs more than once."#)
        ) {
            _ = try await executor.decide(DecisionRequest(state: "The checkout is down.", questions: questions))
        }
        #expect(host.recorded.isEmpty)
    }

    /// Questions keep batch order,
    /// so the question at position 10 follows the question at position 9.
    @Test(arguments: WireBackend.allCases)
    func questionsKeepBatchOrder(backend: WireBackend) async throws {
        let questions = (0 ..< 11).map { Question.binary(instructions: "Q\($0)?") }
        let wireQuestions =
            "{"
            + (0 ..< 11).map { #""\#($0)":{"instructions":"Q\#($0)?","type":"noul"}"# }.joined(separator: ",")
            + "}"
        try backend.expectBody(
            try await backend.requestBody(for: questions),
            systemOneQuestions: wireQuestions,
            geminiQuestions: wireQuestions
        )
    }
}
