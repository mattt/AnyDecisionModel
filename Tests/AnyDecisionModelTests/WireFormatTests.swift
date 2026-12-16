import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A remote backend whose request body the wire format tests record.
enum WireBackend: String, CaseIterable, CustomTestStringConvertible {
    case systemOne
    case jevFactory
    case ollamaFactory
    case jev
    case ollama
    case gemini

    var testDescription: String { rawValue }

    func makeModel(_ host: StubURLProtocol.Host) throws -> any DecisionModel {
        let session = StubURLProtocol.makeSession()
        switch self {
        case .systemOne:
            return try SystemOneDecisionModel(baseURL: host.baseURL, modelID: "my-model", session: session)
        case .jevFactory:
            return SystemOneDecisionModel.jev(baseURL: host.baseURL, apiKey: "test-key", session: session)
        case .ollamaFactory:
            return SystemOneDecisionModel.ollama(
                modelID: "nimble",
                baseURL: host.baseURL,
                apiKey: nil,
                session: session
            )
        case .jev:
            return JevDecisionModel(baseURL: host.baseURL, apiKey: "test-key", session: session)
        case .ollama:
            return OllamaDecisionModel(modelID: "nimble", baseURL: host.baseURL, session: session)
        case .gemini:
            return GeminiDecisionModel(baseURL: host.baseURL, apiKey: "test-key", session: session)
        }
    }

    /// Sends questions and returns the request body as text.
    ///
    /// The Gemini model encodes its body without sorted keys,
    /// so the order of its keys depends on hashing, as in version 0.11.
    /// Its body is returned with sorted keys, so that it can be compared.
    func requestBody(for questions: [Question]) async throws -> String {
        let host = StubURLProtocol.Host()
        // The response has no answers, so the call throws after the request is recorded.
        host.enqueue(json: #"{"model": "m", "answers": {}}"#)
        let session = DecisionSession(model: try makeModel(host), state: "The checkout is down.")
        _ = try? await session.decide(questions)
        let body = try #require(host.recorded.first).body
        guard self == .gemini else {
            return String(decoding: body, as: UTF8.self)
        }
        let object = try JSONSerialization.jsonObject(with: body)
        let sorted = try JSONSerialization.data(
            withJSONObject: object,
            options: [.sortedKeys, .withoutEscapingSlashes]
        )
        return String(decoding: sorted, as: UTF8.self)
    }

    /// The request body that version 0.11 sends for ``WireFormatTests/questions``.
    var expectedBody: String {
        switch self {
        case .systemOne:
            #"{"model":"my-model","questions":\#(Self.systemOneQuestions),"state":"The checkout is down."}"#
        case .jevFactory, .jev:
            #"{"model":"jev-latest","questions":\#(Self.systemOneQuestions),"state":"The checkout is down."}"#
        case .ollamaFactory, .ollama:
            #"{"model":"nimble","questions":\#(Self.systemOneQuestions),"state":"The checkout is down."}"#
        case .gemini:
            #"{"input":"The checkout is down.","model":"gemini-decision-1","questions":\#(Self.geminiQuestions)}"#
        }
    }

    private static let systemOneQuestions =
        #"{"0":{"instructions":"Is this urgent?","type":"noul"},"#
        + #""1":{"criteria":{"false":"The customer asks for anything else.","#
        + #""true":"The customer asks for money back."},"instructions":"Is this a refund request?","type":"noul"},"#
        + #""2":{"criteria":{"billing":"payments, refunds","technical":null},"#
        + #""instructions":"Which team?","type":"choice"},"#
        + #""3":{"criteria":["Calm","Frustrated","Very angry"],"instructions":"How angry?","type":"score"}}"#

    private static let geminiQuestions =
        #"{"0":{"instructions":"Is this urgent?","type":"noul"},"#
        + #""1":{"criteria":{"false_description":"The customer asks for anything else.","#
        + #""true_description":"The customer asks for money back."},"#
        + #""instructions":"Is this a refund request?","type":"noul"},"#
        + #""2":{"criteria":{"billing":"payments, refunds","technical":""},"#
        + #""instructions":"Which team?","type":"choice"},"#
        + #""3":{"criteria":["Calm","Frustrated","Very angry"],"instructions":"How angry?","type":"score"}}"#
}

/// Checks that the request bodies of remote backends are the bytes that version 0.11 sends.
///
/// The expected bodies were recorded from `main` before questions had payloads and identifiers.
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
        #expect(try await backend.requestBody(for: Self.questions) == backend.expectedBody)
    }

    @Test(arguments: WireBackend.allCases)
    func identifiersDoNotReachTheServer(backend: WireBackend) async throws {
        #expect(try await backend.requestBody(for: Self.identifiedQuestions) == backend.expectedBody)
    }

    @Test(arguments: WireBackend.allCases)
    func levelDescriptionsAreSentWithTheirLabels(backend: WireBackend) async throws {
        let question = Question.score(
            instructions: "How angry?",
            levels: [ScoreLevel("Calm"), ScoreLevel("Angry", description: "The customer threatens to leave.")]
        )
        let body = try await backend.requestBody(for: [question])
        #expect(body.contains(#""criteria":["Calm","Angry: The customer threatens to leave."]"#))
    }
}
