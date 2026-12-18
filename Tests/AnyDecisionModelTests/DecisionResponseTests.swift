import Foundation
import HTTPTypes
import Testing

import AnyDecisionModel

/// A model whose executor returns the response that a closure builds for each request.
///
/// This file uses a plain import, so it sees only the public API,
/// as an external backend and its callers do.
private struct ScriptedDecisionModel: DecisionModel {
    var respond: @Sendable (DecisionRequest) throws -> DecisionSession.Response

    var modelID: String { "scripted" }

    var capabilities: DecisionCapabilities { DecisionCapabilities() }

    func makeExecutor() -> any DecisionModelExecutor {
        Executor(respond: respond)
    }

    private struct Executor: DecisionModelExecutor {
        let respond: @Sendable (DecisionRequest) throws -> DecisionSession.Response

        func decide(_ request: DecisionRequest) async throws -> DecisionSession.Response {
            try respond(request)
        }
    }
}

/// Returns a well-formed answer to a question.
private func answer(to question: Question) -> Answer {
    switch question {
    case .binary:
        return .binary(Binary(probability: 0.8))
    case .choice(let question):
        let names = question.options.map(\.name)
        let rest = (1.0 - 0.7) / Double(names.count - 1)
        return .choice(
            Choice(
                value: names[0],
                distribution: names.enumerated().map { .init(option: $1, probability: $0 == 0 ? 0.7 : rest) },
                confidence: 0.2
            )
        )
    case .score(let question):
        let count = question.levels.count
        return .score(
            Score(
                value: Double(count - 1),
                probabilities: (0 ..< count).map { $0 == count - 1 ? 1 : 0 },
                confidence: 1
            )
        )
    @unknown default:
        fatalError("Unknown question kind.")
    }
}

/// A model that refuses every question whose instructions contain "refuse"
/// and answers the others.
private let refusingModel = ScriptedDecisionModel { request in
    DecisionSession.Response(
        modelID: "scripted",
        decisions: request.questions.map { question in
            if question.instructions.contains("refuse") {
                return DecisionSession.Decision(.failure(.refusal(reason: "policy", message: "Not this one.")))
            }
            return DecisionSession.Decision(
                .success(answer(to: question)),
                diagnostics: DecisionSession.Diagnostics(evaluatedTokenCount: 7)
            )
        },
        usage: DecisionSession.Usage(inputTokenCount: 30),
        metadata: ["trace": "t-1"]
    )
}

/// Returns whether an error is the refusal of the question at an index.
private func isRefusal(_ error: any Error, at index: Int) -> Bool {
    guard let error = error as? DecisionError else { return false }
    return error.kind == .refusal
        && error.reason == "policy"
        && error.message == "The model refused to answer: Not this one."
        && error.questionIndex == index
}

private enum Tone: String, Choosable {
    case calm, angry
}

@Suite("DecisionSession.Response")
struct DecisionResponseTests {
    @Test func refusalFailsOnlyItsDecision() async throws {
        let session = DecisionSession(model: refusingModel, state: "ticket")
        let response = try await session.decide([
            .binary(instructions: "Urgent?"),
            .binary(instructions: "Please refuse?"),
            .score(instructions: "Anger?", levels: ["low", "high"]),
        ])

        #expect(response.modelID == "scripted")
        #expect(response.decisions.count == 3)
        #expect(try response.decisions[0].answer == .binary(Binary(probability: 0.8)))
        #expect(throws: DecisionError.self) { try response.decisions[1].answer }
        guard case .failure(let error) = response.decisions[1].result else {
            Issue.record("Expected a failed decision.")
            return
        }
        #expect(isRefusal(error, at: 1))
        #expect(response.decisions[1].diagnostics == nil)
        #expect(response.decisions[2].diagnostics == DecisionSession.Diagnostics(evaluatedTokenCount: 7))
        #expect(response.usage == DecisionSession.Usage(inputTokenCount: 30))
        #expect(response.metadata == ["trace": "t-1"])
    }

    @Test func answersThrowsTheFirstFailure() async throws {
        let session = DecisionSession(model: refusingModel, state: "ticket")
        let response = try await session.decide([
            .binary(instructions: "Urgent?"),
            .binary(instructions: "Please refuse?"),
            .binary(instructions: "Please refuse this too?"),
        ])
        #expect {
            try response.answers()
        } throws: { error in
            isRefusal(error, at: 1)
        }

        let answered = try await session.decide([.binary(instructions: "Urgent?")])
        #expect(try answered.answers() == [.binary(Binary(probability: 0.8))])
    }

    @Test func subscriptFindsDecisionsByIdentifier() async throws {
        let session = DecisionSession(model: refusingModel, state: "ticket")
        let response = try await session.decide([
            .binary(instructions: "Urgent?", id: "urgent"),
            .binary(instructions: "Please refuse?"),
            .choice(instructions: "Team?", options: [ChoiceOption("billing"), ChoiceOption("sales")], id: "team"),
        ])

        #expect(response.decisions.map(\.id) == ["urgent", "1", "team"])
        #expect(try response[id: "urgent"]?.answer == .binary(Binary(probability: 0.8)))
        guard case .choice(let choice) = try response[id: "team"]?.answer else {
            Issue.record("Expected a choice answer.")
            return
        }
        #expect(choice.value == "billing")
        #expect(throws: DecisionError.self) { try response[id: "1"]?.answer }
        #expect(response[id: "0"] == nil)
        #expect(response[id: "2"] == nil)
        #expect(response[id: "missing"] == nil)
    }

    @Test func decisionCreatedByABackendHasNoIdentifierUntilTheSessionSetsIt() {
        let decision = DecisionSession.Decision(.success(.binary(Binary(probability: 0.5))))
        #expect(decision.id == "")
        #expect(decision.diagnostics == nil)
    }

    // MARK: Equality

    private struct Cause: Error {
        var detail: String
    }

    /// Returns a failed decision with an error that has every field set.
    private func failed(
        kind: DecisionError.Kind = .httpError,
        message: String = "Failed.",
        questionIndex: Int? = 1,
        reason: String? = "safety",
        status: HTTPResponse.Status = .badGateway,
        body: String = "busy",
        cause: String = "first"
    ) -> DecisionSession.Decision {
        DecisionSession.Decision(
            .failure(
                DecisionError(
                    kind: kind,
                    message: message,
                    questionIndex: questionIndex,
                    reason: reason,
                    response: HTTPResponse(status: status),
                    body: Data(body.utf8),
                    underlyingError: Cause(detail: cause)
                )
            )
        )
    }

    @Test func decisionsThatDifferOnlyInTheUnderlyingErrorAreEqual() {
        let first = failed(cause: "first")
        let second = failed(cause: "second")
        #expect(first == second)
        #expect(first.hashValue == second.hashValue)
        #expect(Set([first, second]).count == 1)
    }

    @Test func decisionsWithDifferentErrorFieldsAreNotEqual() {
        let original = failed()
        let changed = [
            failed(kind: .refusal),
            failed(message: "Failed again."),
            failed(questionIndex: 2),
            failed(questionIndex: nil),
            failed(reason: "policy"),
            failed(reason: nil),
            failed(status: .serviceUnavailable),
            failed(body: "down"),
        ]
        for decision in changed {
            #expect(decision != original)
        }
        #expect(Set(changed + [original]).count == changed.count + 1)
    }

    /// Returns a failed decision whose error has an HTTP response with the given header fields.
    private func failed(headers: [HTTPField]) -> DecisionSession.Decision {
        DecisionSession.Decision(
            .failure(
                DecisionError(
                    kind: .httpError,
                    message: "Failed.",
                    response: HTTPResponse(status: .badGateway, headerFields: HTTPFields(headers))
                )
            )
        )
    }

    /// Returns a response with one decision.
    private func response(_ decision: DecisionSession.Decision) -> DecisionSession.Response {
        DecisionSession.Response(modelID: "m", decisions: [decision])
    }

    /// Three decisions whose errors differ only in the order of two headers
    /// and in the indexing strategy of `Content-Type`.
    ///
    /// With swift-http-types 1.8.0, `HTTPResponse` finds A equal to B and B equal to C,
    /// but not A equal to C, and gives A and B different hashes.
    private var headerVariants: (a: DecisionSession.Decision, b: DecisionSession.Decision, c: DecisionSession.Decision)
    {
        let contentType = HTTPField(name: .contentType, value: "text/plain")
        var avoidedContentType = contentType
        avoidedContentType.indexingStrategy = .avoid
        let contentLength = HTTPField(name: .contentLength, value: "3")
        return (
            failed(headers: [contentType, contentLength]),
            failed(headers: [avoidedContentType, contentLength]),
            failed(headers: [contentLength, avoidedContentType])
        )
    }

    @Test func headerOrderAndIndexingStrategyDoNotChangeDecisionEquality() {
        let (a, b, c) = headerVariants
        #expect(a == b)
        #expect(b == c)
        #expect(a == c)
        #expect(a.hashValue == b.hashValue)
        #expect(b.hashValue == c.hashValue)
        #expect(Set([a, b, c]).count == 1)
    }

    @Test func headerOrderAndIndexingStrategyDoNotChangeResponseEquality() {
        let (a, b, c) = headerVariants
        let (ra, rb, rc) = (response(a), response(b), response(c))
        #expect(ra == rb)
        #expect(rb == rc)
        #expect(ra == rc)
        #expect(ra.hashValue == rb.hashValue)
        #expect(rb.hashValue == rc.hashValue)
        #expect(Set([ra, rb, rc]).count == 1)
    }

    @Test func reorderedHeadersAloneGiveEqualValues() {
        let contentType = HTTPField(name: .contentType, value: "text/plain")
        let contentLength = HTTPField(name: .contentLength, value: "3")
        let first = failed(headers: [contentType, contentLength])
        let second = failed(headers: [contentLength, contentType])
        #expect(first == second)
        #expect(first.hashValue == second.hashValue)
        #expect(response(first) == response(second))
        #expect(response(first).hashValue == response(second).hashValue)
    }

    @Test func headerValuesKeepTheirOrderWithinAName() {
        let first = HTTPField(name: .setCookie, value: "a=1")
        let second = HTTPField(name: .setCookie, value: "b=2")
        #expect(failed(headers: [first, second]) != failed(headers: [second, first]))
        #expect(failed(headers: [first]) != failed(headers: [first, second]))
        #expect(
            failed(headers: [HTTPField(name: .contentType, value: "text/plain")])
                != failed(headers: [HTTPField(name: .contentType, value: "text/html")])
        )
    }

    @Test func decisionsCompareIdentifiersResultsAndDiagnostics() {
        let answer = DecisionSession.Decision(.success(.binary(Binary(probability: 0.5))))
        var other = answer
        #expect(answer == other)
        other.id = "x"
        #expect(answer != other)
        other = answer
        other.diagnostics = DecisionSession.Diagnostics(evaluatedTokenCount: 1)
        #expect(answer != other)
        other = answer
        other.result = .success(.binary(Binary(probability: 0.6)))
        #expect(answer != other)
        #expect(answer != failed())
    }

    @Test func responsesCompareEveryField() async throws {
        let session = DecisionSession(model: refusingModel, state: "ticket")
        let questions: [Question] = [.binary(instructions: "Urgent?"), .binary(instructions: "Please refuse?")]
        let first = try await session.decide(questions)
        let second = try await session.decide(questions)
        #expect(first == second)
        #expect(Set([first, second]).count == 1)

        var changed = second
        changed.metadata = [:]
        #expect(changed != first)
        changed = second
        changed.usage = DecisionSession.Usage()
        #expect(changed != first)
        changed = second
        changed.modelID = "other"
        #expect(changed != first)
        changed = second
        changed.decisions.reverse()
        #expect(changed != first)
    }

    // MARK: Single-question methods

    @Test func singleQuestionMethodsThrowTheQuestionsError() async throws {
        let session = DecisionSession(model: refusingModel, state: "ticket")
        let options = DecisionOptions(cacheKey: "k")

        await #expect {
            try await session.decide(.binary(instructions: "Please refuse?"))
        } throws: { isRefusal($0, at: 0) }
        await #expect {
            try await session.decide(.binary(instructions: "Please refuse?"), options: options)
        } throws: { isRefusal($0, at: 0) }
        await #expect {
            try await session.probability(of: "Please refuse?")
        } throws: { isRefusal($0, at: 0) }
        await #expect {
            try await session.binary("Please refuse?")
        } throws: { isRefusal($0, at: 0) }
        await #expect {
            try await session.choice("Please refuse?", from: Tone.self)
        } throws: { isRefusal($0, at: 0) }
        await #expect {
            try await session.choice("Please refuse?", from: [ChoiceOption("x"), ChoiceOption("y")])
        } throws: { isRefusal($0, at: 0) }
        await #expect {
            try await session.choice(
                "Please refuse?",
                from: [(value: true, option: ChoiceOption("yes")), (value: false, option: ChoiceOption("no"))]
            )
        } throws: { isRefusal($0, at: 0) }
        await #expect {
            try await session.score("Please refuse?", levels: ["low", "high"])
        } throws: { isRefusal($0, at: 0) }
        await #expect {
            try await session.score("Please refuse?", levels: [ScoreLevel("low"), ScoreLevel("high")])
        } throws: { isRefusal($0, at: 0) }
    }

    @Test func singleQuestionMethodsReturnTheAnswer() async throws {
        let session = DecisionSession(model: refusingModel, state: "ticket")
        #expect(try await session.decide(.binary(instructions: "Urgent?")) == .binary(Binary(probability: 0.8)))
        #expect(try await session.probability(of: "Urgent?") == 0.8)
        #expect(try await session.binary("Urgent?") == Binary(probability: 0.8))
        #expect(try await session.choice("Tone?", from: Tone.self).value == .calm)
        #expect(try await session.score("Anger?", levels: ["low", "high"]).levels == ["low", "high"])
    }

    @Test func singleQuestionMethodsThrowAMalformedAnswer() async throws {
        let model = ScriptedDecisionModel { request in
            DecisionSession.Response(
                modelID: "scripted",
                decisions: request.questions.map { _ in .init(.success(.binary(Binary(probability: 1.5)))) }
            )
        }
        let session = DecisionSession(model: model, state: "ticket")
        await #expect {
            try await session.probability(of: "Urgent?")
        } throws: { error in
            let error = error as? DecisionError
            return error?.kind == .invalidResponse && error?.questionIndex == 0
        }
        await #expect {
            try await session.score("Anger?", levels: ["low", "high"])
        } throws: { error in
            let error = error as? DecisionError
            return error?.kind == .invalidResponse
                && error?.message == "Invalid response: Question at index 0: Expected a score answer."
        }
    }

    // MARK: Whole-request failures

    @Test func backendErrorStillThrowsFromTheBatch() async throws {
        let model = ScriptedDecisionModel { _ in
            throw DecisionError.guardrailViolation(reason: "safety", message: nil)
        }
        let session = DecisionSession(model: model, state: "ticket")
        await #expect {
            try await session.decide([.binary(instructions: "A?"), .binary(instructions: "B?")])
        } throws: { error in
            (error as? DecisionError)?.kind == .guardrailViolation
        }
    }

    @Test func wrongNumberOfDecisionsThrowsFromTheBatch() async throws {
        let model = ScriptedDecisionModel { request in
            DecisionSession.Response(
                modelID: "scripted",
                decisions: [.init(.success(answer(to: request.questions[0])))]
            )
        }
        let session = DecisionSession(model: model, state: "ticket")
        await #expect {
            try await session.decide([.binary(instructions: "A?"), .binary(instructions: "B?")])
        } throws: { error in
            let error = error as? DecisionError
            return error?.kind == .invalidResponse
                && error?.message == "Invalid response: Expected 2 decisions, got 1."
                && error?.questionIndex == nil
        }
    }

    @Test func invalidQuestionStillThrowsBeforeTheRequest() async throws {
        let session = DecisionSession(model: refusingModel, state: "ticket")
        await #expect {
            try await session.decide([
                .binary(instructions: "A?"),
                .choice(instructions: "Only one?", options: [ChoiceOption("x")]),
            ])
        } throws: { error in
            let error = error as? DecisionError
            return error?.kind == .invalidQuestion && error?.questionIndex == 1
        }
    }
}
