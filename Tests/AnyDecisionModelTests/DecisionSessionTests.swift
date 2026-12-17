import Foundation
import Testing

@testable import AnyDecisionModel

/// A model that answers from fixed log-masses and records what it receives.
struct FixedDecisionModel: DecisionModel {
    var logMasses: @Sendable (Question) -> [Double]
    var capabilities = DecisionCapabilities(maximumChoiceOptions: 3, maximumScoreLevels: 3)
    let calls = LockedState<[[Question]]>([])
    let prewarmed = LockedState<[DecisionState]>([])

    var modelID: String { "fixed" }

    func makeExecutor() -> any DecisionModelExecutor {
        Executor(model: self)
    }

    struct Executor: DecisionModelExecutor {
        let model: FixedDecisionModel

        func prewarm(for state: DecisionState) async throws {
            model.prewarmed.withLock { $0.append(state) }
        }

        func decide(_ request: DecisionRequest) async throws -> DecisionSession.Response {
            let questions = request.questions
            model.calls.withLock { $0.append(questions) }
            let answers = questions.map { question in
                let binary = if case .binary = question { true } else { false }
                let p = Calibration.identity.probabilities(logMasses: model.logMasses(question), binary: binary)
                return TokenScoring.answer(for: question, probabilities: p)
            }
            return DecisionSession.Response(modelID: "fixed", decisions: answers.map { .init(.success($0)) })
        }
    }
}

enum Department: String, Choosable {
    case billing, technical, sales

    var optionDescription: String? {
        switch self {
        case .billing: "payments, charges, refunds, invoices"
        case .technical: "bugs, outages, errors, login problems"
        case .sales: "pricing questions, upgrades, new purchases"
        }
    }
}

@Suite("DecisionSession")
struct DecisionSessionTests {
    let model = FixedDecisionModel { question in
        switch question {
        case .binary: [log(0.8), log(0.2)]
        case .choice(let question): question.options.indices.map { $0 == 0 ? 0 : -3 }
        case .score(let question): question.levels.indices.map { $0 == question.levels.count - 1 ? 0 : -2 }
        }
    }

    @Test func probabilityReturnsDouble() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let p = try await session.probability(of: "Urgent?")
        #expect(abs(p - 0.8) < 1e-12)
    }

    @Test func enumChoiceMapsCasesInOrder() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let team = try await session.choice("Which team?", from: Department.self)
        #expect(team.value == .billing)
        #expect(team.distribution.map(\.option) == [.billing, .technical, .sales])
        #expect(team.confidence > 0 && team.confidence < 1)

        let sent = try #require(model.calls.withLock { $0.first?.first })
        guard case .choice(let question) = sent else {
            Issue.record("Expected a choice question.")
            return
        }
        #expect(question.options.first == ChoiceOption("billing", description: "payments, charges, refunds, invoices"))
    }

    @Test func runtimeChoice() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let result = try await session.choice("Which?", from: [ChoiceOption("x"), ChoiceOption("y")])
        #expect(result.value == "x")
        #expect(abs(result.probability(of: "x") + result.probability(of: "y") - 1) < 1e-12)
    }

    @Test func runtimeChoiceWithValues() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let refund = try await session.choice(
            "Refund?",
            from: [(value: true, option: ChoiceOption("refund")), (value: false, option: ChoiceOption("decline"))]
        )
        #expect(refund.value == true)
        #expect(refund.distribution.map(\.option) == [true, false])
        #expect(abs(refund.probability(of: true) + refund.probability(of: false) - 1) < 1e-12)

        let sent = try #require(model.calls.withLock { $0.last?.first })
        #expect(sent == .choice(instructions: "Refund?", options: [ChoiceOption("refund"), ChoiceOption("decline")]))
    }

    @Test func runtimeChoiceRejectsEqualValues() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        await expectDecisionError(
            DecisionError.invalidQuestion(
                index: 0,
                reason: "The option \"no\" has the same value as an earlier option."
            )
        ) {
            try await session.choice(
                "Refund?",
                from: [
                    (value: true, option: ChoiceOption("yes")),
                    (value: false, option: ChoiceOption("nope")),
                    (value: false, option: ChoiceOption("no")),
                ]
            )
        }
        #expect(model.calls.withLock { $0.isEmpty })
    }

    @Test func binaryReportsLocalConfidence() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let urgent = try await session.binary("Urgent?")
        #expect(abs(urgent.probability - 0.8) < 1e-12)
        // 1 - H(0.8, 0.2) / log 2
        let expected = 1 + (0.8 * log(0.8) + 0.2 * log(0.2)) / log(2)
        #expect(abs((urgent.confidence ?? .nan) - expected) < 1e-12)
    }

    @Test func rejectsDuplicateIdentifiers() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        await expectDecisionError(
            DecisionError.invalidQuestion(index: 2, reason: "The identifier \"a\" occurs more than once.")
        ) {
            try await session.decide([
                .binary(instructions: "A?", id: "a"),
                .binary(instructions: "B?"),
                .score(instructions: "C?", levels: ["low", "high"], id: "a"),
            ])
        }
        #expect(model.calls.withLock { $0.isEmpty })

        // Questions without identifiers never conflict.
        let response = try await session.decide([.binary(instructions: "A?"), .binary(instructions: "A?")])
        #expect(try response.answers().count == 2)
    }

    /// A question without an identifier has its position as its identifier,
    /// so an explicit identifier that equals another question's position conflicts with it.
    @Test(arguments: [
        ([nil, "0"] as [String?], "0"),
        (["1", nil] as [String?], "1"),
    ])
    func rejectsIdentifiersThatEqualAPosition(ids: [String?], conflict: String) async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let questions = ids.map { Question.binary(instructions: "Urgent?", id: $0) }
        await expectDecisionError(
            DecisionError.invalidQuestion(index: 1, reason: "The identifier \"\(conflict)\" occurs more than once.")
        ) {
            try await session.decide(questions)
        }
        #expect(model.calls.withLock { $0.isEmpty })
    }

    @Test func scoreWithDescribedLevels() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let levels: [ScoreLevel] = ["Calm", ScoreLevel("Angry", description: "Threatens to leave.")]
        let anger = try await session.score("How frustrated?", levels: levels)
        #expect(anger.levels == levels)
        #expect(anger.mostLikelyLevelIndex == 1)
    }

    @Test func sessionOrdersChoiceOutcomesAsTheOptions() throws {
        let question = Question.choice(instructions: "Which?", options: [ChoiceOption("x"), ChoiceOption("y")])
        let answer = Answer.choice(Choice("y", ["y": 0.6, "x": 0.4], confidence: 0.1))
        try answer.validate(for: question, index: 0)
        #expect(answer.completed(for: question) == .choice(Choice("y", ["x": 0.4, "y": 0.6], confidence: 0.1)))
    }

    @Test func rejectsDuplicateChoiceOutcomes() {
        let question = Question.choice(instructions: "Which?", options: [ChoiceOption("x"), ChoiceOption("y")])
        let answer = Answer.choice(Choice("x", ["x": 0.5, "x": 0.25, "y": 0.25], confidence: 0.1))
        // The session completes an answer after it validates the answer,
        // and completion keeps a malformed distribution as it is.
        #expect(answer.completed(for: question) == answer)
        expectDecisionError(
            DecisionError.invalidResponse(
                "Question at index 0: The probabilities do not match the options.",
                questionIndex: 0
            )
        ) {
            try answer.validate(for: question, index: 0)
        }
    }

    @Test func scoreKeepsLevelsAndDistribution() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let anger = try await session.score("How frustrated?", levels: ["Calm", "Frustrated", "Very angry"])
        #expect(anger.levels == ["Calm", "Frustrated", "Very angry"])
        #expect(anger.mostLikelyLevelIndex == 2)
        #expect(anger.value > 1.5)
    }

    @Test func batchAnswersFollowQuestionOrder() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let questions: [Question] = [
            .score(instructions: "How frustrated?", levels: ["Calm", "Frustrated", "Very angry"]),
            .binary(instructions: "Urgent?"),
            .choice(instructions: "Which?", options: [ChoiceOption("x"), ChoiceOption("y")]),
        ]
        let response = try await session.decide(questions)
        #expect(model.calls.withLock { $0 } == [questions])
        #expect(try response.answers().count == 3)
        guard case .score = try response.answers()[0],
            case .binary(let binary) = try response.answers()[1],
            case .choice(let choice) = try response.answers()[2]
        else {
            Issue.record("Expected score, binary, and choice answers, in that order.")
            return
        }
        #expect(abs(binary.probability - 0.8) < 1e-12)
        #expect(choice.value == "x")
    }

    @Test func singleQuestionReturnsAnswer() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let answer = try await session.decide(.binary(instructions: "Urgent?"))
        guard case .binary(let binary) = answer else {
            Issue.record("Expected a binary answer.")
            return
        }
        #expect(abs(binary.probability - 0.8) < 1e-12)
    }

    @Test func prewarmUsesSessionState() async throws {
        let session = DecisionSession(model: model, state: .json(["id": 7]))
        try await session.prewarm()
        #expect(model.prewarmed.withLock { $0 } == [.json(["id": 7])])
    }

    @Test func rejectsInvalidQuestionsBeforeCallingModel() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.choice(instructions: "x", options: []))
        }
        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.choice(instructions: "x", options: [ChoiceOption("a"), ChoiceOption("a")]))
        }
        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.score(instructions: "x", levels: ["only"]))
        }
        await #expect(throws: DecisionError.self) {
            _ = try await session.decide(.binary(instructions: "  "))
        }
        #expect(model.calls.withLock { $0.isEmpty })
    }

    @Test("A choice with fewer than two options is rejected before the model runs", arguments: [0, 1])
    func rejectsChoiceWithFewerThanTwoOptions(count: Int) async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let choiceOptions = ["a", "b"].prefix(count).map { ChoiceOption($0) }

        let reason = "A choice needs at least two options, not \(count)."

        // The error names the position of the question in its batch.
        do {
            _ = try await session.decide([
                .binary(instructions: "x"),
                .choice(instructions: "x", options: choiceOptions),
            ])
            Issue.record("Expected an error.")
        } catch let error as DecisionError {
            #expect(error.kind == .invalidQuestion)
            #expect(error.questionIndex == 1)
            #expect(error.message == "Invalid question at index 1: \(reason)")
        }
        await expectDecisionError(.invalidQuestion(index: 0, reason: reason)) {
            _ = try await session.choice("x", from: choiceOptions)
        }
        expectDecisionError(.invalidQuestion(index: 0, reason: reason)) {
            try Question.choice(instructions: "x", options: choiceOptions).validate(index: 0)
        }
        #expect(model.calls.withLock { $0.isEmpty })
    }

    /// An enumeration with one case.
    enum Only: String, Choosable {
        case only
    }

    @Test func rejectsChoosableWithOneCase() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        await expectDecisionError(
            .invalidQuestion(index: 0, reason: "A choice needs at least two options, not 1.")
        ) {
            _ = try await session.choice("x", from: Only.self)
        }
        #expect(model.calls.withLock { $0.isEmpty })
    }

    @Test func acceptsChoiceWithTwoOptions() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let choice = try await session.choice("x", from: [ChoiceOption("a"), ChoiceOption("b")])
        #expect(choice.value == "a")
        #expect(model.calls.withLock { $0.count } == 1)
    }

    @Test func rejectsQuestionsBeyondCapabilities() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let options = ["a", "b", "c", "d"].map { ChoiceOption($0) }
        await expectDecisionError(
            DecisionError.unsupportedQuestion(
                index: 1,
                reason: "The model supports at most 3 choice options, not 4."
            )
        ) {
            _ = try await session.decide([
                .binary(instructions: "x"),
                .choice(instructions: "x", options: options),
            ])
        }
        #expect(model.calls.withLock { $0.isEmpty })
    }

    @Test func emptyBatchReturnsEmptyResponse() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let response = try await session.decide([])
        #expect(try response.answers().isEmpty)
        #expect(response.modelID == "fixed")
    }

    @Test func cancelledTaskDoesNotCallModel() async throws {
        let session = DecisionSession(model: model, state: "ticket")
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await session.probability(of: "Urgent?")
        }
        await #expect(throws: CancellationError.self) { _ = try await task.value }
        #expect(model.calls.withLock { $0.isEmpty })
    }
}

/// Tests of the session's checks of a response,
/// which apply the last rows of the validation table in the 1.0 design:
/// a wrong number of decisions fails the request,
/// and an answer of the wrong kind or with values out of range fails only its decision.
@Suite("Response validation")
struct ResponseValidationTests {
    let questions: [Question] = [
        .binary(instructions: "Odd?"),
        .choice(instructions: "Team?", options: [ChoiceOption("billing"), ChoiceOption("sales")]),
        .score(instructions: "Anger?", levels: ["low", "high"]),
    ]

    func response(_ answers: [Answer]) -> DecisionSession.Response {
        DecisionSession.Response(modelID: "m", decisions: answers.map { .init(.success($0)) })
    }

    /// Completes a response for the questions and returns its decisions.
    func decisions(_ answers: [Answer]) throws -> [DecisionSession.Decision] {
        var response = response(answers)
        try response.complete(for: questions)
        return response.decisions
    }

    /// Returns the error of each failed decision, keyed by the question's position.
    func failures(_ answers: [Answer]) throws -> [Int: DecisionError] {
        var failures: [Int: DecisionError] = [:]
        for (index, decision) in try decisions(answers).enumerated() {
            if case .failure(let error) = decision.result {
                failures[index] = error
            }
        }
        return failures
    }

    var validAnswers: [Answer] {
        [
            .binary(Binary(probability: 0.9)),
            .choice(Choice("billing", ["billing": 0.7, "sales": 0.3], confidence: 0.1)),
            .score(Score(value: 0.4, probabilities: [0.6, 0.4], confidence: 0.03)),
        ]
    }

    @Test func acceptsValidResponse() throws {
        let decisions = try decisions(validAnswers)
        #expect(decisions.map(\.id) == ["0", "1", "2"])
        #expect(try decisions.map { try $0.answer }.count == 3)
    }

    @Test func rejectsMissingDecision() {
        var answers = validAnswers
        answers.removeLast()
        expectDecisionError(DecisionError.invalidResponse("Expected 3 decisions, got 2.")) {
            try decisions(answers)
        }
    }

    @Test func rejectsExtraDecision() {
        expectDecisionError(DecisionError.invalidResponse("Expected 3 decisions, got 4.")) {
            try decisions(validAnswers + [validAnswers[0]])
        }
    }

    @Test func wrongAnswerKindFailsOnlyItsDecision() throws {
        var answers = validAnswers
        answers[0] = answers[2]
        let failures = try failures(answers)
        #expect(Array(failures.keys) == [0])
        #expect(
            failures[0].map {
                isDecisionError(
                    $0,
                    like: .invalidResponse("Question at index 0: Expected a binary answer.", questionIndex: 0)
                )
            } == true
        )
    }

    @Test func reportsTheIndexOfALaterQuestion() throws {
        var answers = validAnswers
        answers[2] = answers[0]
        let failures = try failures(answers)
        #expect(Array(failures.keys) == [2])
        #expect(
            failures[2].map {
                isDecisionError(
                    $0,
                    like: .invalidResponse("Question at index 2: Expected a score answer.", questionIndex: 2)
                )
            } == true
        )
    }

    @Test(arguments: [
        (1, Answer.choice(Choice("legal", ["billing": 0.7, "sales": 0.3], confidence: 0))),
        (1, .choice(Choice("billing", ["billing": 1], confidence: 1))),
        (2, .score(Score(value: 0.5, probabilities: [0.6, 0.6], confidence: 0))),
        (0, .binary(Binary(probability: 1.5))),
        (0, .binary(Binary(probability: 0.5, confidence: 1.5))),
        (2, .score(Score(value: 1, probabilities: [0.2, 0.3, 0.5], confidence: 0))),
        (2, .score(Score(value: 3, probabilities: [0.5, 0.5], confidence: 0))),
    ])
    func valueOutOfRangeOrMismatchedOptionsFailsOnlyItsDecision(index: Int, answer: Answer) throws {
        var answers = validAnswers
        answers[index] = answer
        let failures = try failures(answers)
        #expect(Array(failures.keys) == [index])
        #expect(failures[index]?.kind == .invalidResponse)
        #expect(failures[index]?.questionIndex == index)
    }

    @Test func completesOnlyTheAnswersThatPass() throws {
        var answers = validAnswers
        answers[0] = .binary(Binary(probability: 2))
        answers[1] = .choice(Choice("sales", ["sales": 0.3, "billing": 0.7], confidence: 0.1))
        let decisions = try decisions(answers)
        #expect(
            try decisions[1].answer
                == .choice(Choice("sales", ["billing": 0.7, "sales": 0.3], confidence: 0.1))
        )
        guard case .score(let score) = try decisions[2].answer else {
            Issue.record("Expected a score answer.")
            return
        }
        #expect(score.levels == ["low", "high"])
    }

    @Test func setsTheQuestionIndexOfABackendError() throws {
        var response = response(validAnswers)
        response.decisions[1] = DecisionSession.Decision(.failure(.refusal(message: "No.")))
        try response.complete(for: questions)
        guard case .failure(let error) = response.decisions[1].result else {
            Issue.record("Expected a failed decision.")
            return
        }
        #expect(error.kind == .refusal)
        #expect(error.questionIndex == 1)
        #expect(error.message == "The model refused to answer: No.")
    }
}
