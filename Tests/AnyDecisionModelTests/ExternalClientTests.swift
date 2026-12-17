import Testing

import AnyDecisionModel

/// A backend written as another module would write it, with the public API only.
///
/// It answers every question with the public initializers,
/// lists choice outcomes in reverse order,
/// and leaves score levels out,
/// because the session orders the outcomes and fills in the levels.
private struct ExternalDecisionModel: DecisionModel {
    var modelID: String { "external" }

    var capabilities: DecisionCapabilities { DecisionCapabilities() }

    func makeExecutor() -> any DecisionModelExecutor {
        Executor()
    }

    struct Executor: DecisionModelExecutor {
        func decide(_ request: DecisionRequest) async throws -> DecisionSession.Response {
            let answers: [Answer] = try request.questions.enumerated().map { index, question in
                switch question {
                case .binary:
                    return .binary(Binary(probability: 0.92, confidence: 0.6))
                case .choice(let question):
                    let share = 1 / Double(question.options.count)
                    return .choice(
                        Choice(
                            value: question.options[0].name,
                            distribution: question.options.reversed().map {
                                Choice.Outcome(option: $0.name, probability: share)
                            },
                            confidence: 0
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
                    throw DecisionError.unsupportedQuestion(index: index, reason: "Unknown question kind.")
                }
            }
            return DecisionSession.Response(modelID: "external", decisions: answers.map { .init(.success($0)) })
        }
    }
}

/// Checks that a client in another module can build every question and answer
/// and match every case, with `@unknown default` for kinds that later versions add.
///
/// This file uses a plain import, so it sees only the public API.
/// The test target is in the same package as the library,
/// so the compiler does not require `@unknown default` here,
/// and these tests would compile without `@nonexhaustive`.
/// They check that the public API is enough to write such a client,
/// not that the compiler requires the default case;
/// only a client in another package that builds with Swift 6.4 or later must write it.
@Suite("External client")
struct ExternalClientTests {
    /// Every question kind, built from its payload.
    let questions: [Question] = [
        .binary(
            BinaryQuestion(
                instructions: "Is this urgent?",
                criteria: BinaryCriteria(whenTrue: "It blocks work.", whenFalse: "It can wait."),
                id: "urgent"
            )
        ),
        .choice(
            ChoiceQuestion(
                instructions: "Which team?",
                options: [ChoiceOption("billing", description: "payments"), ChoiceOption("technical")],
                id: "team"
            )
        ),
        .score(
            ScoreQuestion(
                instructions: "How angry?",
                levels: [ScoreLevel("Calm"), ScoreLevel("Angry", description: "The customer threatens to leave.")],
                id: "anger"
            )
        ),
    ]

    /// Returns a description of a question, as a client's `switch` would.
    func describe(_ question: Question) -> String {
        switch question {
        case .binary(let binary):
            "binary \(binary.id ?? "-"): \(binary.instructions) \(binary.criteria?.whenTrue ?? "")"
        case .choice(let choice):
            "choice \(choice.id ?? "-"): \(choice.instructions) \(choice.options.map(\.name))"
        case .score(let score):
            "score \(score.id ?? "-"): \(score.instructions) \(score.levels.map(\.label))"
        @unknown default:
            "unknown"
        }
    }

    /// Returns a description of an answer, as a client's `switch` would.
    func describe(_ answer: Answer) -> String {
        switch answer {
        case .binary(let binary):
            "binary \(binary.probability) \(binary.confidence.map { "\($0)" } ?? "-")"
        case .choice(let choice):
            "choice \(choice.value) \(choice.distribution.map(\.option)) \(choice.confidence)"
        case .score(let score):
            "score \(score.value) \(score.levels.map(\.label)) \(score.confidence)"
        @unknown default:
            "unknown"
        }
    }

    @Test func clientMatchesEveryQuestion() {
        #expect(
            questions.map(describe) == [
                "binary urgent: Is this urgent? It blocks work.",
                #"choice team: Which team? ["billing", "technical"]"#,
                #"score anger: How angry? ["Calm", "Angry"]"#,
            ]
        )
        #expect(questions.map(\.id) == ["urgent", "team", "anger"])
        #expect(questions.map(\.kind) == [.binary, .choice, .score])
    }

    @Test func clientBuildsEveryAnswer() {
        let answers: [Answer] = [
            .binary(Binary(probability: 0.92)),
            .choice(
                Choice(
                    value: "billing",
                    distribution: [
                        Choice.Outcome(option: "billing", probability: 0.8),
                        Choice.Outcome(option: "technical", probability: 0.2),
                    ],
                    confidence: 0.5
                )
            ),
            .score(Score(value: 0.2, probabilities: [0.8, 0.2], confidence: 0.4, levels: ["Calm", "Angry"])),
        ]
        #expect(
            answers.map(describe) == [
                "binary 0.92 -",
                #"choice billing ["billing", "technical"] 0.5"#,
                #"score 0.2 ["Calm", "Angry"] 0.4"#,
            ]
        )
    }

    @Test func sessionCompletesAnswersFromAnExternalBackend() async throws {
        let session = DecisionSession(model: ExternalDecisionModel(), state: "The checkout is down.")
        let response = try await session.decide(questions)

        #expect(
            try response.answers().map(describe) == [
                "binary 0.92 0.6",
                #"choice billing ["billing", "technical"] 0.0"#,
                #"score 1.0 ["Calm", "Angry"] 1.0"#,
            ]
        )
        guard case .score(let score) = try response.answers()[2] else {
            Issue.record("Expected a score answer.")
            return
        }
        #expect(score.levels[1].description == "The customer threatens to leave.")
        #expect(score.mostLikelyLevelIndex == 1)
    }

    @Test func typedResultsUseThePublicInitializers() {
        let refund = Choice(
            value: true,
            distribution: [.init(option: true, probability: 0.7), .init(option: false, probability: 0.3)],
            confidence: 0.12
        )
        #expect(refund.probability(of: false) == 0.3)
        #expect(Binary(probability: 0.5).confidence == nil)
        #expect(Score(value: 1, probabilities: [0, 1], confidence: 1).levels.isEmpty)
    }
}
