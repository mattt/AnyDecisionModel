import Testing

import AnyDecisionModel

/// Checks that code written against the version 0.11 `Question` and `DecisionSession` API still compiles
/// where the declarations stay,
/// including references to them as function values,
/// and that the new overloads do not change which declaration a call picks.
///
/// This file uses a plain import, so it sees only the public API.
@Suite("Question source compatibility")
struct QuestionSourceCompatibilityTests {
    @Test func versionZeroElevenSpellingsWorkAsTypedFunctionValues() {
        let binary: (String, BinaryCriteria?) -> Question = Question.binary(instructions:criteria:)
        let choice: (String, [ChoiceOption]) -> Question = Question.choice(instructions:options:)
        let score: (String, [String]) -> Question = Question.score(instructions:levels:)

        #expect(binary("A?", nil) == .binary(BinaryQuestion(instructions: "A?")))
        #expect(
            choice("B?", [ChoiceOption("x"), ChoiceOption("y")])
                == .choice(ChoiceQuestion(instructions: "B?", options: [ChoiceOption("x"), ChoiceOption("y")]))
        )
        #expect(score("C?", ["low", "high"]) == .score(ScoreQuestion(instructions: "C?", levels: ["low", "high"])))
    }

    /// References by full name without a type annotation resolve to the version 0.11 signatures,
    /// because the overloads with `id:` or `[ScoreLevel]` are disfavored.
    @Test func versionZeroElevenSpellingsWorkAsInferredFunctionValues() {
        let binary = Question.binary(instructions:criteria:)
        let choice = Question.choice(instructions:options:)
        let score = Question.score(instructions:levels:)

        let typedBinary: (String, BinaryCriteria?) -> Question = binary
        let typedChoice: (String, [ChoiceOption]) -> Question = choice
        let typedScore: (String, [String]) -> Question = score

        #expect(typedBinary("A?", nil).id == nil)
        #expect(typedChoice("B?", [ChoiceOption("x"), ChoiceOption("y")]).kind == .choice)
        #expect(typedScore("C?", ["low", "high"]).kind == .score)
    }

    @Test func versionZeroElevenCallsBuildTheSameQuestions() {
        let levels = ["low", "high"]
        let questions: [Question] = [
            .binary(instructions: "A?"),
            .binary(instructions: "A?", criteria: BinaryCriteria(whenTrue: "yes", whenFalse: "no")),
            .choice(instructions: "B?", options: [ChoiceOption("x"), ChoiceOption("y")]),
            .score(instructions: "C?", levels: levels),
            .score(instructions: "C?", levels: ["low", "high"]),
        ]
        #expect(questions.allSatisfy { $0.id == nil })
        #expect(questions[3] == questions[4])

        // An array that mixes literals and levels with descriptions selects the `[ScoreLevel]` overload.
        let described = Question.score(instructions: "C?", levels: ["low", ScoreLevel("high", description: "Now.")])
        guard case .score(let question) = described else {
            Issue.record("Expected a score question.")
            return
        }
        #expect(question.levels.map(\.label) == ["low", "high"])
    }

    @Test func versionZeroElevenSessionMethodsWorkAsFunctionValues() async throws {
        let session = DecisionSession(model: ThresholdDecisionModel(), state: "ticket")

        let typedScore: (String, [String]) async throws -> Score = session.score(_:levels:)
        let typedChoice: (String, [ChoiceOption]) async throws -> Choice<String> = session.choice(_:from:)
        let inferredScore = session.score(_:levels:)
        let inferredChoice = session.choice(_:from:)

        #expect(try await typedScore("A?", ["low", "high"]).levels == ["low", "high"])
        #expect(try await typedChoice("B?", [ChoiceOption("x"), ChoiceOption("y")]).value == "x")
        #expect(try await inferredScore("C?", ["low", "high"]).levels.map(\.label) == ["low", "high"])
        #expect(try await inferredChoice("D?", [ChoiceOption("x"), ChoiceOption("y")]).value == "x")
    }

    /// A reference to the overload with `options:` or `id:` and no type annotation
    /// resolves to the `[String]` version,
    /// and an empty literal or a mix of literals and levels is not ambiguous.
    @Test func scoreOverloadsWithOptionsAndIdentifiersResolve() async throws {
        let session = DecisionSession(model: ThresholdDecisionModel(), state: "ticket")
        let options = DecisionOptions(userID: "call")
        let labels: [String] = ["low", "high"]

        let scoreWithOptions = session.score(_:levels:options:)
        let scoreWithID = Question.score(instructions:levels:id:)
        #expect(try await scoreWithOptions("A?", labels, options).levels == ["low", "high"])
        #expect(scoreWithID("B?", labels, "b").id == "b")

        await #expect(throws: DecisionError.self) {
            try await session.score("C?", levels: [], options: options)
        }
        #expect(Question.score(instructions: "D?", levels: [], id: "d").id == "d")

        let described = try await session.score(
            "E?",
            levels: ["low", ScoreLevel("high", description: "Now.")],
            options: options
        )
        #expect(described.levels[1].description == "Now.")
        let question = Question.score(
            instructions: "F?",
            levels: ["low", ScoreLevel("high", description: "Now.")],
            id: "f"
        )
        #expect(question.id == "f")
    }

    /// A bare reference to a factory name selects the case constructor,
    /// so code that keeps a reference to a version 0.11 factory
    /// uses its full name or a function type.
    @Test func versionZeroElevenFactoriesNeedAFullNameOrAType() {
        let byName = Question.binary(instructions:criteria:)
        let byType: (String, BinaryCriteria?) -> Question = Question.binary
        let choiceByType: (String, [ChoiceOption]) -> Question = Question.choice
        let scoreByType: (String, [String]) -> Question = Question.score
        let fromPayload = Question.binary
        let makeAnswer: (Double) -> Answer = { .binary(Binary(probability: $0)) }

        #expect(byName("A?", nil) == byType("A?", nil))
        #expect(fromPayload(BinaryQuestion(instructions: "A?")) == byType("A?", nil))
        #expect(choiceByType("B?", [ChoiceOption("x"), ChoiceOption("y")]).kind == .choice)
        #expect(scoreByType("C?", ["low", "high"]).kind == .score)
        #expect(makeAnswer(0.25) == .binary(Binary(probability: 0.25)))
    }

    @Test func newSignaturesWorkAsFunctionValues() async throws {
        let session = DecisionSession(model: ThresholdDecisionModel(), state: "ticket")

        let binaryWithID: (String, BinaryCriteria?, String?) -> Question = Question.binary(instructions:criteria:id:)
        let scoreWithLevels: (String, [ScoreLevel], String?) -> Question = Question.score(instructions:levels:id:)
        let binary: (String, BinaryCriteria?) async throws -> Binary = session.binary
        let scoreOfLevels: (String, [ScoreLevel]) async throws -> Score = session.score
        let choiceOfValues: (String, [(value: Bool, option: ChoiceOption)]) async throws -> Choice<Bool> =
            session.choice

        #expect(binaryWithID("A?", nil, "a").id == "a")
        #expect(scoreWithLevels("B?", ["low", "high"], nil).id == nil)
        #expect(try await binary("C?", nil).probability == 0.5)
        #expect(try await scoreOfLevels("D?", ["low", "high"]).levels == ["low", "high"])
        let refund = try await choiceOfValues(
            "E?",
            [(value: true, option: ChoiceOption("refund")), (value: false, option: ChoiceOption("decline"))]
        )
        #expect(refund.value == true)
    }
}
