import Foundation
import Testing

// This file imports the module without `@testable`,
// so it compiles only against the public API, as a client does.
import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// Checks the default arguments of public declarations,
/// and that calls with literals select the intended overload.
@Suite("Public API")
struct PublicAPITests {
    @Test func questionFactoriesHaveNoIdentifierByDefault() {
        let questions: [Question] = [
            .binary(instructions: "A?"),
            .binary(instructions: "A?", criteria: BinaryCriteria(whenTrue: "yes", whenFalse: "no")),
            .choice(instructions: "B?", options: [ChoiceOption("x"), ChoiceOption("y")]),
            .score(instructions: "C?", levels: ["low", "high"]),
        ]
        #expect(questions.allSatisfy { $0.id == nil })
        #expect(Question.binary(instructions: "A?", id: "a").id == "a")
        #expect(Question.choice(instructions: "B?", options: [], id: "b").id == "b")
        #expect(Question.score(instructions: "C?", levels: ["low"], id: "c").id == "c")
    }

    /// An array of string literals, an empty array literal,
    /// and a reference without a type annotation select the `[String]` levels,
    /// and an array that mixes literals and levels with descriptions selects the `ScoreLevel` levels.
    @Test func scoreLevelLiteralsSelectAnOverload() async throws {
        let session = DecisionSession(model: ThresholdDecisionModel(), state: "ticket")
        let labels: [String] = ["low", "high"]

        let scoreByName = session.score(_:levels:options:)
        let questionByName = Question.score(instructions:levels:id:)
        let typedScore: (String, [String], DecisionOptions?) async throws -> Score = scoreByName
        let typedQuestion: (String, [String], String?) -> Question = questionByName
        #expect(try await typedScore("A?", labels, nil).levels == ["low", "high"])
        #expect(typedQuestion("B?", labels, "b").id == "b")

        await #expect(throws: DecisionError.self) {
            try await session.score("C?", levels: [])
        }
        #expect(Question.score(instructions: "D?", levels: []).kind == .score)

        let described = try await session.score("E?", levels: ["low", ScoreLevel("high", description: "Now.")])
        #expect(described.levels[1].description == "Now.")
        guard
            case .score(let question) = Question.score(
                instructions: "F?",
                levels: ["low", ScoreLevel("high", description: "Now.")]
            )
        else {
            Issue.record("Expected a score question.")
            return
        }
        #expect(question.levels.map(\.label) == ["low", "high"])
    }

    /// A slice of levels converts to an array with a named type,
    /// as the README's migration notes describe.
    @Test func scoreLevelSliceConvertsWithANamedArray() async throws {
        let session = DecisionSession(model: ThresholdDecisionModel(), state: "ticket")
        let levels = [ScoreLevel("low"), ScoreLevel("medium", description: "Soon."), ScoreLevel("high")]
        let slice = levels[1...]

        let score = try await session.score("A?", levels: Array(slice))
        #expect(score.levels == Array(slice))
        #expect(Question.score(instructions: "B?", levels: Array(slice)).kind == .score)
    }

    /// An empty array literal selects the `[ChoiceOption]` options,
    /// not the pairs of values and options.
    @Test func emptyChoiceLiteralSelectsChoiceOptions() async throws {
        let session = DecisionSession(model: ThresholdDecisionModel(), state: "ticket")
        await #expect(throws: DecisionError.self) {
            let choice: Choice<String> = try await session.choice("A?", from: [])
            Issue.record("Expected an error, got \(choice.value).")
        }
        let refund = try await session.choice(
            "B?",
            from: [(value: true, option: ChoiceOption("refund")), (value: false, option: ChoiceOption("decline"))]
        )
        #expect(refund.value == true)
    }

    @Test func usageCountsAreNilByDefault() {
        #expect(DecisionSession.Usage().inputTokenCount == nil)
        #expect(DecisionSession.Usage().outputTokenCount == nil)
        #expect(DecisionSession.Usage().cachedInputTokenCount == nil)
        #expect(DecisionSession.Usage().inputTokenCountsByModality.isEmpty)

        let usage = DecisionSession.Usage(
            inputTokenCount: 10,
            outputTokenCount: 0,
            cachedInputTokenCount: 8,
            inputTokenCountsByModality: ["text": 10]
        )
        #expect(usage.cachedInputTokenCount == 8)
        #expect(usage.inputTokenCountsByModality == ["text": 10])
        #expect(DecisionSession.Usage(cachedInputTokenCount: 3).inputTokenCount == nil)
    }

    @Test func capabilitiesHaveNoLimitsByDefault() {
        let capabilities = DecisionCapabilities()
        #expect(capabilities.questionKinds == [.binary, .choice, .score])
        #expect(capabilities.maximumQuestions == nil)
        #expect(capabilities.maximumChoiceOptions == nil)
        #expect(capabilities.maximumScoreLevels == nil)
        #expect(capabilities.supportedAttachmentKinds.isEmpty)
        #expect(capabilities.maximumAttachments == nil)
        #expect(capabilities.probabilitySource == .unspecified)
    }

    @Test func systemOneModelSendsNoAttachmentsByDefault() throws {
        let baseURL = URL(string: "https://example.invalid")!
        let model = try SystemOneDecisionModel(baseURL: baseURL, modelID: "m")
        #expect(model.imageEncoding == nil)
        #expect(model.capabilities == DecisionCapabilities())

        let images = try SystemOneDecisionModel(baseURL: baseURL, modelID: "m", imageEncoding: .dataURL)
        #expect(images.imageEncoding == .dataURL)
        #expect(images.capabilities.supportedAttachmentKinds == [.image])
    }

    @Test func geminiCustomOptionsArePublic() {
        var options = DecisionOptions()
        options[custom: GeminiDecisionModel.self] = .init(imageResolution: .ultraHigh, documentResolution: .low)
        let custom = options[custom: GeminiDecisionModel.self]
        #expect(custom?.imageResolution == .ultraHigh)
        #expect(custom?.videoResolution == nil)
        #expect(custom?.documentResolution == .low)
        #expect(
            GeminiDecisionModel.MediaResolution.allCases.map(\.rawValue) == ["low", "medium", "high", "ultra_high"]
        )
    }

    #if MLX
        @Test func mlxModelUsesTheAutomaticFormatByDefault() {
            #expect(MLXDecisionModel(modelID: "model").promptFormat == .automatic)
            #expect(MLXDecisionModel(modelID: "model", prefixCaching: true).promptFormat == .automatic)
            #expect(MLXDecisionModel(modelID: "model", promptFormat: .standard).promptFormat == .standard)
            let model = MLXDecisionModel(modelID: "model", promptFormat: .nemotronDecision())
            #expect(model.promptFormat == .nemotronDecision(layout: nil))
        }
    #endif
}
