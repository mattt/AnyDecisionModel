import Testing

import AnyDecisionModel

/// Checks that code written against the version 0.11 `DecisionSession.Usage` API still compiles,
/// including references to its initializer as a function value,
/// that calls without `inputTokenCountsByModality:` pick the version 0.11 initializer,
/// and that calls without `cachedInputTokenCount:` pick an initializer without it.
///
/// This file uses a plain import, so it sees only the public API.
@Suite("DecisionSession.Usage source compatibility")
struct UsageSourceCompatibilityTests {
    @Test func versionZeroElevenInitializerWorksAsTypedFunctionValue() {
        let makeUsage: (Int, Int) -> DecisionSession.Usage =
            DecisionSession.Usage.init(inputTokenCount:outputTokenCount:)
        let usage = makeUsage(12, 0)
        #expect(usage.inputTokenCount == 12)
        #expect(usage.outputTokenCount == 0)
        #expect(usage.inputTokenCountsByModality.isEmpty)
    }

    /// References without a type annotation resolve to the version 0.11 initializer,
    /// because the initializer with `inputTokenCountsByModality:` is disfavored.
    @Test func versionZeroElevenInitializerWorksAsInferredFunctionValue() {
        let makeUsage = DecisionSession.Usage.init
        let makeUsageByName = DecisionSession.Usage.init(inputTokenCount:outputTokenCount:)
        let typed: (Int, Int) -> DecisionSession.Usage = makeUsage
        let typedByName: (Int, Int) -> DecisionSession.Usage = makeUsageByName
        #expect(typed(3, 1) == DecisionSession.Usage(inputTokenCount: 3, outputTokenCount: 1))
        #expect(typedByName(3, 1) == DecisionSession.Usage(inputTokenCount: 3, outputTokenCount: 1))
    }

    /// Version 1.0 makes the counts optional,
    /// so a count that the call leaves out is `nil`, not 0.
    @Test func callsWithDefaultsStillCompile() {
        #expect(DecisionSession.Usage() == DecisionSession.Usage(inputTokenCount: nil, outputTokenCount: nil))
        #expect(DecisionSession.Usage(inputTokenCount: 5).outputTokenCount == nil)
        #expect(DecisionSession.Usage(outputTokenCount: 2).inputTokenCount == nil)
        #expect(DecisionSession.Usage().cachedInputTokenCount == nil)
    }

    @Test func newInitializerSetsModalities() {
        let makeUsage: (Int, Int, [String: Int]) -> DecisionSession.Usage =
            DecisionSession.Usage.init(inputTokenCount:outputTokenCount:inputTokenCountsByModality:)
        let usage = makeUsage(10, 0, ["text": 4, "image": 6])
        #expect(usage.inputTokenCountsByModality == ["text": 4, "image": 6])
        #expect(usage != DecisionSession.Usage(inputTokenCount: 10, outputTokenCount: 0))
    }

    /// The initializers of version 0.11 take optional counts in version 1.0,
    /// and a reference typed with the version 0.11 counts still converts.
    @Test func optionalCountInitializersWorkAsFunctionValues() {
        let makeUsage: (Int?, Int?) -> DecisionSession.Usage =
            DecisionSession.Usage.init(inputTokenCount:outputTokenCount:)
        #expect(makeUsage(nil, 1) == DecisionSession.Usage(outputTokenCount: 1))
        let makeUsageByModality: (Int?, Int?, [String: Int]) -> DecisionSession.Usage =
            DecisionSession.Usage.init(inputTokenCount:outputTokenCount:inputTokenCountsByModality:)
        #expect(makeUsageByModality(nil, nil, [:]) == DecisionSession.Usage())
    }

    @Test func cachedInputTokenCountInitializerIsDisfavored() {
        let makeUsage: (Int?, Int?, Int?, [String: Int]) -> DecisionSession.Usage =
            DecisionSession.Usage.init(
                inputTokenCount:
                outputTokenCount:
                cachedInputTokenCount:
                inputTokenCountsByModality:
            )
        let usage = makeUsage(10, 0, 8, ["text": 10])
        #expect(usage.cachedInputTokenCount == 8)
        #expect(usage.inputTokenCountsByModality == ["text": 10])
        #expect(DecisionSession.Usage(cachedInputTokenCount: 3).cachedInputTokenCount == 3)
        // Calls without the new label keep their version 0.11 initializers.
        #expect(
            DecisionSession.Usage(inputTokenCount: 1, inputTokenCountsByModality: ["text": 1]).cachedInputTokenCount
                == nil
        )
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
}
