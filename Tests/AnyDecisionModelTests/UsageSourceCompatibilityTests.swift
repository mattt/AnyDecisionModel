import Testing

import AnyDecisionModel

/// Checks that code written against the version 0.11 `DecisionSession.Usage` API still compiles,
/// including references to its initializer as a function value,
/// and that calls without `inputTokenCountsByModality:` pick the version 0.11 initializer.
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

    @Test func callsWithDefaultsStillCompile() {
        #expect(DecisionSession.Usage() == DecisionSession.Usage(inputTokenCount: 0, outputTokenCount: 0))
        #expect(DecisionSession.Usage(inputTokenCount: 5).outputTokenCount == 0)
        #expect(DecisionSession.Usage(outputTokenCount: 2).inputTokenCount == 0)
    }

    @Test func newInitializerSetsModalities() {
        let makeUsage: (Int, Int, [String: Int]) -> DecisionSession.Usage =
            DecisionSession.Usage.init(inputTokenCount:outputTokenCount:inputTokenCountsByModality:)
        let usage = makeUsage(10, 0, ["text": 4, "image": 6])
        #expect(usage.inputTokenCountsByModality == ["text": 4, "image": 6])
        #expect(usage != DecisionSession.Usage(inputTokenCount: 10, outputTokenCount: 0))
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
