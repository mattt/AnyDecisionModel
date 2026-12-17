import Testing

import AnyDecisionModel

/// Checks that code written against the version 0.11 `DecisionSession.Diagnostics` API still compiles,
/// including references to its initializer as a function value.
///
/// Version 1.0 makes each parameter optional, with a default of `nil`.
/// This file uses a plain import, so it sees only the public API.
@Suite("DecisionSession.Diagnostics source compatibility")
struct DiagnosticsSourceCompatibilityTests {
    @Test func versionZeroElevenCallsStillCompile() {
        let diagnostics = DecisionSession.Diagnostics(
            allowedAnswerMass: 0.9,
            cachedTokenCount: 4,
            evaluatedTokenCount: 6
        )
        #expect(diagnostics.allowedAnswerMass == 0.9)
        #expect(diagnostics.cachedTokenCount == 4)
        #expect(diagnostics.evaluatedTokenCount == 6)
        // An omitted duration is not reported, which differs from a measured zero.
        #expect(diagnostics.duration == nil)
        #expect(
            diagnostics
                != DecisionSession.Diagnostics(
                    allowedAnswerMass: 0.9,
                    cachedTokenCount: 4,
                    evaluatedTokenCount: 6,
                    duration: .zero
                )
        )
    }

    /// A reference typed with the version 0.11 parameter types still converts,
    /// because each parameter now accepts an optional value.
    @Test func versionZeroElevenInitializerWorksAsTypedFunctionValue() {
        let makeDiagnostics: (Double, Int, Int, Duration) -> DecisionSession.Diagnostics =
            DecisionSession.Diagnostics.init(allowedAnswerMass:cachedTokenCount:evaluatedTokenCount:duration:)
        let diagnostics = makeDiagnostics(1, 2, 3, .seconds(1))
        #expect(diagnostics.allowedAnswerMass == 1)
        #expect(diagnostics.cachedTokenCount == 2)
        #expect(diagnostics.evaluatedTokenCount == 3)
        #expect(diagnostics.duration == .seconds(1))

        let makeOptional: (Double?, Int?, Int?, Duration?) -> DecisionSession.Diagnostics =
            DecisionSession.Diagnostics.init
        #expect(makeOptional(nil, nil, nil, nil) == DecisionSession.Diagnostics())
    }

    @Test func initializerWorksAsInferredFunctionValue() {
        let makeDiagnostics = DecisionSession.Diagnostics.init
        let makeDiagnosticsByName =
            DecisionSession.Diagnostics.init(allowedAnswerMass:cachedTokenCount:evaluatedTokenCount:duration:)
        #expect(
            makeDiagnostics(0.5, 1, 2, nil)
                == DecisionSession.Diagnostics(allowedAnswerMass: 0.5, cachedTokenCount: 1, evaluatedTokenCount: 2)
        )
        #expect(makeDiagnosticsByName(nil, nil, 2, .zero).duration == .zero)
    }

    @Test func callsWithDefaultsLeaveFieldsUnreported() {
        let diagnostics = DecisionSession.Diagnostics()
        #expect(diagnostics.allowedAnswerMass == nil)
        #expect(diagnostics.cachedTokenCount == nil)
        #expect(diagnostics.evaluatedTokenCount == nil)
        #expect(diagnostics.duration == nil)
        #expect(DecisionSession.Diagnostics(evaluatedTokenCount: 3).evaluatedTokenCount == 3)
    }
}
