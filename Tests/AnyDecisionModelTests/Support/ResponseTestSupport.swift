import AnyDecisionModel

/// The diagnostics of one decision, with every field present.
///
/// A field that the backend didn't report has a value
/// that fails the local backends' checks:
/// `nan` for the mass, -1 for a count, and -1 second for the duration.
struct TestDiagnostics {
    var allowedAnswerMass: Double
    var cachedTokenCount: Int
    var evaluatedTokenCount: Int
    var duration: Duration
}

extension DecisionSession.Response {
    /// The diagnostics of each decision, in the order of the questions,
    /// without the decisions that have none.
    var testDiagnostics: [TestDiagnostics] {
        decisions.compactMap(\.diagnostics).map {
            TestDiagnostics(
                allowedAnswerMass: $0.allowedAnswerMass ?? .nan,
                cachedTokenCount: $0.cachedTokenCount ?? -1,
                evaluatedTokenCount: $0.evaluatedTokenCount ?? -1,
                duration: $0.duration ?? .seconds(-1)
            )
        }
    }
}
