import AnyDecisionModel

extension Choice<String> {
    /// Creates a choice from option names and their probabilities, in the given order.
    ///
    /// - Parameters:
    ///   - value: The name of the most probable option.
    ///   - outcomes: The option names with their probabilities.
    ///   - confidence: How concentrated the distribution is.
    init(_ value: String, _ outcomes: KeyValuePairs<String, Double>, confidence: Double) {
        self.init(
            value: value,
            distribution: outcomes.map { .init(option: $0.key, probability: $0.value) },
            confidence: confidence
        )
    }
}
