import Foundation

/// The answer to one ``Question``.
///
/// Each case holds a structure with the fields of one kind of answer.
/// The confidence of an answer
/// tells you how concentrated the distribution is, from 0 to 1.
/// Jev computes this value remotely and does not publish the formula.
/// Local models report `1 - H(p) / \log n`, the normalized entropy complement,
/// with _n_ = 2 for a binary answer.
/// This measures concentration, not the probability that the answer is correct.
/// A remote binary answer has a confidence only if the server sends one.
///
/// Local models return choice and score probabilities that sum to 1.
/// Remote backends return the probabilities that the server sends,
/// which the server can round,
/// so their total can differ from 1 by a small amount
/// that grows with the number of options or levels, up to 0.15.
///
/// More kinds of answer can be added.
/// In a package that depends on this package,
/// a compiler that has the `nonexhaustive` attribute (Swift 6.4 or later)
/// reports a `switch` over an answer that has no fallback case:
/// as an error in the Swift 6 language mode,
/// and as a warning in the Swift 5 language mode.
/// Add an `@unknown default` case rather than `default`,
/// so that the compiler still warns about a known case that the `switch` leaves out.
/// Code in this package, including its tests, needs no such case.
///
/// - Note: In version 0.11 and earlier,
///   each case held the answer fields as associated values,
///   such as `case .choice(let name, let probabilities, let confidence)`.
///   Match the payload instead, as in `case .choice(let choice)`,
///   and read `choice.value` and `choice.probability(of:)`.
///   A binary answer is a ``Binary`` with a ``Binary/probability``.
///   A score answer has no legend; ``Score/levels`` holds the question's levels.
#if hasAttribute(nonexhaustive)
    @nonexhaustive
#endif
public enum Answer: Hashable, Sendable {
    /// The answer to a binary question.
    case binary(Binary)

    /// The answer to a choice question.
    ///
    /// The value is the name of the most probable option.
    /// In a response from a session,
    /// the distribution lists the options in the order of the question.
    case choice(Choice<String>)

    /// The answer to a score question.
    ///
    /// In a response from a session,
    /// ``Score/levels`` holds the levels of the question.
    case score(Score)
}

// MARK: - Binary

/// The result of a binary question.
public struct Binary: Hashable, Sendable {
    /// The probability that the answer is "yes", from 0 to 1.
    public var probability: Double

    /// How concentrated the distribution is, from 0 to 1,
    /// or `nil` if the backend did not report a value.
    ///
    /// Local models report `1 - H(p) / \log 2`,
    /// where _p_ is the distribution of "yes" and "no".
    /// Remote backends report the value that the server sends,
    /// or `nil` if the server sends none or sends `null`.
    /// This measures concentration, not the probability that the answer is correct.
    ///
    /// A session accepts a finite value from -0.01 through 1.01,
    /// the range from 0 to 1 with the tolerance of the other confidence values,
    /// and keeps it unchanged.
    /// A value outside that range fails the answer's ``DecisionSession/Decision``
    /// with ``DecisionError/invalidResponse(_:)``,
    /// and a value that is not a number fails it with a ``DecisionError/Kind/decodingError`` error,
    /// even for a caller that reads only the probability.
    public var confidence: Double?

    /// Creates the result of a binary question.
    ///
    /// - Parameters:
    ///   - probability: The probability that the answer is "yes", from 0 to 1.
    ///   - confidence: How concentrated the distribution is, from 0 to 1,
    ///     or `nil` if the backend has no value.
    public init(probability: Double, confidence: Double? = nil) {
        self.probability = probability
        self.confidence = confidence
    }
}

// MARK: - Validation

extension Answer {
    /// The allowed amount by which one probability, a confidence value,
    /// or a score can fall outside its range.
    static let valueTolerance = 0.01

    /// Returns the largest allowed difference
    /// between 1 and the total of a distribution with `count` values.
    ///
    /// A remote backend can round each probability for display or transport.
    /// Rounding to two decimal places moves each value by at most 0.005,
    /// so the total of _n_ rounded values can differ from 1 by up to _n_ × 0.005:
    /// 0.01 for 2 values, 0.015 for 3, 0.05 for 10, and 0.13 for 26.
    /// For example, 0.03 + 0.83 + 0.15 = 1.01
    /// is a two-decimal rounding of a distribution with 3 values.
    ///
    /// A choice or score has at least two values,
    /// so the tolerance is at least 0.01, the same as ``valueTolerance``.
    /// The tolerance is at most 0.15, which covers two-decimal rounding of up to 30 values.
    /// Remote backends have no limit on the number of options or levels,
    /// and without this bound, a total of 0.5 would pass for 100 values.
    ///
    /// Rounding to three or more decimal places is always within the tolerance
    /// for up to 300 values, because 300 × 0.0005 = 0.15.
    /// Rounding to one decimal place can move a total by _n_ × 0.05,
    /// so it passes only when the rounding errors mostly cancel.
    /// A further 1e-9 allows for floating-point error in the sum.
    ///
    /// - Parameter count: The number of options or levels.
    static func totalTolerance(count: Int) -> Double {
        min(Double(count) * 0.005, 0.15) + 1e-9
    }

    /// Checks that the answer is a well-formed answer to a question.
    ///
    /// A choice answer can list its outcomes in any order.
    ///
    /// - Throws: ``DecisionError/invalidResponse(_:)`` for the first problem found.
    func validate(for question: Question, index: Int) throws {
        let tolerance = Self.valueTolerance
        func fail(_ reason: String) -> DecisionError {
            .invalidResponse("Question at index \(index): \(reason)", questionIndex: index)
        }
        func checkProbability(_ value: Double, _ name: String) throws {
            guard value.isFinite, value >= -tolerance, value <= 1 + tolerance else {
                throw fail("\(name) \(value) is not a probability.")
            }
        }
        func checkTotal(_ values: some Collection<Double>) throws {
            let total = values.reduce(0, +)
            guard abs(total - 1) <= Self.totalTolerance(count: values.count) else {
                throw fail("The probabilities sum to \(total), not 1.")
            }
        }

        switch (question, self) {
        case (.binary, .binary(let answer)):
            try checkProbability(answer.probability, "binary")
            if let confidence = answer.confidence {
                try checkProbability(confidence, "The confidence")
            }

        case (.choice(let question), .choice(let choice)):
            let expected = Set(question.options.map(\.name))
            let names = choice.distribution.map(\.option)
            guard names.count == expected.count, Set(names) == expected else {
                throw fail("The probabilities do not match the options.")
            }
            guard expected.contains(choice.value) else {
                throw fail("The choice \"\(choice.value)\" is not an option.")
            }
            for outcome in choice.distribution {
                try checkProbability(outcome.probability, "The probability of \"\(outcome.option)\"")
            }
            try checkTotal(choice.distribution.map(\.probability))
            try checkProbability(choice.confidence, "The confidence")

        case (.score(let question), .score(let score)):
            let levels = question.levels
            let probabilities = score.probabilities
            guard probabilities.count == levels.count else {
                throw fail("Expected \(levels.count) level probabilities, got \(probabilities.count).")
            }
            for (level, probability) in probabilities.enumerated() {
                try checkProbability(probability, "The probability of level \(level)")
            }
            try checkTotal(probabilities)
            guard score.value.isFinite,
                score.value >= -tolerance,
                score.value <= Double(levels.count - 1) + tolerance
            else {
                throw fail("The score \(score.value) is outside the scale.")
            }
            try checkProbability(score.confidence, "The confidence")

        case (.binary, _):
            throw fail("Expected a binary answer.")
        case (.choice, _):
            throw fail("Expected a choice answer.")
        case (.score, _):
            throw fail("Expected a score answer.")
        }
    }

    /// Returns the answer with the details that the session fills in.
    ///
    /// A choice lists its outcomes in the order of the question's options,
    /// and a score holds the question's levels.
    /// A choice whose outcomes are not one for each option keeps its order,
    /// so that ``validate(for:index:)`` still reports the problem.
    func completed(for question: Question) -> Answer {
        switch (question, self) {
        case (.choice(let question), .choice(var choice)):
            var byName: [String: Choice<String>.Outcome] = [:]
            for outcome in choice.distribution {
                byName[outcome.option] = outcome
            }
            let ordered = question.options.compactMap { byName[$0.name] }
            guard ordered.count == choice.distribution.count else {
                return self
            }
            choice.distribution = ordered
            return .choice(choice)
        case (.score(let question), .score(var score)):
            score.levels = question.levels
            return .score(score)
        default:
            return self
        }
    }
}

// MARK: - Choice

/// The result of a typed choice.
public struct Choice<Option: Hashable & Sendable>: Hashable, Sendable {
    /// The most probable option.
    public var value: Option

    /// The options with their probabilities, in the order of the question.
    ///
    /// The probabilities sum to 1 for local models.
    /// A remote backend returns the probabilities that the server sends,
    /// so their total can differ from 1 if the server rounds them.
    public var distribution: [Outcome]

    /// How concentrated the distribution is, from 0 to 1.
    ///
    /// This measures concentration, not the probability that ``value`` is correct.
    public var confidence: Double

    /// An option with its probability.
    public struct Outcome: Hashable, Sendable {
        /// The option.
        public var option: Option

        /// The probability of the option.
        public var probability: Double

        /// Creates an option with its probability.
        ///
        /// - Parameters:
        ///   - option: The option.
        ///   - probability: The probability of the option.
        public init(option: Option, probability: Double) {
            self.option = option
            self.probability = probability
        }
    }

    /// Creates the result of a choice.
    ///
    /// A backend that returns a ``Answer/choice(_:)`` answer
    /// can list the outcomes in any order;
    /// the session orders them as the question's options.
    ///
    /// - Parameters:
    ///   - value: The most probable option.
    ///   - distribution: The options with their probabilities.
    ///   - confidence: How concentrated the distribution is, from 0 to 1.
    public init(value: Option, distribution: [Outcome], confidence: Double) {
        self.value = value
        self.distribution = distribution
        self.confidence = confidence
    }

    /// Returns the probability of an option, or 0 if it is not in the distribution.
    public func probability(of option: Option) -> Double {
        distribution.first { $0.option == option }?.probability ?? 0
    }
}

extension Choice<String> {
    /// Returns the choice with a typed value for each option name.
    ///
    /// - Parameter values: The typed values, in the order of the distribution.
    ///   The array has one value for each outcome.
    /// - Throws: ``DecisionError/invalidResponse(_:)``
    ///   if the most probable option is not in the distribution.
    func map<Value: Hashable & Sendable>(to values: [Value]) throws -> Choice<Value> {
        guard let index = distribution.firstIndex(where: { $0.option == value }) else {
            throw DecisionError.invalidResponse("The choice \"\(value)\" is not an option.")
        }
        return Choice<Value>(
            value: values[index],
            distribution: zip(values, distribution).map { .init(option: $0, probability: $1.probability) },
            confidence: confidence
        )
    }
}

// MARK: - Score

/// The result of a score question.
public struct Score: Hashable, Sendable {
    /// The expected level index, from 0 to `levels.count - 1`.
    public var value: Double

    /// The probability of each level, indexed from the lowest level.
    ///
    /// The probabilities sum to 1 for local models.
    /// A remote backend returns the probabilities that the server sends,
    /// so their total can differ from 1 if the server rounds them.
    public var probabilities: [Double]

    /// The levels of the question, from lowest to highest.
    ///
    /// In a response from a session, these are the question's levels.
    /// A backend can leave this empty, because the session fills it in.
    public var levels: [ScoreLevel]

    /// How concentrated the distribution is, from 0 to 1.
    ///
    /// This measures concentration, not the probability that the score is correct.
    public var confidence: Double

    /// The index of the most probable level.
    public var mostLikelyLevelIndex: Int {
        probabilities.indices.max { probabilities[$0] < probabilities[$1] } ?? 0
    }

    /// Creates the result of a score question.
    ///
    /// - Parameters:
    ///   - value: The expected level index, from 0 to `probabilities.count - 1`.
    ///   - probabilities: The probability of each level, indexed from the lowest level.
    ///   - confidence: How concentrated the distribution is, from 0 to 1.
    ///   - levels: The levels of the question.
    ///     A backend can omit them, because the session fills them in.
    public init(value: Double, probabilities: [Double], confidence: Double, levels: [ScoreLevel] = []) {
        self.value = value
        self.probabilities = probabilities
        self.levels = levels
        self.confidence = confidence
    }
}
