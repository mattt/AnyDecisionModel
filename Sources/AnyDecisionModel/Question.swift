import Foundation

/// A question about a decision state.
///
/// Each case holds a structure with the fields of one kind of question.
/// Questions are independent:
/// the answer to one question never becomes input to another.
///
/// Create a question with a static method,
/// such as ``binary(instructions:criteria:)``,
/// or with a payload structure,
/// such as `.binary(BinaryQuestion(instructions: "Is this urgent?"))`.
///
/// More kinds of question can be added.
/// When a package that depends on this package builds with Swift 6.4 or later,
/// a `switch` over a question in that package needs an `@unknown default` case.
/// Code in this package, including its tests, needs no such case.
///
/// - Note: In version 0.11 and earlier,
///   each case held the question fields as associated values,
///   such as `case .choice(let instructions, let options)`.
///   Match the payload instead, as in `case .choice(let question)`,
///   and read `question.instructions` and `question.options`.
///   A score question's levels are ``ScoreLevel`` values;
///   read the text of a level from its ``ScoreLevel/label``.
#if hasAttribute(nonexhaustive)
    @nonexhaustive
#endif
public enum Question: Hashable, Sendable {
    /// A yes-or-no question that returns the probability of "yes".
    case binary(BinaryQuestion)

    /// A question that selects one option from a set.
    ///
    /// A choice needs at least two options with unique, non-empty names.
    case choice(ChoiceQuestion)

    /// A question that places the state on an ordinal scale.
    ///
    /// Levels are ordered from lowest (index 0) to highest.
    case score(ScoreQuestion)

    /// Creates a yes-or-no question.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - criteria: Optional descriptions of true and false answers.
    public static func binary(instructions: String, criteria: BinaryCriteria? = nil) -> Question {
        .binary(BinaryQuestion(instructions: instructions, criteria: criteria))
    }

    /// Creates a yes-or-no question with an identifier.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - criteria: Optional descriptions of true and false answers.
    ///   - id: An identifier for the question, unique in its batch, or `nil`.
    @_disfavoredOverload
    public static func binary(instructions: String, criteria: BinaryCriteria? = nil, id: String?) -> Question {
        .binary(BinaryQuestion(instructions: instructions, criteria: criteria, id: id))
    }

    /// Creates a question that selects one option from a set.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - options: The options, in display order.
    public static func choice(instructions: String, options: [ChoiceOption]) -> Question {
        .choice(ChoiceQuestion(instructions: instructions, options: options))
    }

    /// Creates a question that selects one option from a set, with an identifier.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - options: The options, in display order.
    ///   - id: An identifier for the question, unique in its batch, or `nil`.
    @_disfavoredOverload
    public static func choice(instructions: String, options: [ChoiceOption], id: String?) -> Question {
        .choice(ChoiceQuestion(instructions: instructions, options: options, id: id))
    }

    /// Creates a question that places the state on an ordinal scale.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - levels: The level labels, from lowest to highest.
    public static func score(instructions: String, levels: [String]) -> Question {
        .score(ScoreQuestion(instructions: instructions, levels: levels.map { ScoreLevel($0) }))
    }

    /// Creates a question that places the state on an ordinal scale, with an identifier.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - levels: The level labels, from lowest to highest.
    ///   - id: An identifier for the question, unique in its batch, or `nil`.
    @_disfavoredOverload
    public static func score(instructions: String, levels: [String], id: String?) -> Question {
        .score(ScoreQuestion(instructions: instructions, levels: levels.map { ScoreLevel($0) }, id: id))
    }

    /// Creates a question that places the state on an ordinal scale
    /// with levels that can have descriptions.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - levels: The levels, from lowest to highest.
    ///   - id: An identifier for the question, unique in its batch, or `nil`.
    //
    // The levels are generic, not `[ScoreLevel]`,
    // so that an empty array literal and a reference without a type annotation
    // select the `[String]` overload, as in version 0.11.
    @_disfavoredOverload
    public static func score(
        instructions: String,
        levels: some Collection<ScoreLevel>,
        id: String? = nil
    ) -> Question {
        .score(ScoreQuestion(instructions: instructions, levels: Array(levels), id: id))
    }

    /// The identifier that the caller gave the question, or `nil`.
    ///
    /// A question without an identifier has its position in the batch,
    /// as a decimal string such as `"0"`, as its identifier.
    /// The session rejects a batch in which two questions have the same identifier,
    /// so an explicit identifier must not equal the position of a question without one.
    /// The built-in HTTP backends key questions by position on the wire,
    /// and the built-in local backends leave identifiers out of their prompts.
    /// A custom executor receives each question with its identifier.
    public var id: String? {
        switch self {
        case .binary(let question): question.id
        case .choice(let question): question.id
        case .score(let question): question.id
        }
    }

    /// The question instructions.
    public var instructions: String {
        switch self {
        case .binary(let question): question.instructions
        case .choice(let question): question.instructions
        case .score(let question): question.instructions
        }
    }

    /// The kind of the question.
    public var kind: DecisionKind {
        switch self {
        case .binary: .binary
        case .choice: .choice
        case .score: .score
        }
    }

    /// Checks that the question is well formed.
    ///
    /// - Parameter index: The position of the question in its batch, used in the error.
    /// - Throws: ``DecisionError/invalidQuestion(index:reason:)``
    ///   if the question has no instructions, fewer than two choice options,
    ///   an empty or duplicate option name, or fewer than two score levels.
    func validate(index: Int) throws {
        guard !instructions.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw DecisionError.invalidQuestion(index: index, reason: "The instructions are empty.")
        }

        switch self {
        case .binary:
            break
        case .choice(let question):
            let options = question.options
            guard options.count >= 2 else {
                throw DecisionError.invalidQuestion(
                    index: index,
                    reason: "A choice needs at least two options, not \(options.count)."
                )
            }
            var seen = Set<String>()
            for option in options {
                guard !option.name.isEmpty else {
                    throw DecisionError.invalidQuestion(index: index, reason: "An option name is empty.")
                }
                guard seen.insert(option.name).inserted else {
                    throw ChoiceQuestion.duplicateOptionName(option.name, index: index)
                }
            }
        case .score(let question):
            guard question.levels.count >= 2 else {
                throw DecisionError.invalidQuestion(index: index, reason: "A score needs at least two levels.")
            }
        }
    }
}

extension ChoiceQuestion {
    /// Throws an error for the first option name that occurs more than once.
    ///
    /// A backend that writes the options as the keys of an object
    /// calls this method before it writes them,
    /// so that a request that skips ``Question/validate(index:)``
    /// never sends a duplicate key.
    ///
    /// - Parameter index: The position of the question in its batch, used in the error.
    /// - Throws: ``DecisionError/invalidQuestion(index:reason:)``.
    func checkUniqueOptionNames(index: Int) throws {
        var seen = Set<String>()
        for option in options where !seen.insert(option.name).inserted {
            throw Self.duplicateOptionName(option.name, index: index)
        }
    }

    /// Returns the error for an option name that occurs more than once.
    fileprivate static func duplicateOptionName(_ name: String, index: Int) -> DecisionError {
        DecisionError.invalidQuestion(index: index, reason: "The option name \"\(name)\" occurs more than once.")
    }
}

// MARK: - Payloads

/// A yes-or-no question that returns the probability of "yes".
public struct BinaryQuestion: Hashable, Sendable {
    /// An identifier for the question, unique in its batch, or `nil`.
    public var id: String?

    /// The question.
    public var instructions: String

    /// Optional descriptions of true and false answers.
    public var criteria: BinaryCriteria?

    /// Creates a yes-or-no question.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - criteria: Optional descriptions of true and false answers.
    ///   - id: An identifier for the question, unique in its batch, or `nil`.
    public init(instructions: String, criteria: BinaryCriteria? = nil, id: String? = nil) {
        self.id = id
        self.instructions = instructions
        self.criteria = criteria
    }
}

/// A question that selects one option from a set.
public struct ChoiceQuestion: Hashable, Sendable {
    /// An identifier for the question, unique in its batch, or `nil`.
    public var id: String?

    /// The question.
    public var instructions: String

    /// The options, in display order.
    ///
    /// A choice needs at least two options with unique, non-empty names.
    public var options: [ChoiceOption]

    /// Creates a question that selects one option from a set.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - options: The options, in display order.
    ///   - id: An identifier for the question, unique in its batch, or `nil`.
    public init(instructions: String, options: [ChoiceOption], id: String? = nil) {
        self.id = id
        self.instructions = instructions
        self.options = options
    }
}

/// A question that places the state on an ordinal scale.
public struct ScoreQuestion: Hashable, Sendable {
    /// An identifier for the question, unique in its batch, or `nil`.
    public var id: String?

    /// The question.
    public var instructions: String

    /// The levels, from lowest (index 0) to highest.
    ///
    /// A score needs at least two levels.
    public var levels: [ScoreLevel]

    /// Creates a question that places the state on an ordinal scale.
    ///
    /// - Parameters:
    ///   - instructions: The question.
    ///   - levels: The levels, from lowest to highest.
    ///   - id: An identifier for the question, unique in its batch, or `nil`.
    public init(instructions: String, levels: [ScoreLevel], id: String? = nil) {
        self.id = id
        self.instructions = instructions
        self.levels = levels
    }
}

/// The kind of a decision question.
///
/// More kinds can be added, so a `switch` over them needs a `default`.
/// A kind encodes as its ``rawValue``, a string such as `"binary"`.
public struct DecisionKind: RawRepresentable, Hashable, Sendable, Codable, CustomStringConvertible {
    /// The name of the kind, such as `binary`.
    public let rawValue: String

    private init(_ rawValue: String) {
        self.rawValue = rawValue
    }

    /// Creates the kind with a name.
    ///
    /// A name that this version does not know creates a kind with that name,
    /// as decoding does,
    /// so a kind can always be created again from its ``rawValue``.
    /// This initializer never returns `nil`.
    /// It stays failable so that code written for the enum that version 0.10 declared still compiles;
    /// that enum returned `nil` for an unknown name.
    ///
    /// - Parameter rawValue: The name of the kind, such as `binary`.
    public init?(rawValue: String) {
        self.init(rawValue)
    }

    /// A yes-or-no question. See ``Question/binary(_:)``.
    public static let binary = DecisionKind("binary")

    /// A question that selects one option from a set. See ``Question/choice(_:)``.
    public static let choice = DecisionKind("choice")

    /// A question that places the state on an ordinal scale. See ``Question/score(_:)``.
    public static let score = DecisionKind("score")

    public var description: String { rawValue }

    /// Decodes a kind from its name.
    ///
    /// A name that this version does not know decodes as a kind with that name,
    /// so a value from a later version can be read and written again.
    public init(from decoder: any Decoder) throws {
        self.init(try decoder.singleValueContainer().decode(String.self))
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(rawValue)
    }
}

/// Descriptions of what makes a binary question true or false.
public struct BinaryCriteria: Hashable, Sendable {
    /// The description of a true answer.
    public var whenTrue: String

    /// The description of a false answer.
    public var whenFalse: String

    /// Creates binary criteria.
    ///
    /// - Parameters:
    ///   - whenTrue: The description of a true answer.
    ///   - whenFalse: The description of a false answer.
    public init(whenTrue: String, whenFalse: String) {
        self.whenTrue = whenTrue
        self.whenFalse = whenFalse
    }
}

/// One option of a choice question.
public struct ChoiceOption: Hashable, Sendable {
    /// The option name, which identifies the option in a choice answer.
    public var name: String

    /// An optional description of when to select the option.
    public var description: String?

    /// Creates a choice option.
    ///
    /// - Parameters:
    ///   - name: The option name.
    ///   - description: An optional description of when to select the option.
    public init(_ name: String, description: String? = nil) {
        self.name = name
        self.description = description
    }
}

/// One level of a score question.
///
/// A string literal creates a level with that label and no description.
/// Backends send a level with a description to the model as "label: description".
public struct ScoreLevel: Hashable, Sendable, ExpressibleByStringLiteral {
    /// The level label, such as "Calm".
    public var label: String

    /// An optional description of when the level applies.
    public var description: String?

    /// Creates a score level.
    ///
    /// - Parameters:
    ///   - label: The level label.
    ///   - description: An optional description of when the level applies.
    public init(_ label: String, description: String? = nil) {
        self.label = label
        self.description = description
    }

    public init(stringLiteral value: String) {
        self.init(value)
    }

    /// The text that a backend sends to the model for the level:
    /// the label, or "label: description" if the level has a description.
    var text: String {
        description.map { "\(label): \($0)" } ?? label
    }
}

// MARK: - Typed options

/// A type whose values are the options of a choice question.
///
/// Conform an enumeration to this protocol
/// to ask for a typed choice with ``DecisionSession/choice(_:from:)``.
/// String-backed enumerations use their raw values as option names.
/// The enumeration needs at least two cases,
/// because a choice needs at least two options.
///
/// ```swift
/// enum Department: String, Choosable {
///     case billing, technical, sales
///
///     var optionDescription: String? {
///         switch self {
///         case .billing: "payments, charges, refunds, invoices"
///         case .technical: "bugs, outages, errors, login problems"
///         case .sales: "pricing questions, upgrades, new purchases"
///         }
///     }
/// }
/// ```
public protocol Choosable: CaseIterable, Hashable, Sendable {
    /// The option name sent to the model. It must be unique among all cases.
    var optionName: String { get }

    /// An optional description of when to select the option.
    var optionDescription: String? { get }
}

extension Choosable {
    public var optionDescription: String? { nil }
}

extension Choosable where Self: RawRepresentable, RawValue == String {
    public var optionName: String { rawValue }
}
