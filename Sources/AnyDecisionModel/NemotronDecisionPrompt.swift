import Foundation

/// Builds prompts and reads answers for NVIDIA's Nemotron Decision models,
/// such as Nemotron 3.5 Decision 8B.
///
/// This follows `decision_utils.py` in the
/// [nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
/// repository.
/// The checkpoint's `decision_template.jinja` renders each part of a read:
/// the state, written as the start of a JSON object `{"state": …`,
/// and each question, written as the rest of that object,
/// with the question and an option code, label, and meaning for each option.
/// The state ends with the state-end token,
/// and each question ends with the readout token.
/// The answer is a softmax over the logits of the option codes at the readout token,
/// at the temperature that `decision.json` sets for the question type.
///
/// A JSON state can differ from `decision_utils.py`'s in the three ways that ``PythonJSON`` lists:
/// object keys are sorted,
/// a number that `JSONDecoder` reads as a whole number, such as `27.0`,
/// is written as an integer,
/// and an integer outside the range of `Int` loses digits and is written in exponent form.
///
/// The helpers here do not depend on MLX,
/// so they can be tested with a synthetic tokenizer and synthetic logits.
enum NemotronDecisionPrompt {
    /// How a read lets the state and the questions attend to each other.
    enum Layout: String, Hashable, Sendable, CaseIterable {
        /// One read for each question, with the state and that question.
        /// Every token attends to every other token of the read.
        case stateSeesOwnQuestion = "state_sees_own_question"

        /// The state is read once, attending only to itself,
        /// and each question attends to the state and to its own tokens.
        case stateSeesNoQuestions = "state_sees_no_questions"
    }

    /// A part of a read that the template renders.
    enum Part: String, Sendable {
        /// The system prompt, the user turn, and the state.
        case state

        /// A question, the end of the user turn, and the readout token.
        case question

        /// A whole read, for a checkpoint without a state-end token.
        case full
    }

    /// The private-use characters that Transformers puts around a control token in user text,
    /// so that the token is encoded as text.
    static let markerStart = "\u{F0000}"
    static let markerEnd = "\u{F0001}"

    /// The meanings of a binary question's options when the question has no criteria,
    /// from `decision_utils.py`.
    static let defaultFalseMeaning = "No, the condition does not hold."
    static let defaultTrueMeaning = "Yes, the condition holds."

    /// Returns whether a model's `config.json` declares a Nemotron Decision model.
    ///
    /// This matches a model whose `architectures` include `NemotronForDecision`,
    /// as vLLM and SGLang detect it.
    static func isNemotronDecisionConfiguration(_ data: Data) -> Bool {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let architectures = object["architectures"] as? [String]
        else { return false }
        return architectures.contains("NemotronForDecision")
    }

    // MARK: - Configuration

    /// The settings of a checkpoint's `decision.json`.
    struct Configuration: Hashable, Sendable {
        /// The option codes of each question type, `noul`, `choice`, and `score`, in order.
        var labels: [String: [String]]

        /// The temperature of each question type.
        var temperature: [String: Double]

        /// The largest number of questions in a request.
        var maximumQuestions: Int

        /// The largest number of tokens in a read.
        var maximumInputTokens: Int

        /// The name of the layout that a request without one uses.
        var defaultLayoutName: String

        /// The token at which each question's answer is read.
        var readoutTokenID: Int

        /// The token after the state, or `nil` if the template writes no separate state.
        var stateEndTokenID: Int?

        /// Reads and checks a `decision.json` file, as `DecisionConfig.validate()` does.
        ///
        /// Missing fields, and missing entries of `temperature`, take the defaults of `decision_utils.py`.
        /// A field or entry with a value of the wrong type throws,
        /// as it does in `validate()`, instead of taking the default.
        ///
        /// - Throws: ``DecisionError/modelUnavailable(_:)`` if a setting is invalid.
        init(data: Data) throws {
            let settings: Settings
            do {
                settings = try JSONDecoder().decode(Settings.self, from: data)
            } catch let error as DecisionError {
                throw error
            } catch {
                throw DecisionError.modelUnavailable("decision.json is not a JSON object.")
            }
            readoutTokenID = settings.readoutTokenID
            stateEndTokenID = settings.stateEndTokenID
            maximumQuestions = settings.maximumQuestions
            maximumInputTokens = settings.maximumInputTokens
            labels = settings.labels
            temperature = settings.temperature
            defaultLayoutName = settings.layout
        }

        /// The fields of `decision.json`, decoded and checked one by one.
        private struct Settings: Decodable {
            var readoutTokenID: Int
            var stateEndTokenID: Int?
            var maximumQuestions: Int
            var maximumInputTokens: Int
            var labels: [String: [String]]
            var temperature: [String: Double]
            var layout: String

            private struct Key: CodingKey {
                var stringValue: String
                var intValue: Int? { nil }
                init(_ string: String) { stringValue = string }
                init?(stringValue: String) { self.stringValue = stringValue }
                init?(intValue: Int) { nil }
            }

            init(from decoder: any Decoder) throws {
                let container = try decoder.container(keyedBy: Key.self)
                func value<T: Decodable>(_ type: T.Type, _ key: String, _ requirement: String) throws -> T? {
                    guard container.contains(Key(key)) else { return nil }
                    guard let value = try? container.decode(type, forKey: Key(key)) else {
                        throw DecisionError.modelUnavailable("decision.json: \(key) must be \(requirement).")
                    }
                    return value
                }
                func integer(_ key: String, default defaultValue: Int, minimum: Int) throws -> Int {
                    let requirement = minimum == 0 ? "a nonnegative integer" : "a positive integer"
                    let integer = try value(Int.self, key, requirement) ?? defaultValue
                    guard integer >= minimum else {
                        throw DecisionError.modelUnavailable("decision.json: \(key) must be \(requirement).")
                    }
                    return integer
                }

                readoutTokenID = try integer("readout_token_id", default: 100, minimum: 0)
                if container.contains(Key("state_end_token_id")),
                    try !container.decodeNil(forKey: Key("state_end_token_id"))
                {
                    let separator = try integer("state_end_token_id", default: 0, minimum: 0)
                    guard separator != readoutTokenID else {
                        throw DecisionError.modelUnavailable(
                            "decision.json: state_end_token_id must differ from readout_token_id."
                        )
                    }
                    stateEndTokenID = separator
                } else {
                    stateEndTokenID = nil
                }
                maximumQuestions = try integer("max_questions", default: 512, minimum: 1)
                maximumInputTokens = try integer("max_input_tokens", default: 131_072, minimum: 1)

                let noulOptions = try value([String].self, "noul_options", "a list of strings") ?? ["false", "true"]
                guard noulOptions == ["false", "true"] else {
                    throw DecisionError.modelUnavailable("decision.json: noul_options must be [\"false\", \"true\"].")
                }

                let labels = try value([String: [String]].self, "labels", "an object of string lists") ?? [:]
                var temperature: [String: Double] = [:]
                let temperatures: KeyedDecodingContainer<Key>? =
                    container.contains(Key("temperature"))
                    ? try? container.nestedContainer(keyedBy: Key.self, forKey: Key("temperature")) : nil
                if container.contains(Key("temperature")), temperatures == nil {
                    throw DecisionError.modelUnavailable("decision.json: temperature must be an object.")
                }
                for kind in ["choice", "score", "noul"] {
                    guard let codes = labels[kind], !codes.isEmpty, Set(codes).count == codes.count else {
                        throw DecisionError.modelUnavailable(
                            "decision.json: labels for \(kind) are missing or repeated."
                        )
                    }
                    // Only a missing entry takes the default of 1.
                    var value = 1.0
                    if let temperatures, temperatures.contains(Key(kind)) {
                        guard let decoded = try? temperatures.decode(Double.self, forKey: Key(kind)) else {
                            throw DecisionError.modelUnavailable("decision.json: temperature.\(kind) must be a number.")
                        }
                        value = decoded
                    }
                    guard value.isFinite, value > 0 else {
                        throw DecisionError.modelUnavailable("decision.json: temperatures must be finite and positive.")
                    }
                    temperature[kind] = value
                }
                self.labels = labels
                self.temperature = temperature

                layout =
                    try value(String.self, "decision_attention_layout", "a string")
                    ?? Layout.stateSeesOwnQuestion.rawValue
                guard Layout(rawValue: layout) != nil || layout == "state_sees_all_questions" else {
                    throw DecisionError.modelUnavailable(
                        "decision.json: unknown decision_attention_layout \"\(layout)\"."
                    )
                }
            }
        }

        /// The limits that the checkpoint places on a request.
        var capabilities: DecisionCapabilities {
            DecisionCapabilities(
                maximumQuestions: maximumQuestions,
                maximumChoiceOptions: labels["choice"]?.count,
                maximumScoreLevels: labels["score"]?.count,
                probabilitySource: .native
            )
        }

        /// Returns the layout to use, given the layout that a caller chose, if any.
        ///
        /// - Throws: ``DecisionError/unsupportedOption(_:)``
        ///   if the layout needs a state-end token and the checkpoint has none,
        ///   or if the checkpoint's default is `state_sees_all_questions`, which the package doesn't read.
        func layout(choosing chosen: Layout?) throws -> Layout {
            guard let layout = chosen ?? Layout(rawValue: defaultLayoutName) else {
                throw DecisionError.unsupportedOption(
                    "The checkpoint's default layout \(defaultLayoutName) is not supported. Choose a layout."
                )
            }
            if layout == .stateSeesNoQuestions, stateEndTokenID == nil {
                throw DecisionError.unsupportedOption(
                    "\(layout.rawValue) needs state_end_token_id in the checkpoint's decision.json."
                )
            }
            return layout
        }
    }

    // MARK: - Content

    /// A question as the checkpoint reads it.
    struct RenderedQuestion: Hashable, Sendable {
        /// The question type: `noul`, `choice`, or `score`.
        let kind: String

        /// The option codes, in the order of the question's options.
        /// A binary question's options are false, then true.
        let codes: [String]

        /// The question's fields after the state:
        /// `, "question": …, "options": […]}`.
        let content: String
    }

    /// Returns the start of the JSON object that holds the state, without its closing brace.
    ///
    /// This is `json.dumps({"state": state}, ensure_ascii=False)[:-1]`.
    ///
    /// - Throws: ``DecisionError/unsupportedState(_:)`` if the state has attachments,
    ///   or if a JSON state has NaN or an infinity anywhere,
    ///   which `decision_utils.py` rejects with `json.dumps(request, allow_nan=False)`.
    static func stateContent(_ state: DecisionState) throws -> String {
        let value = try state.textOrJSONValue()
        guard isFinite(value) else {
            throw DecisionError.unsupportedState("The JSON state has NaN or an infinity, which the model doesn't read.")
        }
        return "{\"state\": \(PythonJSON.encode(value))"
    }

    /// Returns whether every number in a JSON value is finite.
    private static func isFinite(_ value: JSONValue) -> Bool {
        switch value {
        case .double(let number): number.isFinite
        case .array(let values): values.allSatisfy(isFinite)
        case .object(let values): values.values.allSatisfy(isFinite)
        case .null, .bool, .int, .string: true
        }
    }

    /// Renders a question's fields and finds its option codes.
    ///
    /// - Throws: ``DecisionError/unsupportedQuestion(index:reason:)``
    ///   if the question has more options than the checkpoint has codes.
    static func render(_ question: Question, configuration: Configuration, index: Int) throws -> RenderedQuestion {
        let kind: String
        let instructions: String
        var options: [(label: String, meaning: JSONValue)]
        switch question {
        case .binary(let question):
            kind = "noul"
            instructions = question.instructions
            options = [
                ("false", .string(question.criteria?.whenFalse ?? defaultFalseMeaning)),
                ("true", .string(question.criteria?.whenTrue ?? defaultTrueMeaning)),
            ]
        case .choice(let question):
            kind = "choice"
            instructions = question.instructions
            options = question.options.map { ($0.name, $0.description.map(JSONValue.string) ?? .null) }
        case .score(let question):
            kind = "score"
            instructions = question.instructions
            options = question.levels.enumerated().map { (String($0), .string($1.text)) }
        }

        let codes = configuration.labels[kind] ?? []
        guard options.count <= codes.count else {
            throw DecisionError.unsupportedQuestion(
                index: index,
                reason: "The model reads at most \(codes.count) options for a \(kind) question."
            )
        }
        let optionTexts = zip(codes, options).map { code, option in
            "{\"code\": \(PythonJSON.string(code)), \"label\": \(PythonJSON.string(option.label)), "
                + "\"meaning\": \(PythonJSON.encode(option.meaning))}"
        }
        // `json.dumps(dict(question=…, options=…))` keeps the keys in this order.
        let content =
            ", \"question\": \(PythonJSON.string(instructions)), "
            + "\"options\": [\(optionTexts.joined(separator: ", "))]}"
        return RenderedQuestion(kind: kind, codes: Array(codes.prefix(options.count)), content: content)
    }

    // MARK: - Tokens

    /// Tokenizes the parts of a read as Transformers' `apply_chat_template` does
    /// with `sanitize_control_tokens=True`.
    ///
    /// The text of a control token in the state or a question,
    /// such as `<|im_end|>`, is encoded as ordinary text,
    /// so only the template writes control tokens.
    struct Encoder {
        /// Renders the checkpoint's template for one part of a read.
        let render: (_ content: String, _ part: Part) throws -> String

        /// Tokenizes text, with added tokens recognized and no special tokens added.
        let encode: (String) -> [Int]

        /// Tokenizes text with no added tokens recognized.
        let encodePlain: (String) throws -> [Int]

        /// Returns the ID of an added token.
        let tokenID: (String) -> Int?

        /// Matches the control tokens to mark in user text, longest first.
        let controlTokens: NSRegularExpression?

        /// Matches a marked added token, or a lone marker.
        let markedTokens: NSRegularExpression?

        /// Creates an encoder.
        ///
        /// - Parameters:
        ///   - addedTokens: Every added token in the tokenizer.
        ///   - controlTokens: The added tokens that user text can't write as tokens.
        init(
            addedTokens: [String],
            controlTokens: [String],
            render: @escaping (String, Part) throws -> String,
            encode: @escaping (String) -> [Int],
            encodePlain: @escaping (String) throws -> [Int],
            tokenID: @escaping (String) -> Int?
        ) {
            self.render = render
            self.encode = encode
            self.encodePlain = encodePlain
            self.tokenID = tokenID
            self.controlTokens = NemotronDecisionPrompt.alternation(of: controlTokens)
            self.markedTokens = NemotronDecisionPrompt.alternation(of: addedTokens).flatMap { tokens in
                try? NSRegularExpression(
                    pattern: "\(markerStart)(\(tokens.pattern))\(markerEnd)|[\(markerStart)\(markerEnd)]"
                )
            }
        }

        /// Renders and tokenizes one part of a read.
        ///
        /// - Throws: ``ControlTokenError`` if a control token in the content
        ///   can't be written as text.
        func tokens(content: String, part: Part) throws -> [Int] {
            try encodeMarked(render(markControlTokens(in: content), part))
        }

        /// Wraps each control token in text with markers, as `mark_control_tokens` does.
        ///
        /// Markers already in the text are dropped first, so that text can't forge a marked token.
        func markControlTokens(in text: String) -> String {
            let text = text.replacingOccurrences(of: markerStart, with: "")
                .replacingOccurrences(of: markerEnd, with: "")
            guard let controlTokens else { return text }
            let range = NSRange(text.startIndex..., in: text)
            return controlTokens.stringByReplacingMatches(
                in: text,
                range: range,
                withTemplate: "\(markerStart)$0\(markerEnd)"
            )
        }

        /// Tokenizes a chat whose user text has marked control tokens, as `encode_marked_chat` does.
        ///
        /// Each marked token is encoded as text, without its markers.
        /// A lone marker is dropped, but still separates the text on either side.
        /// Each piece after the first is encoded after a newline that is then removed,
        /// so that a tokenizer that adds a prefix space at the start of a string doesn't add one.
        func encodeMarked(_ chat: String) throws -> [Int] {
            guard let markedTokens, chat.contains(markerStart) || chat.contains(markerEnd) else {
                return encode(chat)
            }
            // Splitting gives text, a marked token or `nil` for a lone marker, text, and so on.
            // The pieces are cut at the matches' UTF-16 offsets,
            // because a match can end inside a Character,
            // such as a closing marker followed by a combining mark.
            let text = chat as NSString
            var pieces: [(text: String, isMarked: Bool)?] = []
            var start = 0
            for match in markedTokens.matches(in: chat, range: NSRange(location: 0, length: text.length)) {
                pieces.append(
                    (text.substring(with: NSRange(location: start, length: match.range.location - start)), false)
                )
                let token = match.range(at: 1)
                pieces.append(token.location == NSNotFound ? nil : (text.substring(with: token), true))
                start = NSMaxRange(match.range)
            }
            pieces.append((text.substring(from: start), false))

            let newline = encode("\n")
            var ids = encode(pieces.first??.text ?? "")
            for piece in pieces.dropFirst() {
                guard let piece, !piece.text.isEmpty else { continue }
                let encode: (String) throws -> [Int] = piece.isMarked ? encodePlain : self.encode
                var pieceIDs = try encode("\n" + piece.text)
                if pieceIDs.starts(with: newline) {
                    pieceIDs.removeFirst(newline.count)
                } else {
                    pieceIDs = try encode(piece.text)
                }
                if piece.isMarked, let id = tokenID(piece.text), pieceIDs.contains(id) {
                    throw ControlTokenError(token: piece.text)
                }
                ids += pieceIDs
            }
            return ids
        }
    }

    /// An error for a control token that the tokenizer produces from its text.
    struct ControlTokenError: Error {
        let token: String
    }

    /// Returns a pattern that matches any of the tokens, longest first, or `nil` if there are none.
    static func alternation(of tokens: [String]) -> NSRegularExpression? {
        guard !tokens.isEmpty else { return nil }
        // Longer tokens come first, as in Transformers,
        // so that a token takes priority over the tokens that it contains.
        let ordered = Set(tokens).sorted {
            ($0.unicodeScalars.count, $0) > ($1.unicodeScalars.count, $1)
        }
        let pattern = ordered.map(NSRegularExpression.escapedPattern(for:)).joined(separator: "|")
        return try? NSRegularExpression(pattern: pattern)
    }

    // MARK: - Token IDs

    /// The token IDs that the checkpoint's `decision.json` names,
    /// checked against the tokenizer and the model's vocabulary.
    struct TokenTable: Hashable, Sendable {
        /// The token ID of each option code, by question type, in code order.
        let codes: [String: [Int]]

        /// The number of rows in the model's output projection.
        let vocabularySize: Int

        /// Checks the readout token, the state-end token, and every option code.
        ///
        /// The model passes token IDs to MLX as `Int32` and reads output rows by them,
        /// so every ID must be in the vocabulary.
        /// As `decision_utils.py` requires, the state-end token must be an added token.
        /// As `label_token_ids` requires, each code must be one known token,
        /// distinct from the other codes of its type.
        /// A code that resolves to the tokenizer's unknown token isn't known,
        /// as in Transformers' `template_utils.py`.
        ///
        /// - Parameters:
        ///   - configuration: The checkpoint's `decision.json`.
        ///   - encode: Tokenizes text, with added tokens recognized and no special tokens added.
        ///   - tokenID: Returns the ID of a token in the vocabulary, or `nil` if it is unknown.
        ///   - addedTokenIDs: The IDs of the tokenizer's added tokens.
        ///   - unknownTokenID: The ID of the tokenizer's unknown token, if it has one.
        ///   - vocabularySize: The number of rows in the model's output projection.
        /// - Throws: ``DecisionError/modelUnavailable(_:)`` if the tokenizer and `decision.json` don't match.
        init(
            configuration: Configuration,
            encode: (String) -> [Int],
            tokenID: (String) -> Int?,
            addedTokenIDs: Set<Int>,
            unknownTokenID: Int?,
            vocabularySize: Int
        ) throws {
            func check(_ id: Int, _ name: String) throws {
                guard Self.isInVocabulary(id, vocabularySize: vocabularySize) else {
                    throw DecisionError.modelUnavailable(
                        "decision.json: \(name) \(id) is outside the model's vocabulary of \(vocabularySize) tokens."
                    )
                }
            }
            try check(configuration.readoutTokenID, "readout_token_id")
            if let separator = configuration.stateEndTokenID {
                try check(separator, "state_end_token_id")
                guard addedTokenIDs.contains(separator) else {
                    throw DecisionError.modelUnavailable(
                        "decision.json: state_end_token_id \(separator) is not an added token of the tokenizer."
                    )
                }
            }
            var codes: [String: [Int]] = [:]
            for (kind, labels) in configuration.labels {
                let ids = try labels.map { code in
                    let encoded = encode(code)
                    guard encoded.count == 1, let id = encoded.first, id != unknownTokenID, tokenID(code) == id else {
                        throw DecisionError.modelUnavailable(
                            "decision.json: the \(kind) code \(code) is not one known token of the tokenizer."
                        )
                    }
                    try check(id, "the \(kind) code \(code)")
                    return id
                }
                guard Set(ids).count == ids.count else {
                    throw DecisionError.modelUnavailable("decision.json: two \(kind) codes are the same token.")
                }
                codes[kind] = ids
            }
            self.codes = codes
            self.vocabularySize = vocabularySize
        }

        /// Checks that every token of a rendered state or question is in the model's vocabulary.
        ///
        /// - Parameters:
        ///   - tokens: The token IDs from the tokenizer.
        ///   - part: The name of the rendered text, for the error.
        /// - Throws: ``DecisionError/modelUnavailable(_:)`` for a token ID outside the vocabulary.
        func checkInput(_ tokens: [Int], part: String) throws {
            if let id = tokens.first(where: { !Self.isInVocabulary($0, vocabularySize: vocabularySize) }) {
                throw DecisionError.modelUnavailable(
                    "The rendered \(part) has the token ID \(id), "
                        + "outside the model's vocabulary of \(vocabularySize) tokens."
                )
            }
        }

        /// Returns whether an ID is a row of the output projection and an exact `Int32`,
        /// the type of the token IDs that the model reads.
        private static func isInVocabulary(_ id: Int, vocabularySize: Int) -> Bool {
            (0 ..< vocabularySize).contains(id) && Int32(exactly: id) != nil
        }
    }

    // MARK: - Reads

    /// The tokens of every read of a request.
    struct Prepared: Sendable {
        /// The state's tokens, ending with the state-end token,
        /// or no tokens if the checkpoint has no state-end token.
        let stateTokens: [Int]

        /// For each question, the tokens that follow ``stateTokens`` in its read.
        let questionTokens: [[Int]]

        /// For each question, the token IDs of its option codes.
        let candidates: [[Int]]

        /// The rendered questions.
        let questions: [RenderedQuestion]
    }

    /// Tokenizes the state of a read, as `prepare_decisions` does.
    ///
    /// - Parameters:
    ///   - stateContent: The state's content, from ``stateContent(_:)``.
    ///   - configuration: The checkpoint's `decision.json`.
    ///   - encoder: The checkpoint's template and tokenizer.
    ///   - tokenTable: The checked token IDs, with the size of the model's vocabulary.
    /// - Returns: The state's tokens, ending with the state-end token,
    ///   or no tokens if the checkpoint has no state-end token.
    static func stateTokens(
        stateContent: String,
        configuration: Configuration,
        encoder: Encoder,
        tokenTable: TokenTable
    ) throws -> [Int] {
        guard let separator = configuration.stateEndTokenID else { return [] }
        var tokens: [Int]
        do {
            tokens = try encoder.tokens(content: stateContent, part: .state)
        } catch let error as ControlTokenError {
            throw DecisionError.unsupportedState("The state has text that encodes as the token \(error.token).")
        }
        guard !tokens.contains(separator), !tokens.contains(configuration.readoutTokenID) else {
            throw DecisionError.modelUnavailable("The rendered state contains a reserved token.")
        }
        try tokenTable.checkInput(tokens, part: "state")
        tokens.append(separator)
        return tokens
    }

    /// Tokenizes the reads of a request and checks them, as `prepare_decisions` does.
    ///
    /// Each question's read must fit in `maximumTokens`, with the state.
    ///
    /// In throughput mode, `decision_utils.py` packs the state and all the questions into one read,
    /// and rejects a request whose packed read has more than `max_input_tokens` tokens
    /// or more than `max_candidates_per_read` option codes in total.
    /// This model reads each question in its own forward pass,
    /// on a copy of the state's keys and values,
    /// so it checks the tokens of the state and each question alone,
    /// and `max_candidates_per_read` doesn't apply:
    /// a question has at most as many codes as its type has in `decision.json`.
    /// So this model can answer a throughput request that `decision_utils.py` rejects,
    /// such as five questions with 256 options each.
    ///
    /// - Parameters:
    ///   - state: The state.
    ///   - questions: The questions.
    ///   - configuration: The checkpoint's `decision.json`.
    ///   - encoder: The checkpoint's template and tokenizer.
    ///   - tokenTable: The checked token IDs of the option codes, with the size of the model's vocabulary.
    ///   - maximumTokens: The largest number of tokens in one read.
    /// - Throws: ``DecisionError/unsupportedQuestion(index:reason:)`` for a question that doesn't fit,
    ///   ``DecisionError/unsupportedState(_:)`` for a state that can't be written,
    ///   and ``DecisionError/modelUnavailable(_:)`` if the template breaks the checkpoint's rules.
    static func prepare(
        state: DecisionState,
        questions: [Question],
        configuration: Configuration,
        encoder: Encoder,
        tokenTable: TokenTable,
        maximumTokens: Int
    ) throws -> Prepared {
        let readout = configuration.readoutTokenID
        let stateContent = try stateContent(state)
        let stateTokens = try stateTokens(
            stateContent: stateContent,
            configuration: configuration,
            encoder: encoder,
            tokenTable: tokenTable
        )

        var questionTokens: [[Int]] = []
        var candidates: [[Int]] = []
        var rendered: [RenderedQuestion] = []
        for (index, question) in questions.enumerated() {
            let question = try render(question, configuration: configuration, index: index)
            var tokens: [Int]
            do {
                tokens =
                    configuration.stateEndTokenID == nil
                    ? try encoder.tokens(content: stateContent + question.content, part: .full)
                    : try encoder.tokens(content: question.content, part: .question)
            } catch let error as ControlTokenError {
                throw DecisionError.unsupportedQuestion(
                    index: index,
                    reason: "The question or the state has text that encodes as the token \(error.token)."
                )
            }
            if let separator = configuration.stateEndTokenID, tokens.contains(separator) {
                throw DecisionError.modelUnavailable("The rendered question contains the state-end token.")
            }
            guard tokens.last == readout, tokens.count(where: { $0 == readout }) == 1 else {
                throw DecisionError.modelUnavailable(
                    "The decision template must end each question with one readout token."
                )
            }
            try tokenTable.checkInput(tokens, part: "question")
            let length = stateTokens.count + tokens.count
            guard length <= maximumTokens else {
                throw DecisionError.unsupportedQuestion(
                    index: index,
                    reason: "The read has \(length) tokens, and the model reads at most \(maximumTokens). "
                        + "Shorten the state or the question."
                )
            }

            // `render` checked that the question has no more options than codes.
            let ids = Array((tokenTable.codes[question.kind] ?? []).prefix(question.codes.count))
            questionTokens.append(tokens)
            candidates.append(ids)
            rendered.append(question)
        }
        return Prepared(
            stateTokens: stateTokens,
            questionTokens: questionTokens,
            candidates: candidates,
            questions: rendered
        )
    }

    // MARK: - Readout

    /// Returns the answer to a question from the logits of its option codes.
    ///
    /// The logits are divided by the temperature of the question type, as Transformers'
    /// `TemperatureLogitsWarper` does, and then by the calibration's temperature, if any.
    /// A binary question's codes are in the order false, true,
    /// and its answer is the probability of true.
    ///
    /// - Parameters:
    ///   - question: The question.
    ///   - rendered: The rendered question.
    ///   - logits: The logits of the option codes at the readout token, in code order.
    ///   - configuration: The checkpoint's `decision.json`.
    ///   - calibration: The model's calibration, or `nil` for raw probabilities.
    static func answer(
        for question: Question,
        rendered: RenderedQuestion,
        logits: [Double],
        configuration: Configuration,
        calibration: Calibration?
    ) -> Answer {
        let temperature = configuration.temperature[rendered.kind] ?? 1
        var scores = logits.map { $0 / temperature }
        let isBinary = rendered.kind == "noul"
        if isBinary {
            // ``Calibration`` takes a binary answer's scores in the order true, false.
            scores.reverse()
        }
        let probabilities = (calibration ?? .identity).probabilities(logMasses: scores, binary: isBinary)
        return TokenScoring.answer(for: question, probabilities: probabilities)
    }
}
