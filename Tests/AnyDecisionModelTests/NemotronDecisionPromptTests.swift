import Foundation
import Testing

@testable import AnyDecisionModel

/// The reads and answers of NVIDIA Nemotron 3.5 Decision 8B in Transformers.
///
/// `scripts/nemotron-decision-fixtures.py` writes the fixture
/// from a pinned revision of `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`.
struct NemotronDecisionFixture: Decodable {
    /// The content and part of one template render.
    struct Content: Decodable {
        var part: String
        var content: String
    }

    /// One forward pass of the reference.
    struct Read: Decodable {
        var inputIDs: [Int]
        var candidateIDs: [[Int]]
        /// The number of state tokens in a throughput read, or `nil` in accuracy mode.
        var stateLength: Int?

        enum CodingKeys: String, CodingKey {
            case inputIDs = "input_ids"
            case candidateIDs = "candidate_ids"
            case stateLength = "state_length"
        }
    }

    /// The reads and answers of one case in one attention layout.
    struct Layout: Decodable {
        var contents: [Content]
        var reads: [Read]
        /// The probabilities of each question's options in code order, from the BF16 weights.
        /// A binary question's options are false, then true.
        var probabilities: [[Double]]
        /// The probabilities from the BF16 weights after an MLX 8-bit round trip.
        var quantizedProbabilities: [[Double]]

        enum CodingKeys: String, CodingKey {
            case contents, reads, probabilities
            case quantizedProbabilities = "quantized_probabilities"
        }
    }

    struct Case: Decodable {
        var name: String
        var state: StateSpec
        var questions: [QuestionSpec]
        var layouts: [String: Layout]
    }

    var model: String
    var revision: String
    var cases: [Case]

    static func load() throws -> NemotronDecisionFixture {
        try JSONDecoder().decode(
            NemotronDecisionFixture.self,
            from: fixtureData("nemotron-3.5-decision-8b.json", subdirectory: "Fixtures/NemotronDecision")
        )
    }
}

/// A `decision.json` with the fields and codes of Nemotron 3.5 Decision 8B, cut to a few codes.
private let decisionJSON = """
    {
      "decision_attention_layout": "state_sees_own_question",
      "labels": {"choice": ["A", "B", "C", "D"], "noul": ["A", "B"], "score": ["A", "B", "C"]},
      "max_input_tokens": 40,
      "max_questions": 8,
      "noul_options": ["false", "true"],
      "readout_token_id": 100,
      "state_end_token_id": 101,
      "temperature": {"choice": 1.0, "noul": 2.0, "score": 1.0}
    }
    """

private func configuration(_ text: String = decisionJSON) throws -> NemotronDecisionPrompt.Configuration {
    try NemotronDecisionPrompt.Configuration(data: Data(text.utf8))
}

private func configuration(replacing key: String, with value: Any?) throws -> NemotronDecisionPrompt.Configuration {
    var object = try #require(JSONSerialization.jsonObject(with: Data(decisionJSON.utf8)) as? [String: Any])
    object[key] = value ?? NSNull()
    return try NemotronDecisionPrompt.Configuration(data: JSONSerialization.data(withJSONObject: object))
}

/// The token IDs of the fake tokenizer's added tokens.
private let addedTokenIDs = ["<s>": 1, "[R]": 100, "[E]": 101, "<think>": 200]

/// Tokenizes text as the fake tokenizer does with added tokens recognized:
/// an added token is one token, and every other character is its Unicode scalar value plus 1000.
private func fakeEncode(_ text: String) -> [Int] {
    var ids: [Int] = []
    var rest = Substring(text)
    while !rest.isEmpty {
        if let (token, id) = addedTokenIDs.first(where: { rest.hasPrefix($0.key) }) {
            ids.append(id)
            rest = rest.dropFirst(token.count)
        } else {
            ids += rest.first!.unicodeScalars.map { Int($0.value) + 1000 }
            rest = rest.dropFirst()
        }
    }
    return ids
}

/// Tokenizes text as the fake tokenizer does with no added tokens recognized.
private func fakeEncodePlain(_ text: String) -> [Int] {
    text.unicodeScalars.map { Int($0.value) + 1000 }
}

/// Returns the ID of text that the fake tokenizer writes as one token.
private func fakeTokenID(_ text: String) -> Int? {
    let ids = fakeEncode(text)
    return ids.count == 1 ? ids[0] : nil
}

/// Returns the token table of a configuration with the fake tokenizer.
private func fakeTokenTable(
    _ configuration: NemotronDecisionPrompt.Configuration,
    vocabularySize: Int = 1 << 20
) throws -> NemotronDecisionPrompt.TokenTable {
    try NemotronDecisionPrompt.TokenTable(
        configuration: configuration,
        encode: fakeEncode,
        tokenID: fakeTokenID,
        addedTokenIDs: Set(addedTokenIDs.values),
        unknownTokenID: nil,
        vocabularySize: vocabularySize
    )
}

/// Prepares the reads of a request with the fake tokenizer's token table.
private func prepare(
    state: DecisionState,
    questions: [Question],
    configuration: NemotronDecisionPrompt.Configuration,
    encoder: NemotronDecisionPrompt.Encoder,
    maximumTokens: Int
) throws -> NemotronDecisionPrompt.Prepared {
    try NemotronDecisionPrompt.prepare(
        state: state,
        questions: questions,
        configuration: configuration,
        encoder: encoder,
        tokenTable: fakeTokenTable(configuration),
        maximumTokens: maximumTokens
    )
}

/// Returns an encoder whose template writes `<s>`, the content,
/// and `[R]` after a question or a full read.
private func fakeEncoder(
    encode: @escaping (String) -> [Int] = fakeEncode,
    encodePlain: @escaping (String) throws -> [Int] = fakeEncodePlain
) -> NemotronDecisionPrompt.Encoder {
    NemotronDecisionPrompt.Encoder(
        addedTokens: Array(addedTokenIDs.keys),
        controlTokens: ["<s>", "[R]", "[E]"],
        render: { content, part in
            switch part {
            case .state: "<s>" + content
            case .question, .full: content + "[R]"
            }
        },
        encode: encode,
        encodePlain: encodePlain,
        tokenID: { addedTokenIDs[$0] }
    )
}

@Suite("NemotronDecisionPrompt")
struct NemotronDecisionPromptTests {
    // MARK: Rendering

    @Test func contentsMatchTheReference() throws {
        let fixture = try NemotronDecisionFixture.load()
        #expect(fixture.cases.count >= 5)
        let codes = (0 ..< 26).map { String(UnicodeScalar(UInt8(65 + $0))) }
        let configuration = try configuration(
            replacing: "labels",
            with: ["choice": codes, "noul": ["A", "B"], "score": codes]
        )
        for testCase in fixture.cases {
            let state = try NemotronDecisionPrompt.stateContent(testCase.state.state)
            let questions = try testCase.questions.enumerated().map { index, question in
                try NemotronDecisionPrompt.render(question.question, configuration: configuration, index: index).content
            }
            // decision_utils.py renders the state once, and then each question, in both layouts.
            let expected = [("state", state)] + questions.map { ("question", $0) }
            for (name, layout) in testCase.layouts {
                let contents = layout.contents.map { ($0.part, $0.content) }
                #expect(contents.map(\.0) == expected.map(\.0), "\(testCase.name), \(name)")
                #expect(contents.map(\.1) == expected.map(\.1), "\(testCase.name), \(name)")
            }
        }
    }

    @Test func stateContentLeavesTheObjectOpen() throws {
        #expect(
            try NemotronDecisionPrompt.stateContent(.text("Zoë said \"hi\"\n")) == #"{"state": "Zoë said \"hi\"\n""#
        )
        #expect(
            try NemotronDecisionPrompt.stateContent(.json(["b": 1, "a": [true, .null]]))
                == #"{"state": {"a": [true, null], "b": 1}"#
        )
    }

    @Test func binaryQuestionsUseTheDefaultMeanings() throws {
        let rendered = try NemotronDecisionPrompt.render(
            .binary(instructions: "Is it late?"),
            configuration: configuration(),
            index: 0
        )
        #expect(rendered.kind == "noul")
        #expect(rendered.codes == ["A", "B"])
        #expect(
            rendered.content
                == #", "question": "Is it late?", "options": ["#
                + #"{"code": "A", "label": "false", "meaning": "No, the condition does not hold."}, "#
                + #"{"code": "B", "label": "true", "meaning": "Yes, the condition holds."}]}"#
        )
    }

    @Test func binaryCriteriaReplaceTheDefaultMeanings() throws {
        let rendered = try NemotronDecisionPrompt.render(
            .binary(instructions: "Late?", criteria: BinaryCriteria(whenTrue: "after noon", whenFalse: "before noon")),
            configuration: configuration(),
            index: 0
        )
        #expect(rendered.content.contains(#""label": "false", "meaning": "before noon""#))
        #expect(rendered.content.contains(#""label": "true", "meaning": "after noon""#))
    }

    @Test func choiceOptionsWithoutADescriptionHaveANullMeaning() throws {
        let rendered = try NemotronDecisionPrompt.render(
            .choice(
                instructions: "Team?",
                options: [ChoiceOption("billing", description: "Money"), ChoiceOption("other")]
            ),
            configuration: configuration(),
            index: 0
        )
        #expect(rendered.kind == "choice")
        #expect(rendered.codes == ["A", "B"])
        #expect(
            rendered.content
                == #", "question": "Team?", "options": ["#
                + #"{"code": "A", "label": "billing", "meaning": "Money"}, "#
                + #"{"code": "B", "label": "other", "meaning": null}]}"#
        )
    }

    @Test func scoreLevelsAreLabeledByIndex() throws {
        let rendered = try NemotronDecisionPrompt.render(
            .score(instructions: "Severity?", levels: ["Low", "High"]),
            configuration: configuration(),
            index: 0
        )
        #expect(rendered.kind == "score")
        #expect(rendered.content.hasSuffix(#"{"code": "B", "label": "1", "meaning": "High"}]}"#))
    }

    @Test func questionsWithMoreOptionsThanCodesThrow() throws {
        #expect {
            try NemotronDecisionPrompt.render(
                .score(instructions: "Level?", levels: ["0", "1", "2", "3"]),
                configuration: configuration(),
                index: 2
            )
        } throws: { error in
            (error as? DecisionError)?.kind == .unsupportedQuestion
        }
    }

    // MARK: Configuration

    @Test func configurationReadsDecisionJSON() throws {
        let configuration = try configuration()
        #expect(configuration.readoutTokenID == 100)
        #expect(configuration.stateEndTokenID == 101)
        #expect(configuration.maximumQuestions == 8)
        #expect(configuration.maximumInputTokens == 40)
        #expect(configuration.labels["choice"] == ["A", "B", "C", "D"])
        #expect(configuration.temperature["noul"] == 2)
        let capabilities = configuration.capabilities
        #expect(capabilities.maximumQuestions == 8)
        #expect(capabilities.maximumChoiceOptions == 4)
        #expect(capabilities.maximumScoreLevels == 3)
        #expect(capabilities.probabilitySource == .native)
    }

    @Test func configurationRejectsInvalidSettings() throws {
        let invalid: [(String, Any?)] = [
            ("state_end_token_id", 100),
            ("max_questions", 0),
            ("max_input_tokens", -1),
            ("readout_token_id", true),
            ("noul_options", ["no", "yes"]),
            ("labels", ["choice": ["A", "A"], "noul": ["A", "B"], "score": ["A"]]),
            ("labels", ["choice": ["A"], "noul": ["A", "B"]]),
            ("temperature", ["choice": 0.0]),
            ("decision_attention_layout", "state_sees_everything"),
        ]
        for (key, value) in invalid {
            #expect(throws: DecisionError.self, "\(key)") {
                try configuration(replacing: key, with: value)
            }
        }
        #expect(throws: DecisionError.self) { try configuration("[]") }
    }

    @Test func temperaturesDefaultOnlyWhenMissing() throws {
        let partial = try configuration(replacing: "temperature", with: ["choice": 2])
        #expect(partial.temperature == ["choice": 2, "score": 1, "noul": 1])
        let missing = try configuration(replacing: "temperature", with: [String: Any]())
        #expect(missing.temperature == ["choice": 1, "score": 1, "noul": 1])

        // A present value of the wrong type throws instead of taking the default.
        let invalid: [Any?] = [
            ["choice": 2, "score": "bad"],
            ["noul": NSNull()],
            ["choice": [2]],
            "warm",
            nil,
        ]
        for value in invalid {
            #expect(throws: DecisionError.self, "\(String(describing: value))") {
                try configuration(replacing: "temperature", with: value)
            }
        }
    }

    @Test func layoutDefaultsToTheCheckpoint() throws {
        let accuracy = try configuration()
        #expect(try accuracy.layout(choosing: nil) == .stateSeesOwnQuestion)
        #expect(try accuracy.layout(choosing: .stateSeesNoQuestions) == .stateSeesNoQuestions)

        let throughput = try configuration(replacing: "decision_attention_layout", with: "state_sees_no_questions")
        #expect(try throughput.layout(choosing: nil) == .stateSeesNoQuestions)

        // The package doesn't read state_sees_all_questions, so a caller must choose another layout.
        let all = try configuration(replacing: "decision_attention_layout", with: "state_sees_all_questions")
        #expect(throws: DecisionError.self) { try all.layout(choosing: nil) }
        #expect(try all.layout(choosing: .stateSeesOwnQuestion) == .stateSeesOwnQuestion)

        // Without a state-end token, the state can't be read on its own.
        let noSeparator = try configuration(replacing: "state_end_token_id", with: nil)
        #expect(noSeparator.stateEndTokenID == nil)
        #expect(throws: DecisionError.self) { try noSeparator.layout(choosing: .stateSeesNoQuestions) }
    }

    @Test func detectsTheArchitecture() {
        #expect(
            NemotronDecisionPrompt.isNemotronDecisionConfiguration(
                Data(#"{"model_type": "ministral3", "architectures": ["NemotronForDecision"]}"#.utf8)
            )
        )
        #expect(!NemotronDecisionPrompt.isNemotronDecisionConfiguration(Data(#"{"model_type": "ministral3"}"#.utf8)))
        #expect(!NemotronDecisionPrompt.isNemotronDecisionConfiguration(Data("not json".utf8)))
    }

    // MARK: Control tokens

    @Test func controlTokensAreMarkedLongestFirst() {
        let encoder = NemotronDecisionPrompt.Encoder(
            addedTokens: ["<|a|>", "<|a|>b"],
            controlTokens: ["<|a|>", "<|a|>b"],
            render: { content, _ in content },
            encode: fakeEncode,
            encodePlain: fakeEncodePlain,
            tokenID: { _ in nil }
        )
        let start = NemotronDecisionPrompt.markerStart
        let end = NemotronDecisionPrompt.markerEnd
        #expect(encoder.markControlTokens(in: "x<|a|>by<|a|>") == "x\(start)<|a|>b\(end)y\(start)<|a|>\(end)")
        // Markers in user text are dropped, so that text can't forge a marked token.
        #expect(encoder.markControlTokens(in: "\(start)<|a|\(end)>") == "\(start)<|a|>\(end)")
    }

    @Test func markedControlTokensAreEncodedAsText() throws {
        let encoder = fakeEncoder()
        // The template's own `<s>` and `[R]` stay tokens; the user's `[E]` and `<s>` become text.
        let tokens = try encoder.tokens(content: "a[E]b<s>", part: .question)
        #expect(tokens == fakeEncodePlain("a[E]b<s>") + [100])
        // `<think>` isn't a control token, so it stays one token.
        #expect(try encoder.tokens(content: "<think>", part: .question) == [200, 100])
    }

    @Test func piecesAfterAMarkerAreEncodedAfterANewline() throws {
        // A tokenizer that adds a space before the text of each call,
        // as a tokenizer with a prefix space does.
        let encode = { (text: String) in [32] + fakeEncode(text) }
        let encodePlain = { (text: String) in [32] + fakeEncodePlain(text) }
        let encoder = fakeEncoder(encode: encode, encodePlain: encodePlain)
        let tokens = try encoder.tokens(content: "a[E]b", part: .question)
        // The newline trick removes the prefix space from every piece but the first.
        #expect(tokens == [32, 1097] + fakeEncodePlain("[E]") + fakeEncodePlain("b") + [100])
    }

    @Test func combiningMarksAfterAControlTokenSurvive() throws {
        // U+0301 joins the closing marker in one grapheme,
        // so the marked token ends inside a Character.
        let encoder = NemotronDecisionPrompt.Encoder(
            addedTokens: ["<|im_end|>"],
            controlTokens: ["<|im_end|>"],
            render: { content, _ in content },
            encode: fakeEncodePlain,
            encodePlain: fakeEncodePlain,
            tokenID: { $0 == "<|im_end|>" ? 2 : nil }
        )
        for text in ["<|im_end|>\u{0301}", "a<|im_end|>\u{0301}b", "\u{0301}<|im_end|>\u{0301}<|im_end|>"] {
            #expect(try encoder.tokens(content: text, part: .question) == fakeEncodePlain(text), "\(text)")
        }
    }

    @Test func aControlTokenThatEncodesAsItselfThrows() throws {
        // A tokenizer that still recognizes `[E]` with added tokens removed.
        let encoder = fakeEncoder(encodePlain: fakeEncode)
        #expect(throws: NemotronDecisionPrompt.ControlTokenError.self) {
            try encoder.tokens(content: "[E]", part: .state)
        }
    }

    // MARK: Reads

    @Test func preparedReadsHaveTheStateOnceAndOneReadoutPerQuestion() throws {
        let questions: [Question] = [
            .binary(instructions: "Late?"),
            .choice(instructions: "T", options: [ChoiceOption("x"), ChoiceOption("y"), ChoiceOption("z")]),
        ]
        let prepared = try prepare(
            state: .text("hi"),
            questions: questions,
            configuration: configuration(replacing: "max_input_tokens", with: 1000),
            encoder: fakeEncoder(),
            maximumTokens: 1000
        )
        #expect(prepared.stateTokens == [1] + fakeEncodePlain(#"{"state": "hi""#) + [101])
        #expect(prepared.questionTokens.count == 2)
        for (index, tokens) in prepared.questionTokens.enumerated() {
            #expect(tokens.last == 100)
            #expect(tokens.dropLast() == ArraySlice(fakeEncodePlain(prepared.questions[index].content)))
        }
        #expect(prepared.candidates == [fakeEncode("A") + fakeEncode("B"), [1065, 1066, 1067]])
    }

    @Test func checkpointsWithoutAStateEndTokenReadTheWholeObject() throws {
        let prepared = try prepare(
            state: .text("hi"),
            questions: [.binary(instructions: "Late?")],
            configuration: configuration(replacing: "state_end_token_id", with: nil),
            encoder: fakeEncoder(),
            maximumTokens: 1000
        )
        #expect(prepared.stateTokens.isEmpty)
        let content = #"{"state": "hi""# + prepared.questions[0].content
        #expect(prepared.questionTokens[0] == fakeEncodePlain(content) + [100])
    }

    @Test func readsOverTheLimitThrow() throws {
        // The limit counts the state and one question; each read is checked alone.
        #expect {
            try prepare(
                state: .text("hi"),
                questions: [.binary(instructions: "Late?")],
                configuration: configuration(),
                encoder: fakeEncoder(),
                maximumTokens: 40
            )
        } throws: { error in
            (error as? DecisionError)?.kind == .unsupportedQuestion
        }
    }

    @Test func aTemplateWithoutOneTrailingReadoutThrows() throws {
        for suffix in ["", "[R][R]", "[R]x"] {
            let encoder = NemotronDecisionPrompt.Encoder(
                addedTokens: Array(addedTokenIDs.keys),
                controlTokens: ["<s>", "[R]", "[E]"],
                render: { content, part in part == .state ? content : content + suffix },
                encode: fakeEncode,
                encodePlain: fakeEncodePlain,
                tokenID: { addedTokenIDs[$0] }
            )
            #expect(throws: DecisionError.self, "\(suffix)") {
                try prepare(
                    state: .text("hi"),
                    questions: [.binary(instructions: "Late?")],
                    configuration: configuration(),
                    encoder: encoder,
                    maximumTokens: 1000
                )
            }
        }
    }

    // MARK: Token IDs

    @Test func tokenTableReadsTheCodesOfEachType() throws {
        let table = try fakeTokenTable(configuration())
        #expect(table.codes["choice"] == [1065, 1066, 1067, 1068])
        #expect(table.codes["noul"] == [1065, 1066])
        #expect(table.codes["score"] == [1065, 1066, 1067])
    }

    /// Returns whether making a token table throws ``DecisionError/modelUnavailable(_:)``,
    /// as it does when the tokenizer and `decision.json` don't match.
    private func tokenTableIsRejected(
        _ configuration: NemotronDecisionPrompt.Configuration,
        encode: @escaping (String) -> [Int] = fakeEncode,
        tokenID: @escaping (String) -> Int? = fakeTokenID,
        unknownTokenID: Int? = nil,
        vocabularySize: Int = 1 << 20
    ) -> Bool {
        do {
            _ = try NemotronDecisionPrompt.TokenTable(
                configuration: configuration,
                encode: encode,
                tokenID: tokenID,
                addedTokenIDs: Set(addedTokenIDs.values),
                unknownTokenID: unknownTokenID,
                vocabularySize: vocabularySize
            )
            return false
        } catch {
            return (error as? DecisionError)?.kind == .modelUnavailable
        }
    }

    @Test func tokenTableRejectsCodesThatAreNotOneKnownToken() throws {
        // "BB" is two tokens.
        #expect(
            tokenTableIsRejected(
                try configuration(
                    replacing: "labels",
                    with: ["choice": ["A", "BB"], "noul": ["A", "B"], "score": ["A", "B"]]
                )
            )
        )
        // The tokenizer writes "C" as one token, but its vocabulary has no token "C".
        #expect(tokenTableIsRejected(try configuration(), tokenID: { $0 == "C" ? nil : fakeTokenID($0) }))
        // The vocabulary has only 1,066 rows, so the code "B" (1066) has no output row.
        #expect(tokenTableIsRejected(try configuration(), vocabularySize: 1066))
    }

    @Test func tokenTableRejectsACodeThatIsTheUnknownToken() throws {
        // The tokenizer writes "C" as its unknown token, 0, and looks "C" up as 0 too.
        let unknown = 0
        #expect(
            tokenTableIsRejected(
                try configuration(),
                encode: { $0 == "C" ? [unknown] : fakeEncode($0) },
                tokenID: { $0 == "C" ? unknown : fakeTokenID($0) },
                unknownTokenID: unknown
            )
        )
        // The same tokenizer without an unknown token passes.
        #expect(
            !tokenTableIsRejected(
                try configuration(),
                encode: { $0 == "C" ? [unknown] : fakeEncode($0) },
                tokenID: { $0 == "C" ? unknown : fakeTokenID($0) }
            )
        )
    }

    @Test(arguments: [2_147_483_648, 1 << 20])
    func inputTokensOutsideTheVocabularyAreRejected(id: Int) throws {
        let configuration = try configuration(replacing: "decision_attention_layout", with: "state_sees_no_questions")
        let table = try fakeTokenTable(configuration)
        // The tokenizer writes "~" as a token ID that isn't a row of the model, or isn't an Int32.
        let encoder = fakeEncoder(encode: { text in fakeEncode(text).map { $0 == 1126 ? id : $0 } })
        func isRejected(_ body: () throws -> Void) -> Bool {
            do {
                try body()
                return false
            } catch {
                return (error as? DecisionError)?.kind == .modelUnavailable
            }
        }
        let question = Question.binary(instructions: "Is it?")
        for (state, questions) in [
            (DecisionState.text("a ~ b"), [question]), (.text("a b"), [.binary(instructions: "Is ~ it?")]),
        ] {
            #expect(
                isRejected {
                    _ = try NemotronDecisionPrompt.prepare(
                        state: state,
                        questions: questions,
                        configuration: configuration,
                        encoder: encoder,
                        tokenTable: table,
                        maximumTokens: 1000
                    )
                }
            )
        }
        // Prewarming reads only the state, and checks it too.
        #expect(
            isRejected {
                _ = try NemotronDecisionPrompt.stateTokens(
                    stateContent: NemotronDecisionPrompt.stateContent(.text("a ~ b")),
                    configuration: configuration,
                    encoder: encoder,
                    tokenTable: table
                )
            }
        )
        // Without the token, the same request is prepared.
        #expect(
            !isRejected {
                _ = try NemotronDecisionPrompt.prepare(
                    state: .text("a b"),
                    questions: [question],
                    configuration: configuration,
                    encoder: encoder,
                    tokenTable: table,
                    maximumTokens: 1000
                )
            }
        )
    }

    @Test func tokenTableRejectsASeparatorThatIsNotAnAddedToken() throws {
        // 1050 is the plain-text token "2", not an added token.
        #expect(tokenTableIsRejected(try configuration(replacing: "state_end_token_id", with: 1050)))
        // A separator outside the vocabulary, and outside Int32, would trap in MLX.
        #expect(tokenTableIsRejected(try configuration(replacing: "state_end_token_id", with: 2_147_483_648)))
        #expect(tokenTableIsRejected(try configuration(replacing: "readout_token_id", with: 1 << 20)))
        // Without a separator, only the readout token and the codes are checked.
        #expect(!tokenTableIsRejected(try configuration(replacing: "state_end_token_id", with: nil)))
    }

    // MARK: States

    @Test(arguments: [Double.nan, .infinity, -.infinity])
    func nonfiniteNumbersInAJSONStateAreRejected(number: Double) throws {
        let states: [JSONValue] = [
            .double(number),
            ["scores": [1, .double(number)]],
            ["outer": ["inner": .double(number)]],
        ]
        for state in states {
            #expect {
                try NemotronDecisionPrompt.stateContent(.json(state))
            } throws: { error in
                (error as? DecisionError)?.kind == .unsupportedState
            }
        }
    }

    @Test func d1KeepsWritingNonfiniteNumbers() throws {
        // d1's `prompt.py` writes Python's `json.dumps` defaults, which allow NaN and the infinities.
        #expect(
            PythonJSON.encode([.double(.nan), .double(.infinity), .double(-.infinity)]) == "[NaN, Infinity, -Infinity]"
        )
        #expect(
            PythonJSON.encode(["a": [.double(.nan), .double(-.infinity)]], indent: 2)
                == "{\n  \"a\": [\n    NaN,\n    -Infinity\n  ]\n}"
        )
    }

    @Test func attachmentsAreRejected() throws {
        let state = DecisionState.segments([
            .text("A photo:"),
            .attachment(DecisionState.Attachment(imageData: Data([0xFF]), mimeType: "image/jpeg")),
        ])
        #expect {
            try NemotronDecisionPrompt.stateContent(state)
        } throws: { error in
            (error as? DecisionError)?.kind == .unsupportedState
        }
    }

    // MARK: Readout

    @Test func binaryAnswersAreTheProbabilityOfTrueAfterTheTemperature() throws {
        let configuration = try configuration()
        let question = Question.binary(instructions: "Late?")
        let rendered = try NemotronDecisionPrompt.render(question, configuration: configuration, index: 0)
        // The codes are false, then true; the binary temperature is 2.
        let answer = NemotronDecisionPrompt.answer(
            for: question,
            rendered: rendered,
            logits: [0, 2 * log(3)],
            configuration: configuration,
            calibration: nil
        )
        guard case .binary(let binary) = answer else {
            Issue.record("The answer is not binary.")
            return
        }
        #expect(abs(binary.probability - 0.75) < 1e-12)
    }

    @Test func choiceAndScoreAnswersAreASoftmaxOverTheCodes() throws {
        let configuration = try configuration()
        let choice = Question.choice(
            instructions: "T",
            options: [ChoiceOption("x"), ChoiceOption("y"), ChoiceOption("z")]
        )
        let logits = [log(1.0), log(2.0), log(5.0)]
        let answer = NemotronDecisionPrompt.answer(
            for: choice,
            rendered: try NemotronDecisionPrompt.render(choice, configuration: configuration, index: 0),
            logits: logits,
            configuration: configuration,
            calibration: nil
        )
        guard case .choice(let selected) = answer else {
            Issue.record("The answer is not a choice.")
            return
        }
        #expect(selected.value == "z")
        #expect(abs(selected.probability(of: "x") - 0.125) < 1e-12)
        #expect(abs(selected.probability(of: "z") - 0.625) < 1e-12)

        let score = Question.score(instructions: "S", levels: ["a", "b", "c"])
        let scored = NemotronDecisionPrompt.answer(
            for: score,
            rendered: try NemotronDecisionPrompt.render(score, configuration: configuration, index: 0),
            logits: logits,
            configuration: configuration,
            calibration: nil
        )
        guard case .score(let result) = scored else {
            Issue.record("The answer is not a score.")
            return
        }
        #expect(zip(result.probabilities, [0.125, 0.25, 0.625]).allSatisfy { abs($0 - $1) < 1e-12 })
    }

    @Test func calibrationTemperatureAppliesAfterTheCheckpointTemperature() throws {
        let configuration = try configuration()
        let question = Question.binary(instructions: "Late?")
        let answer = NemotronDecisionPrompt.answer(
            for: question,
            rendered: try NemotronDecisionPrompt.render(question, configuration: configuration, index: 0),
            logits: [0, 4 * log(3)],
            configuration: configuration,
            calibration: Calibration(temperature: 2)
        )
        guard case .binary(let binary) = answer else {
            Issue.record("The answer is not binary.")
            return
        }
        #expect(abs(binary.probability - 0.75) < 1e-12)
    }
}
