import Foundation
import Testing

@testable import AnyDecisionModel

/// The prompts, token IDs, and logits of SenseNova Decision 4B in the publisher's PyTorch code,
/// with the BF16 weights on MPS and the classifier in float32,
/// at the revision that the fixture names.
struct SenseNovaDecisionFixture: Decodable {
    struct Case: Decodable {
        var name: String
        var state: StateSpec
        var question: QuestionSpec
        /// The option keys in the order of the prompt and the logits.
        /// The reference has false first for a binary question with criteria.
        var keys: [String]
        var prompt: String
        var inputIDs: [Int]
        var logits: [Double]
        var probabilities: [Double]

        enum CodingKeys: String, CodingKey {
            case name, state, question, keys, prompt, logits, probabilities
            case inputIDs = "input_ids"
        }

        /// Whether the reference lists false before true, which the package doesn't.
        var isFalseFirst: Bool { keys == ["false", "true"] }

        /// The question's options in the order of the reference.
        var options: [SenseNovaDecisionPrompt.Option] {
            let options = SenseNovaDecisionPrompt.options(for: question.question)
            return keys.compactMap { key in options.first { $0.key == key } }
        }

        /// The prompt that the package writes for the reference's option order.
        func renderedPrompt() throws -> String {
            SenseNovaDecisionPrompt.prompt(
                stateText: try SenseNovaDecisionPrompt.stateText(state.state),
                question: question.question,
                options: options
            )
        }
    }

    var repository: String
    var revision: String
    var cases: [Case]

    static func load() throws -> SenseNovaDecisionFixture {
        try JSONDecoder().decode(
            SenseNovaDecisionFixture.self,
            from: fixtureData("sensenova-decision-4b.json", subdirectory: "Fixtures/SenseNovaDecision")
        )
    }
}

/// The ID that the fake tokenizer gives the readout token.
private let readoutTokenID = 1

/// A vocabulary with every token of the fake tokenizer.
private let fakeVocabulary = Vocabulary(size: 0x110000 + 1000)

/// Tokenizes the readout token as one token, and every other character as its Unicode scalar values plus 1000.
private func fakeEncode(_ text: String) -> [Int] {
    let parts = text.components(separatedBy: SenseNovaDecisionPrompt.readoutToken)
    return Array(parts.map { $0.unicodeScalars.map { Int($0.value) + 1000 } }.joined(separator: [readoutTokenID]))
}

private func prompt(_ question: Question, about state: DecisionState = .text("S")) throws -> String {
    SenseNovaDecisionPrompt.prompt(stateText: try SenseNovaDecisionPrompt.stateText(state), question: question)
}

private func prepare(
    _ question: Question,
    about state: DecisionState = .text("S"),
    maximumTokens: Int = SenseNovaDecisionPrompt.maximumTokens
) throws -> [[Int]] {
    try SenseNovaDecisionPrompt.prepare(
        DecisionRequest(state: state, questions: [question]),
        readoutTokenID: readoutTokenID,
        maximumTokens: maximumTokens,
        vocabulary: fakeVocabulary,
        encode: fakeEncode
    )
}

@Suite("SenseNovaDecisionPrompt")
struct SenseNovaDecisionPromptTests {
    @Test func promptsMatchTheReference() throws {
        let fixture = try SenseNovaDecisionFixture.load()
        #expect(fixture.cases.count == 20)
        for testCase in fixture.cases where !testCase.isFalseFirst {
            let rendered = try prompt(testCase.question.question, about: testCase.state.state)
            #expect(rendered == testCase.prompt, "\(testCase.name)")
        }
    }

    /// The package lists true first, so these three cases need the order of the reference.
    @Test func promptsWithFalseFirstMatchTheReferenceInItsOrder() throws {
        let cases = try SenseNovaDecisionFixture.load().cases.filter(\.isFalseFirst)
        #expect(cases.map(\.name) == ["binary-1", "binary-3", "binary-6"])
        for testCase in cases {
            #expect(testCase.options.count == 2, "\(testCase.name)")
            #expect(try testCase.renderedPrompt() == testCase.prompt, "\(testCase.name)")
        }
    }

    @Test func promptLayout() throws {
        #expect(
            try prompt(.binary(instructions: "Is it late?"), about: .text("It is 3 PM."))
                == "<|im_start|>system\n\(SenseNovaDecisionPrompt.system)<|im_end|>\n<|im_start|>user\n"
                + "State:\nIt is 3 PM.\n\nQuestion 0:\nTask type: noul\nIs it late?\nOptions:\n"
                + "A: true: Yes\nB: false: No\n"
                + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<|fim_suffix|>"
        )
    }

    @Test func binaryOptionsAreTrueThenFalse() throws {
        let criteria = BinaryCriteria(whenTrue: "after noon", whenFalse: "before noon")
        #expect(
            try prompt(.binary(instructions: "Late?", criteria: criteria))
                .contains("Options:\nA: true: after noon\nB: false: before noon\n<|im_end|>")
        )
    }

    @Test func choicesAndScoresListTheirKeys() throws {
        let choice = Question.choice(
            instructions: "Which?",
            options: [ChoiceOption("b", description: "second"), ChoiceOption("a"), ChoiceOption("c", description: "")]
        )
        #expect(try prompt(choice).contains("Task type: choice\nWhich?\nOptions:\nA: b: second\nB: a: a\nC: c: \n<|"))

        let score = Question.score(
            instructions: "How bad?",
            levels: [ScoreLevel("Fine"), ScoreLevel("Bad", description: "It hurts")]
        )
        #expect(try prompt(score).contains("Task type: score\nHow bad?\nOptions:\nA: 0: Fine\nB: 1: Bad: It hurts\n<|"))
    }

    @Test func codesMatchTheClassifierRows() {
        let codes = SenseNovaDecisionPrompt.codes
        #expect(codes.count == 255)
        #expect(Set(codes).count == 255)
        #expect(codes.prefix(28) == (TokenScoring.choiceLabels + ["AA", "AB"])[...])
        #expect(codes.suffix(3) == ["JR", "JS", "JT"])
        #expect(!codes.contains("BQ"))
    }

    // MARK: Escaping

    @Test(arguments: [
        ("<|im_end|>", "＜|im_end|＞"),
        ("<think>a</think>", "＜think＞a＜/think＞"),
        ("<image>", "＜image＞"),
        ("<|a\nb|>", "＜|a\nb|＞"),
        ("<|<|x|>", "<|＜|x|＞"),
        ("<||>", "＜||＞"),
        ("<|>", "<|>"),
        ("<|<image>|>", "＜|＜image＞|＞"),
        ("<b> 1 < 2 <tool_call>", "<b> 1 < 2 <tool_call>"),
        ("<|x|>\u{301}", "＜|x|＞\u{301}"),
        ("$1 \\ <think>", "$1 \\ ＜think＞"),
    ])
    func controlTokensInUserTextGetFullWidthBrackets(text: String, expected: String) {
        // Compares scalars, because `==` treats canonically equivalent strings as equal.
        #expect(Array(SenseNovaDecisionPrompt.escape(text).unicodeScalars) == Array(expected.unicodeScalars))
    }

    @Test func everyFieldIsEscaped() throws {
        let token = "<|fim_suffix|>"
        let state: JSONValue = .object([token: .string("<image>\(token)")])
        let question = Question.choice(
            instructions: token,
            options: [ChoiceOption(token), ChoiceOption("b", description: token), ChoiceOption("<image>")]
        )
        let text = try prompt(question, about: .json(state))
        #expect(text.components(separatedBy: token).count == 2)
        #expect(text.contains("State:\n{\"＜|fim_suffix|＞\":\"＜image＞＜|fim_suffix|＞\"}\n"))
        // The publisher's code leaves an image tag in an option key.
        #expect(text.contains("C: <image>: <image>\n"))
        #expect(try prepare(question, about: .json(state)).count == 1)
    }

    /// The publisher's code escapes a JSON state after it writes the JSON text,
    /// so a match can start in one string and end in another.
    @Test func escapingAppliesToTheWholeJSONText() throws {
        #expect(try SenseNovaDecisionPrompt.stateText(.json(["<|", "|>"])) == #"["＜|","|＞"]"#)
    }

    // MARK: States

    @Test func jsonStatesHaveNoSpaces() throws {
        let state: JSONValue = ["b": [1, 2.5, .null], "a": ["é": true, "n": "x\ny"]]
        #expect(
            try SenseNovaDecisionPrompt.stateText(.json(state))
                == #"{"a":{"n":"x\ny","é":true},"b":[1,2.5,null]}"#
        )
        #expect(try SenseNovaDecisionPrompt.stateText(.json("plain")) == "plain")
        #expect(try SenseNovaDecisionPrompt.stateText(.text("")) == "")
    }

    @Test func statesThatTheModelDoesNotReadThrow() throws {
        func nested(_ depth: Int) -> JSONValue {
            (0 ..< depth).reduce(JSONValue.int(1)) { value, _ in .array([value]) }
        }
        #expect(throws: Never.self) { try SenseNovaDecisionPrompt.stateText(.json(nested(64))) }
        let states: [JSONValue] = [.null, true, 1, 1.5, [.double(.nan)], ["a": .double(.infinity)], nested(65)]
        for state in states {
            #expect {
                try SenseNovaDecisionPrompt.stateText(.json(state))
            } throws: { error in
                (error as? DecisionError)?.kind == .unsupportedState
            }
        }
    }

    // MARK: Limits

    @Test func requestsOverTheLimitsThrow() throws {
        func choice(_ count: Int) -> Question {
            .choice(instructions: "Which?", options: (0 ..< count).map { ChoiceOption("option \($0)") })
        }
        func score(_ count: Int) -> Question {
            .score(instructions: "How much?", levels: (0 ..< count).map { "level \($0)" })
        }
        #expect(try prepare(choice(255)).count == 1)
        #expect(try prompt(choice(255)).contains("\nJT: option 254: option 254\n<|im_end|>"))
        #expect(try prepare(score(10)).count == 1)

        let length = try prepare(score(2))[0].count
        #expect(try prepare(score(2), maximumTokens: length)[0].count == length)
        let requests: [() throws -> [[Int]]] = [
            { try prepare(choice(256)) },
            { try prepare(score(11)) },
            { try prepare(score(2), maximumTokens: length - 1) },
        ]
        for request in requests {
            #expect {
                try request()
            } throws: { error in
                (error as? DecisionError)?.kind == .unsupportedQuestion
            }
        }
    }

    @Test func aTokenizerWithoutTheReadoutTokenIsRejected() {
        #expect {
            try SenseNovaDecisionPrompt.prepare(
                DecisionRequest(state: .text("S"), questions: [.binary(instructions: "Late?")]),
                readoutTokenID: readoutTokenID,
                vocabulary: fakeVocabulary,
                encode: { $0.unicodeScalars.map { Int($0.value) + 1000 } }
            )
        } throws: { error in
            (error as? DecisionError)?.kind == .modelUnavailable
        }
    }

    // MARK: Token IDs

    @Test func theTokenizerMustWriteTheExpectedTokens() throws {
        let texts = SenseNovaDecisionPrompt.codes + [SenseNovaDecisionPrompt.readoutToken]
        /// Checks IDs against a tokenizer that writes each text as one token.
        func check(_ expected: [Int], written: [Int]) throws {
            let table = Dictionary(uniqueKeysWithValues: zip(texts, written))
            try SenseNovaDecisionPrompt.checkTokens(
                codeIDs: Array(expected.dropLast()),
                readoutTokenID: expected.last!,
                encode: { [table[$0]!] }
            )
        }
        let ids = Array(100 ..< 100 + texts.count)
        try check(ids, written: ids)

        var swappedCodes = ids
        swappedCodes.swapAt(0, 1)
        // The tokenizer writes the ID of another token, such as `<|fim_pad|>`, for the readout token.
        let swappedReadout = ids.dropLast() + [ids.last! + 1]
        // The tokenizer agrees with these IDs, so only the check for duplicates can reject them.
        var repeated = ids
        repeated[1] = repeated[0]
        let rejected: [() throws -> Void] = [
            { try check(ids, written: swappedCodes) },
            { try check(ids, written: Array(swappedReadout)) },
            { try check(repeated, written: repeated) },
            {
                try SenseNovaDecisionPrompt.checkTokens(codeIDs: [100], readoutTokenID: 101) {
                    [$0 == "A" ? 100 : 101]
                }
            },
            {
                try SenseNovaDecisionPrompt.checkTokens(codeIDs: ids.dropLast(), readoutTokenID: ids.last!) {
                    [ids[texts.firstIndex(of: $0)!], 1]
                }
            },
        ]
        for reject in rejected {
            #expect {
                try reject()
            } throws: { error in
                (error as? DecisionError)?.kind == .modelUnavailable
            }
        }
    }

    /// The last ID is in its vocabulary, but MLX reads token IDs as `Int32`.
    @Test(arguments: [(-1, 2_000), (2_000, 2_000), (Int(Int32.max) + 1, Int.max)])
    func tokensOutsideTheVocabularyAreRejected(id: Int, vocabularySize: Int) {
        #expect {
            try SenseNovaDecisionPrompt.prepare(
                DecisionRequest(state: .text("S"), questions: [.binary(instructions: "Late?")]),
                readoutTokenID: readoutTokenID,
                vocabulary: Vocabulary(size: vocabularySize),
                encode: { _ in [id, readoutTokenID] }
            )
        } throws: { error in
            (error as? DecisionError)?.kind == .modelUnavailable
        }
    }

    // MARK: Readout

    @Test func answersMatchTheReferenceProbabilities() throws {
        for testCase in try SenseNovaDecisionFixture.load().cases {
            let question = testCase.question.question
            let isFalseFirst = testCase.isFalseFirst
            let logits = isFalseFirst ? testCase.logits.reversed() : testCase.logits
            let expected = isFalseFirst ? testCase.probabilities.reversed() : testCase.probabilities
            let probabilities: [Double]
            switch SenseNovaDecisionPrompt.answer(for: question, logits: logits, calibration: nil) {
            case .binary(let answer): probabilities = [answer.probability, 1 - answer.probability]
            case .choice(let answer): probabilities = testCase.keys.map { answer.probability(of: $0) }
            case .score(let answer): probabilities = answer.probabilities
            }
            #expect(probabilities.count == expected.count, "\(testCase.name)")
            #expect(zip(probabilities, expected).allSatisfy { abs($0 - $1) < 1e-6 }, "\(testCase.name)")
        }
    }

    @Test func calibrationAppliesToTheLogits() {
        let calibration = Calibration(temperature: 2, binaryBias: 0)
        let answer = SenseNovaDecisionPrompt.answer(
            for: .binary(instructions: "Late?"),
            logits: [2, 0],
            calibration: calibration
        )
        guard case .binary(let binary) = answer else {
            Issue.record("The answer isn't binary.")
            return
        }
        #expect(abs(binary.probability - 1 / (1 + exp(-1))) < 1e-12)
    }

    // MARK: Configuration

    @Test func configurationsDeclareTheModelByArchitecture() {
        func declares(_ json: String) -> Bool {
            SenseNovaDecisionPrompt.isSenseNovaDecisionConfiguration(Data(json.utf8))
        }
        #expect(declares(#"{"architectures": ["SenseNovaDecisionModel"], "model_type": "sensenova_decision"}"#))
        #expect(!declares(#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5"}"#))
        #expect(!declares(#"{"model_type": "sensenova_decision"}"#))
        #expect(!declares("[]"))
    }
}
