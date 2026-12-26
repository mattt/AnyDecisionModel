import Testing

@testable import AnyDecisionModel

#if Llama
    @Suite("LlamaDecisionModel null characters")
    struct LlamaDecisionModelNullCharacterTests {
        /// Asks the questions about a state with a model that needs no download.
        private func decide(
            _ questions: [Question] = [.binary(instructions: "Is this urgent?")],
            about state: DecisionState = "ticket",
            systemPrompt: String = LlamaDecisionModel.defaultSystemPrompt
        ) async throws -> DecisionSession.Response {
            try await TinyLlamaModel.withFile(chatTemplate: TinyLlamaModel.chatML) { path in
                let model = LlamaDecisionModel(modelPath: path, gpuLayers: 0, systemPrompt: systemPrompt)
                defer { model.removeFromCache() }
                return try await DecisionSession(model: model, state: state).decide(questions)
            }
        }

        @Test(arguments: [
            DecisionState.text("I was charged\u{0} twice"),
            .segments([.text("I was charged"), .text("\u{0} twice")]),
            .json("I was charged\u{0} twice"),
        ])
        func rejectsState(state: DecisionState) async {
            await expectDecisionError(
                .unsupportedState(
                    "The state has a null character (U+0000), which ends a prompt early in llama.cpp. "
                        + "Remove or replace the character."
                )
            ) {
                try await decide(about: state)
            }
        }

        @Test(arguments: [
            Question.binary(instructions: "Is this\u{0} urgent?"),
            .binary(instructions: "Urgent?", criteria: BinaryCriteria(whenTrue: "today\u{0}", whenFalse: "later")),
            .choice(instructions: "Route.", options: [ChoiceOption("bill\u{0}ing"), ChoiceOption("sales")]),
            .choice(
                instructions: "Route.",
                options: [ChoiceOption("billing", description: "\u{0}payments"), ChoiceOption("sales")]
            ),
            .score(instructions: "How angry?", levels: ["Calm", "An\u{0}gry"]),
        ])
        func rejectsQuestion(question: Question) async {
            await expectDecisionError(
                .unsupportedQuestion(
                    index: 1,
                    reason: "The question has a null character (U+0000), which ends a prompt early in llama.cpp. "
                        + "Remove or replace the character."
                )
            ) {
                try await decide([.binary(instructions: "Is this urgent?"), question])
            }
        }

        @Test func rejectsSystemPrompt() async {
            await expectDecisionError(
                .unsupportedOption(
                    "The system prompt has a null character (U+0000), which ends a prompt early in llama.cpp. "
                        + "Remove or replace the character."
                )
            ) {
                try await decide(systemPrompt: "Decide.\u{0} Be brief.")
            }
        }

        @Test func acceptsEscapedCharacterInJSONObject() async throws {
            // The JSON text has the escape sequence `\u0000`, not the character.
            let response = try await decide(about: .json(["log": "I was charged\u{0} twice"]))
            #expect(try response.answers().count == 1)
        }

        @Test func choiceWithTooManyOptionsFailsWithoutSession() async throws {
            // A session checks the number of options, but a direct executor call doesn't.
            try await TinyLlamaModel.withFile(chatTemplate: TinyLlamaModel.chatML) { path in
                let model = LlamaDecisionModel(modelPath: path, gpuLayers: 0)
                defer { model.removeFromCache() }
                let options = (1 ... 27).map { ChoiceOption("option \($0)") }
                let request = DecisionRequest(
                    state: "ticket",
                    questions: [.choice(instructions: "Route.", options: options)]
                )
                var response = try await model.makeExecutor().decide(request)
                // A session that wraps the executor completes the response with this check.
                try response.complete(for: request.questions)
                #expect {
                    try response.decisions[0].answer
                } throws: { error in
                    (error as? DecisionError)?.kind == .invalidResponse
                }
            }
        }
    }
#endif
