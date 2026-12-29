import Foundation
import Testing

@testable import AnyDecisionModel

#if MLX
    import MLX
    import MLXLLM
    import MLXLMCommon
    import MLXNN

    // MARK: - Configuration

    @Suite("MLXDecisionModel SenseNova Decision configuration")
    struct MLXDecisionModelSenseNovaConfigurationTests {
        @Test func automaticFormatSelectsSenseNovaDecisionFromTheConfiguration() {
            let automatic = MLXDecisionModel(modelID: "model")
            #expect(
                automatic.resolvedFormat(declaresD1LFM2: false, declaresSenseNovaDecision: true) == .senseNovaDecision
            )
            #expect(automatic.resolvedFormat(declaresD1LFM2: false) == .standard)
        }

        @Test func capabilitiesStateTheLimits() {
            let capabilities = MLXDecisionModel(modelID: "model", promptFormat: .senseNovaDecision).capabilities
            #expect(capabilities.maximumQuestions == nil)
            #expect(capabilities.maximumChoiceOptions == 255)
            #expect(capabilities.maximumScoreLevels == 10)
            #expect(capabilities.supportedAttachmentKinds.isEmpty)
            #expect(capabilities.probabilitySource == .native)
        }

        @Test(arguments: [
            #"{"architectures": ["SenseNovaDecisionModel"], "num_classes": 255}"#,
            #"{"text_config": {"model_type": "qwen3_5_text"}, "num_classes": 2}"#,
            #"{"text_config": {"model_type": "qwen3_5_text"}}"#,
        ])
        func configurationsThatDoNotDescribeTheModelAreRejected(json: String) {
            #expect {
                _ = try SenseNovaDecisionResources.makeModel(configuration: Data(json.utf8))
            } throws: { error in
                (error as? DecisionError)?.kind == .modelUnavailable
            }
        }
    }

    // MARK: - Memory

    @Suite("SenseNova Decision memory limit")
    struct SenseNovaDecisionMemoryLimitTests {
        private func maximumTokens(workingSet: Int, weights: Int) throws -> Int {
            try SenseNovaDecisionResources.maximumTokens(
                workingSetBytes: workingSet,
                weightBytes: weights,
                feedForwardWidth: 9_216
            )
        }

        @Test func theLimitIsWhatFitsBesideTheWeights() throws {
            let fixed = 3 << 29
            let perToken = 7 * 9_216 * 4
            #expect(try maximumTokens(workingSet: 5_000 + fixed + 100 * perToken, weights: 5_000) == 100)
            #expect(try maximumTokens(workingSet: 5_000 + fixed + 100 * perToken - 1, weights: 5_000) == 99)
        }

        @Test(arguments: [0, 5 << 30, 13 << 29])
        func aDeviceThatIsTooSmallCannotRunTheModel(workingSet: Int) {
            #expect {
                _ = try maximumTokens(workingSet: workingSet, weights: 5 << 30)
            } throws: { error in
                guard let error = error as? DecisionError else { return false }
                return error.kind == .modelUnavailable && error.message.contains("4-bit")
            }
        }
    }

    // MARK: - Tiny model

    /// The `config.json` of ``tinyModel()``.
    private let tinyConfiguration = """
        {
          "architectures": ["SenseNovaDecisionModel"], "model_type": "sensenova_decision", "num_classes": 255,
          "option_code_token_ids": \(Array(0 ..< 255)), "readout_token_id": 255,
          "text_config": {
            "model_type": "qwen3_5_text", "hidden_size": 64, "num_hidden_layers": 4,
            "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
            "full_attention_interval": 2, "rms_norm_eps": 1e-6, "vocab_size": 97,
            "max_position_embeddings": 4096, "tie_word_embeddings": true,
            "rope_parameters": {
              "rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
              "mrope_interleaved": true, "mrope_section": [3, 3, 2]
            }
          }
        }
        """

    /// A Qwen3.5 text model with random weights and a 255-row classifier,
    /// whose second and fourth layers have full attention.
    private func tinyModel() throws -> any LanguageModel {
        // Other tests run at the same time, so this doesn't use the global random state.
        return try withRandomState(MLXRandom.RandomState(seed: 11)) {
            let model = try SenseNovaDecisionResources.makeModel(configuration: Data(tinyConfiguration.utf8))
            eval(model)
            model.train(false)
            return model
        }
    }

    private func tokens(_ count: Int) -> [Int] {
        (0 ..< count).map { ($0 * 31 + 7) % 97 }
    }

    private func largestDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    private func outputs(_ tokens: [Int], cache: [any KVCache], model: any LanguageModel) -> MLXArray {
        model(MLXArray(tokens.map { Int32($0) })[.newAxis], cache: cache)[0]
    }

    // MARK: - Conversion to float32

    @Suite("SenseNova Decision weights", .enabled(if: shouldRunMLXTests || shouldRunMLXSenseNovaTests))
    struct SenseNovaDecisionWeightTests {
        /// A tokenizer that writes the option codes and the readout token as the tiny configuration requires.
        private struct CodeTokenizer: MLXLMCommon.Tokenizer {
            let bosToken: String? = nil
            let eosToken: String? = nil
            let unknownToken: String? = nil

            func encode(text: String, addSpecialTokens: Bool) -> [Int] {
                [SenseNovaDecisionPrompt.codes.firstIndex(of: text) ?? 255]
            }
            func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
            func convertTokenToId(_ token: String) -> Int? { nil }
            func convertIdToToken(_ id: Int) -> String? { nil }
            func applyChatTemplate(
                messages: [[String: any Sendable]],
                tools: [[String: any Sendable]]?,
                additionalContext: [String: any Sendable]?
            ) throws -> [Int] { [] }
        }

        /// The memory limit is checked before the conversion to float32,
        /// which can stop the process on a device with too little memory.
        @Test func aSmallDeviceRejectsTheModelBeforeTheConversion() throws {
            let model = try tinyModel()
            func parameters() -> [MLXArray] { model.parameters().flattened().map(\.1) }
            // The tiny model with bfloat16 weights, a float32 classifier, and 4-bit embeddings.
            let half = model.parameters().flattened().filter { $0.0 != "lm_head.weight" }
                .map { ($0.0, $0.1.asType(.bfloat16)) }
            model.update(parameters: ModuleParameters.unflattened(half))
            quantize(model: model as! Module, groupSize: 64, bits: 4) { path, _ in path.contains("embed_tokens") }
            let types = parameters().map(\.dtype)
            #expect(Set(types) == [.bfloat16, .float32, .uint32])

            func load(workingSetBytes: Int) throws -> SenseNovaDecisionResources {
                try .convertingWeights(
                    of: model,
                    modelConfiguration: Data(tinyConfiguration.utf8),
                    tokenizer: CodeTokenizer(),
                    workingSetBytes: workingSetBytes
                )
            }
            let expected = float32ByteCount(of: model)
            #expect(expected > parameters().reduce(0) { $0 + $1.nbytes })
            // This leaves no memory for a prompt beside the converted weights.
            #expect {
                _ = try load(workingSetBytes: expected + 3 << 29)
            } throws: { error in
                (error as? DecisionError)?.kind == .modelUnavailable
            }
            #expect(parameters().map(\.dtype) == types)

            let perToken = 7 * 128 * 4
            #expect(try load(workingSetBytes: expected + 3 << 29 + 10 * perToken).maximumTokens == 10)
            #expect(Set(parameters().map(\.dtype)) == [.float32, .uint32])
            #expect(parameters().reduce(0) { $0 + $1.nbytes } == expected)
        }
    }

    // MARK: - Attention

    @Suite("SenseNova Decision attention", .enabled(if: shouldRunMLXTests || shouldRunMLXSenseNovaTests))
    struct SenseNovaDecisionAttentionTests {
        @Test func fullAttentionLayersGetACacheWithoutAMask() throws {
            let cache = try SenseNovaDecisionReader.emptyCache(for: tinyModel())
            #expect(cache.map { $0 is FusedAttentionCache } == [false, true, false, true])
            #expect(cache.map { $0 is MambaCache } == [true, false, true, false])
        }

        @Test(arguments: [
            (8_192, [8_192], [true]),
            (8_193, [8_191, 2], [true, false]),
            (8_197, [8_187, 10], [true, true]),
        ])
        func longPromptsRunInBlocks(count: Int, blocks: [Int], areFused: [Bool]) {
            var recorded: [(queries: Int, keys: Int, isFused: Bool)] = []
            let cache = FusedAttentionCache { queries, keys, _, _, isFused in
                recorded.append((queries.dim(2), keys.dim(2), isFused))
                return queries
            }
            // MLX allocates nothing for these arrays, because nothing evaluates them.
            let array = MLXArray.zeros([1, 16, count, 256])
            let output = cache.updateAndAttend(queries: array, keys: array, values: array, scale: 1, mask: .none)
            #expect(output.shape == array.shape)
            #expect(recorded.map(\.queries) == blocks)
            #expect(recorded.map(\.isFused) == areFused)
            #expect(recorded.allSatisfy { $0.keys == count })
        }

        #if os(macOS)
            /// The scores of every pair of tokens would take 256 MiB.
            ///
            /// This runs in its own process, because other tests change MLX's peak memory.
            @Test func attentionDoesNotAllocateTheScores() async {
                await #expect(processExitsWith: .success) {
                    // This also registers the bundle with MLX's Metal library.
                    precondition(shouldRunMLXTests || shouldRunMLXSenseNovaTests)
                    let array = MLXArray.ones([1, 16, 2_048, 256])
                    eval(array)
                    let start = Memory.activeMemory
                    Memory.peakMemory = 0
                    let output = FusedAttentionCache()
                        .updateAndAttend(queries: array, keys: array, values: array, scale: 1, mask: .none)
                    eval(output)
                    let growth = Memory.peakMemory - start
                    // The output takes 32 MiB.
                    precondition(growth < 128 << 20, "Attention used \(growth) bytes.")
                }
            }
        #endif

        /// This test fails if the attention is causal.
        @Test func aLaterTokenChangesEarlierOutputs() throws {
            let model = try tinyModel()
            let input = tokens(40)
            var edited = input
            edited[39] = (edited[39] + 1) % 97

            func change(_ cache: () throws -> [any KVCache]) throws -> Float {
                largestDifference(
                    outputs(input, cache: try cache(), model: model)[..<39],
                    outputs(edited, cache: try cache(), model: model)[..<39]
                )
            }
            #expect(try change { try SenseNovaDecisionReader.emptyCache(for: model) } > 1e-3)
            // With the model's own cache, attention is causal, and only the last output changes.
            #expect(try change { try model.newCache(parameters: nil) } < 1e-5)
        }

        /// A prompt of more than 1,024 tokens also runs in one forward pass.
        @Test(arguments: [40, 1_100])
        func logitsMatchAnExplicitMask(count: Int) throws {
            let model = try tinyModel()
            let input = tokens(count)
            let logits = try SenseNovaDecisionReader.logits(for: input, model: model)
            #expect(logits.shape == [255])

            let full = MLXArray.ones([count, count], type: Bool.self)
            let masked = try model.newCache(parameters: nil).map {
                $0 is MambaCache ? $0 : MaskedKVCache(mask: full)
            }
            #expect(largestDifference(logits, outputs(input, cache: masked, model: model)[-1]) < 1e-4)

            // Seven queries in each block, and then one block that is smaller.
            let blocks = try SenseNovaDecisionReader.emptyCache(for: model, maximumPairs: 7 * count)
            #expect(largestDifference(logits, outputs(input, cache: blocks, model: model)[-1]) < 1e-4)
            // Blocks that are large enough for the fused kernel.
            let largerBlocks = try SenseNovaDecisionReader.emptyCache(for: model, maximumPairs: 16 * count)
            #expect(largestDifference(logits, outputs(input, cache: largerBlocks, model: model)[-1]) < 1e-4)

            let causal = outputs(input, cache: try model.newCache(parameters: nil), model: model)[-1]
            #expect(largestDifference(logits, causal) > 1e-3)
        }
    }

    // MARK: - Integration

    private func makeSenseNovaModel(
        promptFormat: MLXDecisionModel.PromptFormat = .automatic
    ) throws -> MLXDecisionModel {
        let directory = try #require(
            ProcessInfo.processInfo.environment["MLX_SENSENOVA_MODEL_DIRECTORY"],
            "Set MLX_SENSENOVA_MODEL_DIRECTORY to an 8-bit MLX conversion of SenseNova Decision 4B."
        )
        return MLXDecisionModel(
            modelID: "SenseNova-Decision-4B-MLX-8bit",
            directory: URL(fileURLWithPath: directory),
            promptFormat: promptFormat
        )
    }

    @Suite(
        "MLXDecisionModel SenseNova Decision integration",
        .serialized,
        .enabled(if: shouldRunMLXSenseNovaTests)
    )
    struct MLXDecisionModelSenseNovaIntegrationTests {
        /// The largest difference from the unquantized reference that a probability can have.
        ///
        /// With the 8-bit checkpoint, the largest measured difference was 0.014,
        /// for a true-or-false question near even odds.
        /// This is about twice that value.
        /// A 4-bit checkpoint exceeds it.
        static let tolerance = 0.03

        @Test func tokensAndProbabilitiesMatchTheReference() async throws {
            let fixture = try SenseNovaDecisionFixture.load()
            #expect(fixture.cases.contains { $0.inputIDs.count > 1_024 })
            let loaded = try await makeSenseNovaModel().loadModel()
            let resources = try #require(loaded.senseNovaDecision)
            #expect(resources.readoutTokenID == 248_062)
            #expect(resources.maximumTokens > 1_200)
            #expect(resources.maximumTokens <= 262_144)

            try await loaded.container.perform { context in
                var largest = 0.0
                for testCase in fixture.cases {
                    let tokens = resources.tokenizer.encode(
                        text: try testCase.renderedPrompt(),
                        addSpecialTokens: false
                    )
                    #expect(tokens == testCase.inputIDs, "\(testCase.name)")
                    let logits = try SenseNovaDecisionReader.logits(for: tokens, model: context.model)
                    #expect(logits.shape == [255])
                    let probabilities = softmax(logits[..<testCase.keys.count]).asArray(Float.self).map(Double.init)
                    let difference = zip(probabilities, testCase.probabilities).map { abs($0 - $1) }.max()!
                    largest = max(largest, difference)
                    #expect(difference <= Self.tolerance, "\(testCase.name): \(probabilities)")
                    #expect(
                        probabilities.firstIndex(of: probabilities.max()!)
                            == testCase.probabilities.firstIndex(of: testCase.probabilities.max()!),
                        "\(testCase.name)"
                    )
                }
                print("SenseNova largest difference: \(largest)")
            }
        }

        @Test func everyCodeIsTheTokenOfItsClassifierRow() async throws {
            struct Configuration: Decodable {
                var option_code_token_ids: [Int]
            }
            let model = try makeSenseNovaModel()
            let file = try #require(model.directory).appendingPathComponent("config.json")
            let expected = try JSONDecoder().decode(Configuration.self, from: Data(contentsOf: file))
                .option_code_token_ids
            let tokenizer = try #require(try await model.loadModel().senseNovaDecision).tokenizer
            let ids = SenseNovaDecisionPrompt.codes.map { tokenizer.encode(text: $0, addSpecialTokens: false) }
            #expect(ids.count == 255)
            #expect(ids == expected.map { [$0] })
        }

        /// The original lists these tokens only in `tokenizer_config.json`,
        /// so the conversion adds them to `tokenizer.json`, which swift-transformers reads.
        @Test(arguments: [
            ("<tts_pad>", 248_072), ("<tts_text_bos>", 248_073),
            ("<tts_text_eod>", 248_074), ("<tts_text_bos_single>", 248_075),
        ])
        func addedTokensAreOneToken(text: String, id: Int) async throws {
            let loaded = try await makeSenseNovaModel().loadModel()
            let tokenizer = try #require(loaded.senseNovaDecision).tokenizer
            #expect(tokenizer.encode(text: text, addSpecialTokens: false) == [id])
        }

        @Test func aPromptOverTheDeviceLimitThrowsBeforeInference() async throws {
            let model = try makeSenseNovaModel()
            let resources = try #require(try await model.loadModel().senseNovaDecision)
            let state = String(repeating: "word ", count: resources.maximumTokens)
            let session = DecisionSession(model: model, state: .text(state))
            await #expect {
                _ = try await session.probability(of: "Is it late?")
            } throws: { error in
                (error as? DecisionError)?.kind == .unsupportedQuestion
            }
        }

        @Test func aRequestAnswersEachQuestionAlone() async throws {
            let model = try makeSenseNovaModel()
            let questions: [Question] = [
                .binary(instructions: "Does the customer ask for a refund?"),
                .choice(instructions: "Which team?", options: [ChoiceOption("billing"), ChoiceOption("sales")]),
                .score(instructions: "How angry is the customer?", levels: ["Calm", "Annoyed", "Furious"]),
            ]
            let session = DecisionSession(
                model: model,
                state: .text("I was charged twice. Please send the money back. Thanks!")
            )
            try await session.prewarm()
            #expect(model.isLoaded)
            let response = try await session.decide(questions)
            let answers = try response.answers()
            for (index, question) in questions.enumerated() {
                #expect(try await session.decide([question]).answers() == [answers[index]])
            }
            guard case .binary(let refund) = answers[0], case .choice(let team) = answers[1] else {
                Issue.record("The answers have the wrong kinds.")
                return
            }
            #expect(refund.probability > 0.9)
            #expect(team.value == "billing")
            #expect(response.usage.cachedInputTokenCount == 0)
            #expect(
                response.testDiagnostics.map(\.evaluatedTokenCount).reduce(0, +) == response.usage.inputTokenCount
            )
            #expect(response.testDiagnostics.allSatisfy { $0.allowedAnswerMass == 1 })
        }

        @Test func aChoiceCanHave255Options() async throws {
            let session = DecisionSession(
                model: try makeSenseNovaModel(promptFormat: .senseNovaDecision),
                state: .text("The number is 254.")
            )
            let options = (1 ... 255).map { ChoiceOption(String($0)) }
            let choice = try await session.choice("Which number?", from: options)
            #expect(choice.value == "254")
        }

        @Test func otherFormatsRejectTheModel() async throws {
            for format in [MLXDecisionModel.PromptFormat.standard, .d1LFM2, .nemotronDecision()] {
                let session = DecisionSession(
                    model: try makeSenseNovaModel(promptFormat: format),
                    state: .text("Hi")
                )
                await #expect {
                    _ = try await session.probability(of: "Is it a greeting?")
                } throws: { error in
                    (error as? DecisionError)?.kind == .unsupportedOption
                }
            }
        }

        @Test func theFormatRejectsOtherModels() async throws {
            let loaded = try await makeSenseNovaModel().loadModel()
            // The same container without its SenseNova resources stands for a model of another architecture.
            let other = LoadedModel(container: loaded.container, declaresD1LFM2: false)
            #expect {
                _ = try makeSenseNovaModel(promptFormat: .senseNovaDecision).resolvedFormat(for: other)
            } throws: { error in
                (error as? DecisionError)?.kind == .unsupportedOption
            }
        }
    }
#endif
