import Foundation
import Testing

@testable import AnyDecisionModel

#if MLX
    import MLX
    import MLXLLM
    import MLXLMCommon

    // MARK: - Configuration

    @Suite("MLXDecisionModel Nemotron Decision configuration")
    struct MLXDecisionModelNemotronConfigurationTests {
        @Test func automaticFormatSelectsNemotronDecisionFromTheConfiguration() {
            let automatic = MLXDecisionModel(modelID: "model")
            #expect(
                automatic.resolvedFormat(declaresD1LFM2: false, declaresNemotronDecision: true)
                    == .nemotronDecision()
            )
            #expect(automatic.resolvedFormat(declaresD1LFM2: false, declaresNemotronDecision: false) == .standard)

            let throughput = MLXDecisionModel(
                modelID: "model",
                promptFormat: .nemotronDecision(layout: .stateSeesNoQuestions)
            )
            #expect(
                throughput.resolvedFormat(declaresD1LFM2: false, declaresNemotronDecision: true)
                    == .nemotronDecision(layout: .stateSeesNoQuestions)
            )
        }

        @Test func nemotronDecisionCapabilitiesLeaveTheLimitsToTheCheckpoint() {
            let capabilities = MLXDecisionModel(modelID: "model", promptFormat: .nemotronDecision()).capabilities
            #expect(capabilities.maximumQuestions == nil)
            #expect(capabilities.maximumChoiceOptions == nil)
            #expect(capabilities.maximumScoreLevels == nil)
            #expect(capabilities.probabilitySource == .native)
            #expect(MLXDecisionModel(modelID: "model").capabilities.maximumChoiceOptions == 26)
        }

        @Test func layoutsMapToTheCheckpointNames() {
            #expect(NemotronDecisionReader.layout(.stateSeesOwnQuestion) == .stateSeesOwnQuestion)
            #expect(NemotronDecisionReader.layout(.stateSeesNoQuestions) == .stateSeesNoQuestions)
            #expect(NemotronDecisionReader.layout(nil) == nil)
            #expect(NemotronDecisionPrompt.Layout.stateSeesOwnQuestion.rawValue == "state_sees_own_question")
            #expect(NemotronDecisionPrompt.Layout.stateSeesNoQuestions.rawValue == "state_sees_no_questions")
        }

        @Test func bidirectionalCacheHasNoMask() {
            let cache = BidirectionalKVCache()
            if case .none = cache.makeMask(n: 4, windowSize: nil, returnArray: true) {
            } else {
                Issue.record("The cache returned a mask.")
            }
            #expect(cache.offset == 0)
        }
    }

    // MARK: - Attention

    /// A cache that gives the model an explicit attention mask.
    private final class MaskedKVCache: KVCache {
        private let inner = BidirectionalKVCache()
        private let mask: MLXArray

        init(mask: MLXArray) {
            self.mask = mask
        }

        var offset: Int { inner.offset }
        var maxSize: Int? { nil }
        func innerState() -> [MLXArray] { inner.innerState() }
        func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
            inner.update(keys: keys, values: values)
        }
        var state: [MLXArray] {
            get { inner.state }
            set { inner.state = newValue }
        }
        var metaState: [String] {
            get { inner.metaState }
            set { inner.metaState = newValue }
        }
        var isTrimmable: Bool { false }
        func trim(_ n: Int) -> Int { 0 }
        func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
            .array(mask)
        }
        func copy() -> any KVCache { self }
    }

    /// A two-layer Ministral 3 model with random weights,
    /// with YaRN and position-dependent attention scaling as in Nemotron 3.5 Decision 8B,
    /// scaled down so that the scaling changes every 16 positions.
    private func tinyModel() throws -> Mistral3TextModel {
        let configuration = """
            {
              "model_type": "ministral3", "hidden_size": 64, "num_hidden_layers": 2,
              "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
              "head_dim": 16, "rms_norm_eps": 1e-5, "vocab_size": 97, "max_position_embeddings": 4096,
              "tie_word_embeddings": false,
              "rope_parameters": {
                "rope_type": "yarn", "rope_theta": 1000000.0, "factor": 16.0,
                "original_max_position_embeddings": 16, "beta_fast": 32.0, "beta_slow": 1.0,
                "mscale": 1.0, "mscale_all_dim": 1.0, "llama_4_scaling_beta": 0.1
              }
            }
            """
        MLXRandom.seed(7)
        let model = Mistral3TextModel(
            try JSONDecoder().decode(Mistral3TextConfiguration.self, from: Data(configuration.utf8))
        )
        eval(model)
        return model
    }

    private func tokens(_ count: Int, seed: Int) -> [Int] {
        (0 ..< count).map { (($0 + 1) * 31 + seed * 17) % 97 }
    }

    private func largestDifference(_ a: MLXArray, _ b: MLXArray) -> Float {
        abs(a - b).max().item(Float.self)
    }

    /// The tiny model's outputs for the same tokens and mask differ only by float32 rounding,
    /// which is about 1e-6 for these sizes; a wrong mask or position changes them by more than 1e-2.
    private let float32Tolerance: Float = 1e-4

    /// The suites that fill or clear Nemotron Decision state caches.
    ///
    /// A removal of every model from the cache clears every session's state,
    /// so these suites run one test at a time, together.
    @Suite("Nemotron Decision state", .serialized)
    struct NemotronDecisionStateTests {}

    extension NemotronDecisionStateTests {
        @Suite(
            "Nemotron Decision attention",
            .enabled(if: shouldRunMLXTests || shouldRunMLXNemotronTests)
        )
        struct NemotronDecisionAttentionTests {
            @Test func accuracyReadsAttendInBothDirections() throws {
                let model = try tinyModel()
                let input = tokens(40, seed: 1)
                let read = try NemotronDecisionReader.forward(
                    input,
                    cache: try NemotronDecisionReader.emptyCache(for: model),
                    model: model
                )
                let full = MLXArray.ones([40, 40], type: Bool.self)
                let explicit = model(
                    MLXArray(input.map { Int32($0) })[.newAxis],
                    cache: (0 ..< 2).map { _ in MaskedKVCache(mask: full) }
                )[0]
                #expect(largestDifference(read, explicit) < float32Tolerance)

                // A causal pass gives the first token a different result, so the mask matters.
                let causal = model(MLXArray(input.map { Int32($0) })[.newAxis], cache: nil)[0]
                #expect(largestDifference(read[0], causal[0]) > 100 * float32Tolerance)
            }

            @Test func throughputReadsMatchThePackedMask() throws {
                let model = try tinyModel()
                let state = tokens(21, seed: 2)
                let question = tokens(13, seed: 3)
                let count = state.count + question.count

                // As `packed_attention_layout` with `state_reads_questions=False`:
                // the state attends to itself, and the question attends to the state and to itself.
                let indices = MLXArray((0 ..< count).map { Int32($0) })
                let boundary = MLXArray(Int32(state.count))
                let mask = logicalOr(
                    greaterEqual(indices[0..., .newAxis], boundary),
                    less(indices[.newAxis, 0...], boundary)
                )
                let packed = model(
                    MLXArray((state + question).map { Int32($0) })[.newAxis],
                    cache: (0 ..< 2).map { _ in MaskedKVCache(mask: mask) }
                )[0]

                let stateCache = NemotronDecisionStateCache()
                let layers = try NemotronDecisionReader.fillState(
                    state,
                    stateCache: stateCache,
                    owner: model,
                    model: model
                )
                let read = try NemotronDecisionReader.forward(question, cache: layers.map { $0.copy() }, model: model)
                #expect(largestDifference(read, packed[state.count...]) < float32Tolerance)
            }

            @Test func questionsReadOnCopiesOfTheState() throws {
                let model = try tinyModel()
                let state = tokens(18, seed: 4)
                let first = tokens(9, seed: 5)
                let second = tokens(11, seed: 6)

                let stateCache = NemotronDecisionStateCache()
                let layers = try NemotronDecisionReader.fillState(
                    state,
                    stateCache: stateCache,
                    owner: model,
                    model: model
                )
                _ = try NemotronDecisionReader.forward(first, cache: layers.map { $0.copy() }, model: model)
                let after = try NemotronDecisionReader.forward(second, cache: layers.map { $0.copy() }, model: model)
                #expect(layers.allSatisfy { $0.offset == state.count })

                // The cache is reused for the same tokens.
                let again = try NemotronDecisionReader.fillState(
                    state,
                    stateCache: stateCache,
                    owner: model,
                    model: model
                )
                #expect(ObjectIdentifier(again[0] as AnyObject) == ObjectIdentifier(layers[0] as AnyObject))

                let fresh = try NemotronDecisionReader.fillState(
                    state,
                    stateCache: NemotronDecisionStateCache(),
                    owner: model,
                    model: model
                )
                let alone = try NemotronDecisionReader.forward(second, cache: fresh.map { $0.copy() }, model: model)
                #expect(largestDifference(after, alone) < float32Tolerance)
            }

            @Test func theStateIsReusedOnlyByTheOwnerThatFilledIt() throws {
                let model = try tinyModel()
                let state = tokens(12, seed: 8)
                let owner = NSObject()
                let stateCache = NemotronDecisionStateCache(modelKey: "test:\(UUID())")

                let first = try NemotronDecisionReader.fillState(
                    state,
                    stateCache: stateCache,
                    owner: owner,
                    model: model
                )
                _ = try NemotronDecisionReader.fillState(state, stateCache: stateCache, owner: owner, model: model)
                #expect(stateCache.stateEvaluationCount == 1)

                // Another owner, such as the container of a reload, evaluates the state again.
                let reloaded = NSObject()
                let second = try NemotronDecisionReader.fillState(
                    state,
                    stateCache: stateCache,
                    owner: reloaded,
                    model: model
                )
                #expect(stateCache.stateEvaluationCount == 2)
                #expect(ObjectIdentifier(second[0] as AnyObject) != ObjectIdentifier(first[0] as AnyObject))

                // The first owner's state was dropped when the second owner bound the cache.
                _ = try NemotronDecisionReader.fillState(state, stateCache: stateCache, owner: owner, model: model)
                #expect(stateCache.stateEvaluationCount == 3)
            }

            @Test func tokenIDsOutsideInt32AreRejected() throws {
                #expect(try NemotronDecisionReader.tokenArray([0, 5]).asArray(Int32.self) == [0, 5])
                #expect(throws: DecisionError.self) {
                    try NemotronDecisionReader.tokenArray([0, 2_147_483_648])
                }
            }

            /// Fills a cache with a state, and returns whether the fill evaluated it.
            private func fillEvaluates(
                _ state: [Int],
                _ stateCache: NemotronDecisionStateCache,
                owner: AnyObject,
                model: any LanguageModel
            ) throws -> Bool {
                let count = stateCache.stateEvaluationCount
                _ = try NemotronDecisionReader.fillState(state, stateCache: stateCache, owner: owner, model: model)
                return stateCache.stateEvaluationCount == count + 1
            }

            @Test func everyRemovalOfTheModelFromTheCacheClearsItsSessionStates() throws {
                let model = try tinyModel()
                let state = tokens(12, seed: 9)
                let owner = NSObject()
                let key = "test:\(UUID())"
                let stateCache = NemotronDecisionStateCache(modelKey: key)
                let otherCache = NemotronDecisionStateCache(modelKey: "test:\(UUID())")
                for cache in [stateCache, otherCache] {
                    #expect(try fillEvaluates(state, cache, owner: owner, model: model))
                }

                // Each removal of the model clears its sessions, also after a refill.
                for _ in 0 ..< 2 {
                    NemotronDecisionStateCache.clearAll(forModelKey: key)
                    #expect(try fillEvaluates(state, stateCache, owner: owner, model: model))
                    #expect(try !fillEvaluates(state, stateCache, owner: owner, model: model))
                    #expect(try !fillEvaluates(state, otherCache, owner: owner, model: model))
                }

                // Each removal of every model clears every session, also after a refill.
                for _ in 0 ..< 2 {
                    NemotronDecisionStateCache.clearAll(forModelKey: nil)
                    for cache in [stateCache, otherCache] {
                        #expect(try fillEvaluates(state, cache, owner: owner, model: model))
                        #expect(try !fillEvaluates(state, cache, owner: owner, model: model))
                    }
                }
                #expect(NemotronDecisionStateCache.registrationCount(forModelKey: key) == 1)
            }

            @Test func releasedSessionsLeaveTheRegistry() throws {
                let key = "test:\(UUID())"
                let otherKey = "test:\(UUID())"
                var released: NemotronDecisionStateCache? = NemotronDecisionStateCache(modelKey: otherKey)
                #expect(released != nil)
                released = nil
                let kept = NemotronDecisionStateCache(modelKey: key)
                // Registering under one key prunes released sessions under every key.
                #expect(NemotronDecisionStateCache.registrationCount(forModelKey: otherKey) == 0)
                #expect(NemotronDecisionStateCache.registrationCount(forModelKey: key) == 1)
                withExtendedLifetime(kept) {}
            }

            @Test func aStateFilledBeforeARemovalIsNotKept() throws {
                let model = try tinyModel()
                let state = tokens(12, seed: 10)
                let owner = NSObject()
                let key = "test:\(UUID())"
                let stateCache = NemotronDecisionStateCache(modelKey: key)

                // A fill looks up the cache, the model is removed, and then the fill stores its state.
                let lookup = stateCache.lookup(state, owner: owner)
                #expect(lookup.layers == nil)
                let layers = try NemotronDecisionReader.emptyCache(for: model)
                _ = try NemotronDecisionReader.forward(state, cache: layers, model: model)
                NemotronDecisionStateCache.clearAll(forModelKey: key)
                // Another request with the same owner starts before the first one stores its state.
                #expect(stateCache.lookup(state, owner: owner).layers == nil)
                stateCache.store(layers, for: state, owner: owner, after: lookup)

                // The first request's state isn't kept, so the next fill evaluates it again.
                #expect(stateCache.lookup(state, owner: owner).layers == nil)
                #expect(try fillEvaluates(state, stateCache, owner: owner, model: model))
                #expect(try !fillEvaluates(state, stateCache, owner: owner, model: model))
            }
        }
    }

    // MARK: - Nemotron 3.5 Decision 8B

    // These tests run an 8-bit MLX conversion of NVIDIA's Nemotron 3.5 Decision 8B (8.4 GB).
    // Set `ENABLE_MLX_NEMOTRON_TESTS=1` to run them,
    // and `MLX_NEMOTRON_MODEL_DIRECTORY` to the conversion's directory.
    // The reference answers come from `scripts/nemotron-decision-fixtures.py`,
    // which runs the checkpoint's own code in Transformers at a pinned revision.

    private func makeNemotronModel(
        promptFormat: MLXDecisionModel.PromptFormat = .automatic
    ) throws -> MLXDecisionModel {
        let path = try #require(
            ProcessInfo.processInfo.environment["MLX_NEMOTRON_MODEL_DIRECTORY"],
            "Set MLX_NEMOTRON_MODEL_DIRECTORY to an 8-bit MLX conversion of Nemotron 3.5 Decision 8B."
        )
        return MLXDecisionModel(
            modelID: "NVIDIA-Nemotron-3.5-Decision-8B-MLX-8bit",
            directory: URL(fileURLWithPath: path),
            promptFormat: promptFormat
        )
    }

    /// Returns an answer's probabilities in the order of the checkpoint's codes.
    /// A binary answer's codes are false, then true.
    private func codeProbabilities(_ answer: Answer, question: Question) -> [Double] {
        switch (answer, question) {
        case (.binary(let binary), _):
            return [1 - binary.probability, binary.probability]
        case (.choice(let choice), .choice(let question)):
            return question.options.map { choice.probability(of: $0.name) }
        case (.score(let score), _):
            return score.probabilities
        default:
            return []
        }
    }

    private func argmax(_ values: [Double]) -> Int {
        values.indices.max { values[$0] < values[$1] } ?? -1
    }

    private let layouts: [(name: String, layout: MLXDecisionModel.AttentionLayout)] = [
        ("state_sees_own_question", .stateSeesOwnQuestion),
        ("state_sees_no_questions", .stateSeesNoQuestions),
    ]

    extension NemotronDecisionStateTests {
        @Suite("MLXDecisionModel Nemotron Decision", .enabled(if: shouldRunMLXNemotronTests))
        struct MLXDecisionModelNemotronTests {
            @Test func readsMatchTheReference() async throws {
                let fixture = try NemotronDecisionFixture.load()
                let loaded = try await makeNemotronModel().loadModel()
                let resources = try #require(loaded.nemotronDecision)
                #expect(resources.configuration.readoutTokenID == 100)
                #expect(resources.configuration.stateEndTokenID == 101)
                let tokenizer = await loaded.container.tokenizer
                for testCase in fixture.cases {
                    let prepared = try NemotronDecisionPrompt.prepare(
                        state: testCase.state.state,
                        questions: testCase.questions.map(\.question),
                        configuration: resources.configuration,
                        encoder: resources.encoder(tokenizer: tokenizer),
                        tokenTable: resources.tokenTable(tokenizer: tokenizer),
                        maximumTokens: resources.maximumTokens
                    )
                    let accuracy = try #require(testCase.layouts["state_sees_own_question"])
                    #expect(accuracy.reads.count == prepared.questionTokens.count, "\(testCase.name)")
                    for (index, read) in accuracy.reads.enumerated() {
                        #expect(
                            read.inputIDs == prepared.stateTokens + prepared.questionTokens[index],
                            "\(testCase.name)"
                        )
                        #expect(read.candidateIDs == [prepared.candidates[index]], "\(testCase.name)")
                    }

                    // The reference packs every question after one copy of the state.
                    let throughput = try #require(testCase.layouts["state_sees_no_questions"])
                    let read = try #require(throughput.reads.first)
                    #expect(throughput.reads.count == 1, "\(testCase.name)")
                    #expect(read.stateLength == prepared.stateTokens.count, "\(testCase.name)")
                    #expect(
                        read.inputIDs == prepared.stateTokens + prepared.questionTokens.joined(),
                        "\(testCase.name)"
                    )
                    #expect(read.candidateIDs == prepared.candidates, "\(testCase.name)")
                }
            }

            /// The reference ran the BF16 weights after the same 8-bit round trip as the MLX model,
            /// with bfloat16 activations, and this model runs them in float32.
            /// So the two differ by the reference's bfloat16 rounding,
            /// which grows over the model's 34 layers.
            /// The rounding moves mid-range probabilities the most:
            /// a logit error of 0.1 moves a probability of 0.5 by 0.025.
            /// The largest measured difference was 0.020, for a top answer of 0.77,
            /// where this model is within 0.002 of the unquantized BF16 reference.
            /// The tolerance allows 2.5 times that difference.
            /// A float32 reference needs 32 GB for the weights, so none was computed.
            static let quantizedTolerance = 0.05

            @Test(arguments: layouts.map(\.name))
            func answersMatchTheQuantizedReference(layoutName: String) async throws {
                let fixture = try NemotronDecisionFixture.load()
                let layout = try #require(layouts.first { $0.name == layoutName }?.layout)
                let model = try makeNemotronModel(promptFormat: .nemotronDecision(layout: layout))
                var largest = (quantized: 0.0, bf16: 0.0)
                var changedTopAnswers: [String] = []
                for testCase in fixture.cases {
                    let questions = testCase.questions.map(\.question)
                    let reference = try #require(testCase.layouts[layoutName])
                    let session = DecisionSession(model: model, state: testCase.state.state)
                    let response = try await session.decide(questions)
                    #expect(try response.answers().count == questions.count)
                    for (index, question) in questions.enumerated() {
                        let probabilities = codeProbabilities(try response.answers()[index], question: question)
                        let quantized = reference.quantizedProbabilities[index]
                        let bf16 = reference.probabilities[index]
                        #expect(probabilities.count == quantized.count, "\(testCase.name) \(index)")
                        let quantizedDifference = zip(probabilities, quantized).map { abs($0 - $1) }.max() ?? .infinity
                        let bf16Difference = zip(probabilities, bf16).map { abs($0 - $1) }.max() ?? .infinity
                        largest = (max(largest.quantized, quantizedDifference), max(largest.bf16, bf16Difference))
                        print(
                            "Nemotron \(layoutName) \(testCase.name) \(index): \(probabilities) "
                                + "quantized Δ \(quantizedDifference), BF16 Δ \(bf16Difference)"
                        )
                        #expect(
                            quantizedDifference <= Self.quantizedTolerance,
                            "\(testCase.name) \(index): \(probabilities) vs \(quantized)"
                        )
                        #expect(argmax(probabilities) == argmax(quantized), "\(testCase.name) \(index)")
                        if argmax(probabilities) != argmax(bf16) {
                            changedTopAnswers.append("\(testCase.name) \(index)")
                        }
                    }
                }
                print(
                    "Nemotron \(layoutName) largest differences: quantized \(largest.quantized), BF16 \(largest.bf16); "
                        + "top answers that differ from BF16: \(changedTopAnswers)"
                )
            }

            @Test func automaticFormatReadsTheModelAsNemotronDecision() async throws {
                let fixture = try NemotronDecisionFixture.load()
                let testCase = try #require(fixture.cases.first { $0.name == "text-three-questions" })
                let questions = testCase.questions.map(\.question)
                let automatic = try await DecisionSession(model: makeNemotronModel(), state: testCase.state.state)
                    .decide(questions)
                let explicit = try await DecisionSession(
                    model: makeNemotronModel(promptFormat: .nemotronDecision(layout: .stateSeesOwnQuestion)),
                    state: testCase.state.state
                )
                .decide(questions)
                #expect(try automatic.answers() == explicit.answers())
            }

            @Test func otherFormatsRejectTheModel() async throws {
                for format in [MLXDecisionModel.PromptFormat.standard, .d1LFM2] {
                    let session = DecisionSession(
                        model: try makeNemotronModel(promptFormat: format),
                        state: .text("Hi")
                    )
                    await #expect {
                        _ = try await session.probability(of: "Is it a greeting?")
                    } throws: { error in
                        (error as? DecisionError)?.kind == .unsupportedOption
                    }
                }
            }

            @Test func throughputSessionsReadTheStateOnceForEachLoad() async throws {
                let fixture = try NemotronDecisionFixture.load()
                let testCase = try #require(fixture.cases.first { $0.name == "text-three-questions" })
                let questions = testCase.questions.map(\.question)
                let read = try #require(testCase.layouts["state_sees_no_questions"]?.reads.first)
                let stateLength = try #require(read.stateLength)

                let model = try makeNemotronModel(promptFormat: .nemotronDecision(layout: .stateSeesNoQuestions))
                let executor = try #require(model.makeExecutor() as? MLXDecisionExecutor)
                let request = DecisionRequest(state: testCase.state.state, questions: questions)
                try await executor.prewarm(for: request.state)
                #expect(executor.nemotronState.stateEvaluationCount == 1)
                let first = try await executor.decide(request)
                let second = try await executor.decide(request)
                #expect(executor.nemotronState.stateEvaluationCount == 1)
                #expect(try first.answers() == second.answers())

                // After eviction, the reloaded weights evaluate the state again.
                model.removeFromCache()
                let third = try await executor.decide(request)
                #expect(executor.nemotronState.stateEvaluationCount == 2)
                #expect(try third.answers() == first.answers())
                #expect(first.usage.inputTokenCount == read.inputIDs.count)
                #expect(first.testDiagnostics.allSatisfy { $0.cachedTokenCount == stateLength })
                #expect(
                    first.testDiagnostics.map(\.evaluatedTokenCount).reduce(0, +) == read.inputIDs.count - stateLength
                )
            }

            @Test func aDecisionFileThatDoesNotMatchTheTokenizerIsRejected() async throws {
                let loaded = try await makeNemotronModel().loadModel()
                let resources = try #require(loaded.nemotronDecision)
                let tokenizer = await loaded.container.tokenizer
                func table(_ edit: (inout [String: Any]) -> Void) throws -> NemotronDecisionPrompt.TokenTable {
                    let directory = try #require(ProcessInfo.processInfo.environment["MLX_NEMOTRON_MODEL_DIRECTORY"])
                    let data = try Data(
                        contentsOf: URL(fileURLWithPath: directory).appendingPathComponent("decision.json")
                    )
                    var object = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
                    edit(&object)
                    return try NemotronDecisionPrompt.TokenTable(
                        configuration: NemotronDecisionPrompt.Configuration(
                            data: JSONSerialization.data(withJSONObject: object)
                        ),
                        encode: { tokenizer.encode(text: $0, addSpecialTokens: false) },
                        tokenID: { tokenizer.convertTokenToId($0) },
                        addedTokenIDs: resources.addedTokenIDs,
                        unknownTokenID: tokenizer.unknownTokenId,
                        vocabularySize: resources.vocabularySize
                    )
                }
                // The checkpoint's own files match.
                let codes = try table { _ in }.codes
                #expect(codes["choice"]?.count == 256)

                let mismatches: [(String, (inout [String: Any]) -> Void)] = [
                    // 5000 is an ordinary token, not an added one.
                    ("separator", { $0["state_end_token_id"] = 5000 }),
                    ("separator outside the vocabulary", { $0["state_end_token_id"] = 2_147_483_648 }),
                    ("readout outside the vocabulary", { $0["readout_token_id"] = 131_072 }),
                    (
                        "code that is several tokens",
                        { $0["labels"] = ["choice": ["A", "B C"], "noul": ["A", "B"], "score": ["A"]] }
                    ),
                ]
                for (name, edit) in mismatches {
                    #expect(throws: DecisionError.self, "\(name)") { try table(edit) }
                }
            }

            @Test func requestsOverTheCheckpointLimitsThrow() async throws {
                let model = try makeNemotronModel(promptFormat: .nemotronDecision())
                let session = DecisionSession(model: model, state: .text("Hi"))
                let options = (0 ..< 257).map { ChoiceOption("option \($0)") }
                await #expect {
                    _ = try await session.decide(.choice(instructions: "Which?", options: options))
                } throws: { error in
                    (error as? DecisionError)?.kind == .unsupportedQuestion
                }
            }
        }
    }
#endif
