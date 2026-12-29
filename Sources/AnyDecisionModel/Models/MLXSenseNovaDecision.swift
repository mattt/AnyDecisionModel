import Foundation

#if MLX
    import MLX
    import MLXLLM
    import MLXLMCommon
    import MLXNN

    // MARK: - Loading

    /// Loads SenseNova Decision models, whose `model_type` is `sensenova_decision`.
    ///
    /// Like ``nemotronDecisionModelFactory``, this factory has its own registry,
    /// so that the package doesn't change the registry that every `LLMModelFactory.shared` caller uses.
    let senseNovaDecisionModelFactory = LLMModelFactory(
        typeRegistry: ModelTypeRegistry(creators: [
            "sensenova_decision": { try SenseNovaDecisionResources.makeModel(configuration: $0) }
        ]),
        modelRegistry: AbstractModelRegistry()
    )

    /// What a request needs from a loaded SenseNova Decision checkpoint, besides its weights.
    struct SenseNovaDecisionResources: Sendable {
        /// The ID of ``SenseNovaDecisionPrompt/readoutToken``.
        let readoutTokenID: Int

        /// The largest number of tokens in one prompt on this device.
        let maximumTokens: Int

        /// The token IDs that the model reads.
        let vocabulary: Vocabulary

        /// The model's tokenizer.
        let tokenizer: any MLXLMCommon.Tokenizer

        /// Reads the checkpoint's limits, and checks the option codes and the readout token.
        ///
        /// - Parameters:
        ///   - modelConfiguration: The model's `config.json`.
        ///   - tokenizer: The model's tokenizer.
        ///   - weightBytes: The size of the weights in memory, in float32.
        ///   - workingSetBytes: The GPU memory that the device recommends for one process, or `nil` if unknown.
        /// - Throws: ``DecisionError/modelUnavailable(_:)`` if the tokenizer and the checkpoint don't match,
        ///   or if the device has too little memory for the checkpoint.
        init(
            modelConfiguration: Data,
            tokenizer: any MLXLMCommon.Tokenizer,
            weightBytes: Int,
            workingSetBytes: Int?
        ) throws {
            let object = try JSONSerialization.jsonObject(with: modelConfiguration) as? [String: Any]
            let text = try Self.textConfiguration(in: modelConfiguration).text
            guard let codeIDs = object?["option_code_token_ids"] as? [Int],
                let readoutTokenID = object?["readout_token_id"] as? Int,
                let vocabularySize = text["vocab_size"] as? Int,
                let feedForwardWidth = text["intermediate_size"] as? Int
            else {
                throw DecisionError.modelUnavailable(
                    "config.json has no option_code_token_ids, readout_token_id, vocab_size, or intermediate_size. "
                        + "Convert the original checkpoint with scripts/convert-sensenova-decision.py."
                )
            }
            try SenseNovaDecisionPrompt.checkTokens(codeIDs: codeIDs, readoutTokenID: readoutTokenID) {
                tokenizer.encode(text: $0, addSpecialTokens: false)
            }
            let positions = text["max_position_embeddings"] as? Int ?? .max
            let memoryLimit = try workingSetBytes.map {
                try Self.maximumTokens(
                    workingSetBytes: $0,
                    weightBytes: weightBytes,
                    feedForwardWidth: feedForwardWidth
                )
            }
            self.readoutTokenID = readoutTokenID
            maximumTokens = min(SenseNovaDecisionPrompt.maximumTokens, positions, memoryLimit ?? .max)
            vocabulary = Vocabulary(size: vocabularySize)
            self.tokenizer = tokenizer
        }

        /// Checks a loaded checkpoint, and then converts its weights to float32.
        ///
        /// The checks come first, because the conversion can need more memory than the device has,
        /// which stops the process by default.
        ///
        /// - Parameters:
        ///   - model: The model, with the weights as the checkpoint stores them.
        ///   - modelConfiguration: The model's `config.json`.
        ///   - tokenizer: The model's tokenizer.
        ///   - workingSetBytes: The GPU memory that the device recommends for one process, or `nil` if unknown.
        /// - Throws: ``DecisionError/modelUnavailable(_:)`` if the tokenizer and the checkpoint don't match,
        ///   or if the device has too little memory for the converted weights.
        static func convertingWeights(
            of model: any LanguageModel,
            modelConfiguration: Data,
            tokenizer: any MLXLMCommon.Tokenizer,
            workingSetBytes: Int? = GPU.maxRecommendedWorkingSetBytes()
        ) throws -> SenseNovaDecisionResources {
            let resources = try SenseNovaDecisionResources(
                modelConfiguration: modelConfiguration,
                tokenizer: tokenizer,
                weightBytes: float32ByteCount(of: model),
                workingSetBytes: workingSetBytes
            )
            convertFloatingPointParametersToFloat32(model)
            return resources
        }

        /// Returns the largest number of tokens in a prompt whose estimated memory fits a device.
        ///
        /// Above the limit, MLX can fail to allocate an array, which stops the process by default.
        ///
        /// The estimate is the weights, 1.5 GiB,
        /// and seven float32 arrays with a row for each token as wide as the feed-forward layers,
        /// which are the model's widest.
        /// With SenseNova Decision 4B, the memory that MLX used in addition to the weights
        /// was 60 to 80% of the rest of the estimate, for prompts of 585 to 60,288 tokens.
        ///
        /// - Parameters:
        ///   - workingSetBytes: The GPU memory that the device recommends for one process.
        ///   - weightBytes: The size of the weights in memory, in float32.
        ///   - feedForwardWidth: The width of the feed-forward layers.
        /// - Throws: ``DecisionError/modelUnavailable(_:)`` if the device has too little memory for any prompt.
        static func maximumTokens(workingSetBytes: Int, weightBytes: Int, feedForwardWidth: Int) throws -> Int {
            let available = workingSetBytes - weightBytes - 3 << 29
            let count = available / (7 * feedForwardWidth * MemoryLayout<Float>.size)
            guard count > 0 else {
                throw DecisionError.modelUnavailable(
                    "This device has too little GPU memory for this checkpoint. "
                        + "A checkpoint with 4-bit weights needs less than one with 8-bit or bfloat16 weights."
                )
            }
            return count
        }

        /// Creates the Qwen3.5 text model with the checkpoint's classifier as its output layer.
        ///
        /// The classifier isn't tied to the token embedding, and has one row for each option code.
        /// So the model returns the logits of the option codes in place of the vocabulary's.
        ///
        /// - Parameter data: The model's `config.json`.
        static func makeModel(configuration data: Data) throws -> any LanguageModel {
            var (text, classCount) = try textConfiguration(in: data)
            guard classCount == SenseNovaDecisionPrompt.codes.count else {
                throw DecisionError.modelUnavailable(
                    "config.json: num_classes must be \(SenseNovaDecisionPrompt.codes.count)."
                )
            }
            // The original configuration describes Qwen3.5, whose output layer is the token embedding.
            text["tie_word_embeddings"] = false
            let configuration = try JSONDecoder().decode(
                Qwen35TextConfiguration.self,
                from: JSONSerialization.data(withJSONObject: text)
            )
            let model = Qwen35TextModel(configuration)
            let classifier = Linear(configuration.hiddenSize, classCount, bias: false)
            model.update(modules: ModuleChildren.unflattened([("lm_head", classifier)]))
            return model
        }

        /// Returns the text model's configuration and the number of rows in the classifier.
        private static func textConfiguration(in data: Data) throws -> (text: [String: Any], classCount: Int) {
            let object = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            guard let text = object?["text_config"] as? [String: Any],
                let classCount = object?["num_classes"] as? Int
            else {
                throw DecisionError.modelUnavailable(
                    "config.json has no text_config or num_classes. "
                        + "Convert the original checkpoint with scripts/convert-sensenova-decision.py."
                )
            }
            return (text, classCount)
        }
    }

    // MARK: - Reads

    /// Runs the reads of a SenseNova Decision request.
    enum SenseNovaDecisionReader {
        /// Answers a request, with one forward pass for each question.
        ///
        /// The prompts are tokenized outside the container's lock,
        /// so that tokenization can run during the GPU work of other sessions.
        static func decide(
            _ request: DecisionRequest,
            model: MLXDecisionModel,
            resources: SenseNovaDecisionResources,
            container: ModelContainer
        ) async throws -> DecisionSession.Response {
            let start = ContinuousClock.now
            let prompts = try SenseNovaDecisionPrompt.prepare(
                request,
                readoutTokenID: resources.readoutTokenID,
                maximumTokens: resources.maximumTokens,
                vocabulary: resources.vocabulary,
                encode: { resources.tokenizer.encode(text: $0, addSpecialTokens: false) }
            )
            let preparationDuration = start.duration(to: .now) / max(1, prompts.count)

            return try await container.perform { context in
                var answers: [Answer] = []
                var diagnostics: [DecisionSession.Diagnostics] = []
                for (question, tokens) in zip(request.questions, prompts) {
                    try Task.checkCancellation()
                    let start = ContinuousClock.now
                    let optionCount = SenseNovaDecisionPrompt.options(for: question).count
                    let logits = try logits(for: tokens, model: context.model)[..<optionCount]
                        .asType(.float32).asArray(Float.self)
                    answers.append(
                        SenseNovaDecisionPrompt.answer(
                            for: question,
                            logits: logits.map(Double.init),
                            calibration: model.calibration
                        )
                    )
                    diagnostics.append(
                        DecisionSession.Diagnostics(
                            // The options are the question's whole answer space.
                            allowedAnswerMass: 1,
                            cachedTokenCount: 0,
                            evaluatedTokenCount: tokens.count,
                            duration: preparationDuration + start.duration(to: .now)
                        )
                    )
                }
                return DecisionSession.Response(
                    modelID: model.modelID,
                    answers: answers,
                    diagnostics: diagnostics,
                    usage: DecisionSession.Usage(
                        inputTokenCount: prompts.reduce(0) { $0 + $1.count },
                        outputTokenCount: 0,
                        cachedInputTokenCount: 0
                    )
                )
            }
        }

        /// Returns the classifier's logits at the last token of a prompt, one for each option code.
        ///
        /// The whole prompt runs in one forward pass,
        /// because the full-attention layers attend to the tokens after each token.
        static func logits(for tokens: [Int], model: any LanguageModel) throws -> MLXArray {
            let input = MLXArray(tokens.map { Int32($0) })[.newAxis]
            return model(input, cache: try emptyCache(for: model))[0, -1]
        }

        /// Returns an empty cache for one prompt.
        ///
        /// The full-attention layers get a ``FusedAttentionCache``, which has no causal mask.
        /// The Gated DeltaNet layers read a prompt from start to end,
        /// so they keep the recurrent cache that the model makes for them.
        ///
        /// - Parameters:
        ///   - model: The model.
        ///   - maximumPairs: The limit on the number of query and key pairs in one block of attention.
        static func emptyCache(
            for model: any LanguageModel,
            maximumPairs: Int = FusedAttentionCache.defaultMaximumPairs
        ) throws -> [any KVCache] {
            try model.newCache(parameters: nil).map {
                $0 is MambaCache ? $0 : FusedAttentionCache(maximumPairs: maximumPairs)
            }
        }
    }

    // MARK: - Attention

    /// The attention of one forward pass over a whole prompt, in which each token attends to every token.
    ///
    /// mlx-swift-lm asks a layer's cache for the attention mask,
    /// and lets a ``KVCacheAttentionProtocol`` cache compute the attention itself.
    /// This cache returns no mask, so the attention is bidirectional.
    ///
    /// By default, MLX computes attention with this model's head size
    /// through one array with the score of every pair of tokens,
    /// which takes 4 GiB at 8,192 tokens and 64 GiB at 32,768.
    /// This cache requires MLX's fused kernel, which doesn't allocate the scores,
    /// so memory grows linearly with the length of the prompt.
    /// It runs a long prompt's queries in blocks that each attend to all keys,
    /// so that no single GPU command runs for long.
    ///
    /// It keeps no keys or values, because each prompt runs in one forward pass.
    final class FusedAttentionCache: BaseKVCache, KVCacheAttentionProtocol {
        /// The default limit on the number of query and key pairs in one block.
        ///
        /// A prompt of up to 8,192 tokens runs in one block.
        static let defaultMaximumPairs = 1 << 26

        /// The largest number of queries that MLX gives to its kernel for short queries.
        ///
        /// That kernel has more conditions, and the scores of so few queries are small,
        /// so MLX chooses the kernel for them.
        private static let shortQueryCount = 8

        /// Computes the attention of one block from its queries, all keys and values,
        /// the scale, and whether to require the fused kernel.
        typealias BlockAttention = (MLXArray, MLXArray, MLXArray, Float, Bool) -> MLXArray

        private let maximumPairs: Int
        private let blockAttention: BlockAttention

        /// Creates a cache for one layer and one prompt.
        ///
        /// - Parameters:
        ///   - maximumPairs: The limit on the number of query and key pairs in one block.
        ///     A block has at least one query.
        ///   - blockAttention: The attention of one block. Tests replace it to record the blocks.
        init(
            maximumPairs: Int = FusedAttentionCache.defaultMaximumPairs,
            blockAttention: @escaping BlockAttention = {
                MLXFast.scaledDotProductAttention(
                    queries: $0,
                    keys: $1,
                    values: $2,
                    scale: $3,
                    mask: .none,
                    forceFused: $4
                )
            }
        ) {
            self.maximumPairs = maximumPairs
            self.blockAttention = blockAttention
            super.init()
        }

        override func makeMask(
            n: Int,
            windowSize: Int?,
            returnArray: Bool
        ) -> MLXFast.ScaledDotProductAttentionMaskMode {
            .none
        }

        func updateAndAttend(
            queries: MLXArray,
            keys: MLXArray,
            values: MLXArray,
            scale: Float,
            mask: MLXFast.ScaledDotProductAttentionMaskMode
        ) -> MLXArray {
            let queryCount = queries.dim(2)
            let blockSize = max(1, maximumPairs / keys.dim(2))
            let blocks = stride(from: 0, to: queryCount, by: blockSize).map { start in
                let end = min(start + blockSize, queryCount)
                let isLong = end - start > Self.shortQueryCount
                return blockAttention(queries[0..., 0..., start ..< end], keys, values, scale, isLong)
            }
            return blocks.count == 1 ? blocks[0] : concatenated(blocks, axis: 2)
        }
    }
#endif
