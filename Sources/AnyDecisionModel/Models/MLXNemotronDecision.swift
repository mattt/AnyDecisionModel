import Foundation

#if MLX
    import Hub
    import Jinja
    import MLX
    import MLXLLM
    import MLXLMCommon
    import Tokenizers

    // MARK: - Loading

    /// Loads Nemotron Decision models, whose `model_type` is `ministral3`.
    ///
    /// mlx-swift-lm 3.33 has a Ministral 3 text model, `Mistral3TextModel`,
    /// but registers it only for the `mistral3` model type.
    /// This factory has its own registry,
    /// so that the package doesn't change the registry that every `LLMModelFactory.shared` caller uses.
    let nemotronDecisionModelFactory = LLMModelFactory(
        typeRegistry: ModelTypeRegistry(creators: [
            "ministral3": { data in
                Mistral3TextModel(try JSONDecoder().decode(Mistral3TextConfiguration.self, from: data))
            }
        ]),
        modelRegistry: AbstractModelRegistry()
    )

    /// The files of a Nemotron Decision checkpoint that the prompt and readout read,
    /// and the model's output projection.
    ///
    /// The output embedding is used only inside `ModelContainer.perform`,
    /// which serializes access across all sessions that share the container.
    final class NemotronDecisionResources: @unchecked Sendable {
        /// The checkpoint's `decision.json`.
        let configuration: NemotronDecisionPrompt.Configuration

        /// The checkpoint's `decision_template.jinja`.
        let template: Template

        /// The special tokens that Transformers passes to a template, such as `bos_token`.
        let specialTokens: [String: String]

        /// Every added token of the tokenizer.
        let addedTokens: [String]

        /// The added tokens that user text can't write as tokens.
        let controlTokens: [String]

        /// The largest number of tokens in one read.
        let maximumTokens: Int

        /// The model's output projection, which the readout applies to the readout token.
        let outputEmbedding: OutputEmbedding

        private let directory: URL
        private let cachedPlainTokenizer = Locked<(any Tokenizers.Tokenizer)?>(nil)

        /// The files that a Nemotron Decision model needs besides the weights.
        static let fileNames = ["decision.json", "decision_template.jinja", "tokenizer.json"]

        /// Reads the checkpoint's files and replaces the model's output projection.
        ///
        /// - Parameters:
        ///   - directory: The model directory.
        ///   - modelConfiguration: The model's `config.json`.
        ///   - model: The loaded model.
        init(directory: URL, modelConfiguration: Data, model: any LanguageModel) throws {
            let missing = Self.fileNames.filter {
                !FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path)
            }
            guard missing.isEmpty else {
                throw DecisionError.modelUnavailable(
                    "The Nemotron Decision model has no \(missing.joined(separator: " or ")). "
                        + "Copy the files from the original checkpoint into the MLX model directory."
                )
            }
            self.directory = directory
            configuration = try NemotronDecisionPrompt.Configuration(
                data: Data(contentsOf: directory.appendingPathComponent("decision.json"))
            )
            let source = try String(
                contentsOf: directory.appendingPathComponent("decision_template.jinja"),
                encoding: .utf8
            )
            // Transformers renders chat templates with these options.
            template = try Template(source, with: .init(lstripBlocks: true, trimBlocks: true))

            let tokenizerData = try Data(contentsOf: directory.appendingPathComponent("tokenizer.json"))
            let tokenizerObject = try JSONSerialization.jsonObject(with: tokenizerData) as? [String: Any] ?? [:]
            let added = (tokenizerObject["added_tokens"] as? [[String: Any]] ?? []).compactMap {
                token -> (content: String, special: Bool)? in
                guard let content = token["content"] as? String else { return nil }
                return (content, token["special"] as? Bool ?? false)
            }
            addedTokens = added.map(\.content)

            let tokenizerConfig =
                (try? Data(contentsOf: directory.appendingPathComponent("tokenizer_config.json")))
                .flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] } ?? [:]
            // As Transformers' `_get_control_tokens`:
            // special tokens, and the tokenizer's chat control tokens,
            // or the added tokens that the template's text contains if it names none.
            if let chatControlTokens = tokenizerConfig["chat_control_tokens"] as? [String] {
                let named = Set(chatControlTokens)
                controlTokens = added.filter { $0.special || named.contains($0.content) }.map(\.content)
            } else {
                controlTokens = added.filter { token in
                    token.special
                        || (source.contains(token.content)
                            && !token.content.allSatisfy(\.isWhitespace))
                }
                .map(\.content)
            }
            var specialTokens: [String: String] = [:]
            for key in ["bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token"] {
                let value = tokenizerConfig[key]
                if let text = value as? String ?? (value as? [String: Any])?["content"] as? String {
                    specialTokens[key] = text
                }
            }
            self.specialTokens = specialTokens

            let modelObject = try? JSONSerialization.jsonObject(with: modelConfiguration) as? [String: Any]
            let positions = modelObject?["max_position_embeddings"] as? Int ?? .max
            maximumTokens = min(configuration.maximumInputTokens, positions)

            outputEmbedding = try OutputEmbedding.replacingOutputProjection(in: model)
        }

        /// Returns an encoder that renders and tokenizes reads with a tokenizer.
        func encoder(tokenizer: any MLXLMCommon.Tokenizer) -> NemotronDecisionPrompt.Encoder {
            NemotronDecisionPrompt.Encoder(
                addedTokens: addedTokens,
                controlTokens: controlTokens,
                render: { [template, specialTokens] content, part in
                    var context: [String: Value] = [
                        "messages": .array([.object(["role": .string("user"), "content": .string("")])]),
                        "add_generation_prompt": .boolean(false),
                    ]
                    for (key, value) in specialTokens {
                        context[key] = .string(value)
                    }
                    context["decision_content"] = .string(content)
                    context["decision_part"] = .string(part.rawValue)
                    return try template.render(context)
                },
                encode: { tokenizer.encode(text: $0, addSpecialTokens: false) },
                encodePlain: { [self] text in try plainTokenizer().encode(text: text, addSpecialTokens: false) },
                tokenID: { tokenizer.convertTokenToId($0) }
            )
        }

        /// Returns a tokenizer that recognizes no added tokens,
        /// as Transformers' `_encode_without_added_tokens` encodes text.
        ///
        /// The tokenizer is built on first use,
        /// because only a state or question with the text of a control token needs it.
        private func plainTokenizer() throws -> any Tokenizers.Tokenizer {
            if let tokenizer = cachedPlainTokenizer.withLock({ $0 }) { return tokenizer }
            func config(_ file: String, removingAddedTokens: Bool) throws -> Config {
                let data = try Data(contentsOf: directory.appendingPathComponent(file))
                var object = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
                if removingAddedTokens {
                    object["added_tokens"] = [Any]()
                    object["added_tokens_decoder"] = [String: Any]()
                }
                return Config(Dictionary(uniqueKeysWithValues: object.map { ($0.key as NSString, $0.value) }))
            }
            let tokenizer = try AutoTokenizer.from(
                tokenizerConfig: config("tokenizer_config.json", removingAddedTokens: true),
                tokenizerData: config("tokenizer.json", removingAddedTokens: true)
            )
            cachedPlainTokenizer.withLock { $0 = tokenizer }
            return tokenizer
        }
    }

    // MARK: - Reads

    /// The state's keys and values for one session's throughput reads.
    ///
    /// The cache is read and written only inside `ModelContainer.perform`,
    /// which serializes access across all sessions that share the container.
    final class NemotronDecisionStateCache: @unchecked Sendable {
        var tokens: [Int] = []
        var layers: [any KVCache]?
    }

    /// Runs the reads of a Nemotron Decision request.
    enum NemotronDecisionReader {
        /// Maps the public layout to the prompt's layout.
        static func layout(_ layout: MLXDecisionModel.AttentionLayout?) -> NemotronDecisionPrompt.Layout? {
            switch layout {
            case .stateSeesOwnQuestion: .stateSeesOwnQuestion
            case .stateSeesNoQuestions: .stateSeesNoQuestions
            case nil: nil
            }
        }

        /// Answers a request.
        ///
        /// The reads are tokenized outside the container's lock,
        /// so that tokenization can run during the GPU work of other sessions.
        static func decide(
            _ request: DecisionRequest,
            layout: MLXDecisionModel.AttentionLayout?,
            model: MLXDecisionModel,
            resources: NemotronDecisionResources,
            tokenizer: any MLXLMCommon.Tokenizer,
            stateCache: NemotronDecisionStateCache,
            container: ModelContainer
        ) async throws -> DecisionSession.Response {
            let layout = try resources.configuration.layout(choosing: Self.layout(layout))
            let start = ContinuousClock.now
            let prepared = try prepare(request, resources: resources, tokenizer: tokenizer)
            let preparationDuration = start.duration(to: .now)
            return try await container.perform { context in
                try respond(
                    to: request,
                    prepared: prepared,
                    layout: layout,
                    model: model,
                    resources: resources,
                    stateCache: stateCache,
                    preparationDuration: preparationDuration,
                    languageModel: context.model
                )
            }
        }

        /// Fills the session's state cache for a state, if the layout reads the state once.
        static func prewarm(
            for state: DecisionState,
            layout: MLXDecisionModel.AttentionLayout?,
            resources: NemotronDecisionResources,
            tokenizer: any MLXLMCommon.Tokenizer,
            stateCache: NemotronDecisionStateCache,
            container: ModelContainer
        ) async throws {
            guard try resources.configuration.layout(choosing: Self.layout(layout)) == .stateSeesNoQuestions else {
                return
            }
            let tokens = try NemotronDecisionPrompt.stateTokens(
                stateContent: NemotronDecisionPrompt.stateContent(state),
                configuration: resources.configuration,
                encoder: resources.encoder(tokenizer: tokenizer)
            )
            guard tokens.count < resources.maximumTokens else { return }
            try await container.perform { context in
                _ = try fillState(tokens, stateCache: stateCache, model: context.model)
            }
        }

        /// Tokenizes the reads of a request after checking it against the checkpoint's limits.
        static func prepare(
            _ request: DecisionRequest,
            resources: NemotronDecisionResources,
            tokenizer: any MLXLMCommon.Tokenizer
        ) throws -> NemotronDecisionPrompt.Prepared {
            try resources.configuration.capabilities.validate(request.questions, about: request.state)
            return try NemotronDecisionPrompt.prepare(
                state: request.state,
                questions: request.questions,
                configuration: resources.configuration,
                encoder: resources.encoder(tokenizer: tokenizer),
                maximumTokens: resources.maximumTokens
            )
        }

        /// Evaluates every read and returns the answers.
        ///
        /// With ``NemotronDecisionPrompt/Layout/stateSeesOwnQuestion``,
        /// each question is read with its own copy of the state in one forward pass.
        /// With ``NemotronDecisionPrompt/Layout/stateSeesNoQuestions``,
        /// the state is read once, attending only to itself,
        /// and each question is read on a copy of the state's keys and values,
        /// so that it attends to the state and to its own tokens,
        /// at positions that start after the state.
        /// The session keeps the state's keys and values for later requests.
        static func respond(
            to request: DecisionRequest,
            prepared: NemotronDecisionPrompt.Prepared,
            layout: NemotronDecisionPrompt.Layout,
            model: MLXDecisionModel,
            resources: NemotronDecisionResources,
            stateCache: NemotronDecisionStateCache,
            preparationDuration: Duration,
            languageModel: any LanguageModel
        ) throws -> DecisionSession.Response {
            var answers: [Answer] = []
            var diagnostics: [DecisionSession.Diagnostics] = []
            var inputTokenCount = 0

            var state: [any KVCache] = []
            var stateDuration = Duration.zero
            if layout == .stateSeesNoQuestions {
                let start = ContinuousClock.now
                state = try fillState(prepared.stateTokens, stateCache: stateCache, model: languageModel)
                stateDuration = start.duration(to: .now)
                inputTokenCount += prepared.stateTokens.count
            }

            let shared = (preparationDuration + stateDuration) / max(1, request.questions.count)
            for (index, question) in request.questions.enumerated() {
                try Task.checkCancellation()
                let start = ContinuousClock.now
                let hidden: MLXArray
                let cachedTokenCount: Int
                let evaluatedTokenCount: Int
                switch layout {
                case .stateSeesOwnQuestion:
                    let tokens = prepared.stateTokens + prepared.questionTokens[index]
                    hidden = forward(tokens, cache: try emptyCache(for: languageModel), model: languageModel)
                    cachedTokenCount = 0
                    evaluatedTokenCount = tokens.count
                case .stateSeesNoQuestions:
                    let tokens = prepared.questionTokens[index]
                    hidden = forward(tokens, cache: state.map { $0.copy() }, model: languageModel)
                    cachedTokenCount = prepared.stateTokens.count
                    evaluatedTokenCount = tokens.count
                }
                inputTokenCount += evaluatedTokenCount

                let rows = resources.outputEmbedding.rows(MLXArray(prepared.candidates[index].map { Int32($0) }))
                let logits = matmul(rows, hidden[-1]).asType(.float32).asArray(Float.self)
                answers.append(
                    NemotronDecisionPrompt.answer(
                        for: question,
                        rendered: prepared.questions[index],
                        logits: logits.map(Double.init),
                        configuration: resources.configuration,
                        calibration: model.calibration
                    )
                )
                diagnostics.append(
                    DecisionSession.Diagnostics(
                        // The option codes are the question's whole answer space, as in vLLM.
                        allowedAnswerMass: 1,
                        cachedTokenCount: cachedTokenCount,
                        evaluatedTokenCount: evaluatedTokenCount,
                        duration: shared + start.duration(to: .now)
                    )
                )
            }

            return DecisionSession.Response(
                modelID: model.modelID,
                answers: answers,
                usage: DecisionSession.Usage(inputTokenCount: inputTokenCount, outputTokenCount: 0),
                diagnostics: diagnostics
            )
        }

        /// Returns the state's keys and values,
        /// from the session's state cache if it holds the same tokens,
        /// or from one forward pass in which the state attends only to itself.
        static func fillState(
            _ tokens: [Int],
            stateCache: NemotronDecisionStateCache,
            model: any LanguageModel
        ) throws -> [any KVCache] {
            if stateCache.tokens == tokens, let layers = stateCache.layers {
                return layers
            }
            stateCache.layers = nil
            try Task.checkCancellation()
            let cache = try emptyCache(for: model)
            _ = forward(tokens, cache: cache, model: model)
            eval(cache.flatMap(\.state))
            stateCache.tokens = tokens
            stateCache.layers = cache
            return cache
        }

        /// Returns an empty bidirectional cache with one layer for each of the model's layers.
        static func emptyCache(for model: any LanguageModel) throws -> [any KVCache] {
            try model.newCache(parameters: nil).map { _ in BidirectionalKVCache() }
        }

        /// Returns the model's final hidden states for tokens after a cache,
        /// with shape `[tokens.count, hiddenSize]`.
        ///
        /// The tokens run in one forward pass,
        /// because a token attends to the tokens after it.
        static func forward(_ tokens: [Int], cache: [any KVCache], model: any LanguageModel) -> MLXArray {
            let input = MLXArray(tokens.map { Int32($0) })[.newAxis]
            return model(input, cache: cache)[0]
        }
    }
#endif
