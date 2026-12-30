import Foundation

#if MLX
    import HuggingFace
    import MLX
    import MLXHuggingFace
    import MLXLLM
    import MLXLMCommon
    import MLXNN
    import MLXVLM
    import Tokenizers

    /// A decision model that runs a causal language model locally with MLX.
    ///
    /// The model reads decisions from next-token probabilities in one forward pass,
    /// with no text generation.
    /// For each allowed answer label, it sums the probability of the label's
    /// single-token variants, then normalizes across the allowed answers.
    /// The model converts half-precision parameters to float32 when it loads,
    /// so the forward pass and the logits are float32.
    ///
    /// Choice options are labeled A to Z, so a choice can have at most 26 options.
    /// Score levels are labeled 0 to 9, so a score can have at most 10 levels.
    /// ``PromptFormat/nemotronDecision(layout:)`` uses the checkpoint's codes and limits instead,
    /// and ``PromptFormat/senseNovaDecision`` allows 255 options.
    ///
    /// Sessions share loaded weights.
    /// With ``prefixCaching``, which is off by default,
    /// each session that uses the standard or d1 prompt
    /// keeps its own cache for the prompt prefix that contains the state,
    /// and every question runs on a copy of that cache.
    /// ``PromptFormat/nemotronDecision(layout:)`` and ``PromptFormat/senseNovaDecision`` don't use this cache.
    ///
    /// Probabilities are raw by default. Set ``calibration`` to apply a fitted calibration.
    ///
    /// ```swift
    /// let model = MLXDecisionModel(modelID: "mlx-community/Qwen3-4B-Instruct-2507-4bit")
    /// ```
    ///
    /// The model also runs Liquid AI's d1 decision models on LFM2-VL,
    /// such as `LiquidAI/d1-3B-MLX-8bit`, with their own prompt and next-token readout.
    /// It also runs NVIDIA's Nemotron Decision models, such as Nemotron 3.5 Decision 8B,
    /// which don't read next-token probabilities:
    /// the model reads the state and each question with attention in both directions,
    /// and reads each answer from the logits of the option codes at a readout token.
    /// It also runs SenseNova Decision models, such as SenseNova Decision 4B, on text and JSON states,
    /// which read each answer from a classifier at a readout token.
    /// See ``PromptFormat``.
    public struct MLXDecisionModel: DecisionModel {
        /// How the model writes prompts and reads answers.
        #if hasAttribute(nonexhaustive)
            @nonexhaustive
        #endif
        public enum PromptFormat: Hashable, Sendable {
            /// Selects the format from the model's `config.json` when the model loads.
            ///
            /// A model whose `model_type` is `lfm2_vl`
            /// and whose `auto_map.AutoModel` ends in `.D1Model` uses ``d1LFM2``.
            /// A model whose `architectures` include `NemotronForDecision`
            /// uses ``nemotronDecision(layout:)`` with the checkpoint's layout.
            /// A model whose `architectures` include `SenseNovaDecisionModel`
            /// uses ``senseNovaDecision``.
            /// Every other model uses ``standard``.
            case automatic

            /// The package's prompt for causal language models.
            ///
            /// The prompt has the system prompt and a user message with the state and the question,
            /// written with the model's chat template.
            /// Binary answers are read from "yes" and "no",
            /// choices from A to Z, and scores from 0 to 9.
            /// Each answer sums the probability of its label's single-token variants.
            case standard

            /// The prompt and readout of Liquid AI's d1 decision models on LFM2-VL, such as d1-3B.
            ///
            /// This format doesn't cover d1 models on LFM3, such as d1-2B and d1-Omni-2B,
            /// which use a different prompt and readout.
            ///
            /// This follows `prompt.py` in the
            /// [LiquidAI/d1-3B](https://huggingface.co/LiquidAI/d1-3B) repository:
            /// a user turn with the state, then `QUESTION:`, the question, and its reply instructions,
            /// with no system prompt.
            /// A JSON state is written with an indent of two spaces and sorted keys.
            /// Choice options get d1's option codes,
            /// and each answer scores the largest log-probability among its token variants.
            /// ``MLXDecisionModel/systemPrompt`` and ``MLXDecisionModel/closedThinkFallback``
            /// don't apply.
            case d1LFM2

            /// The prompt, attention, and readout of NVIDIA's Nemotron Decision models,
            /// such as Nemotron 3.5 Decision 8B.
            ///
            /// This follows `decision_utils.py` in the
            /// [nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16)
            /// repository.
            /// The model reads the state and each question in one JSON object,
            /// with attention in both directions,
            /// and reads each answer from the logits of the option codes
            /// at the question's readout token.
            /// This is readout scoring, not next-token scoring:
            /// the readout token is part of the input,
            /// and the option codes are the question's whole answer space,
            /// so each answer's ``DecisionSession/Diagnostics/allowedAnswerMass`` is 1.
            /// The option codes, the temperatures, and the limits come from the checkpoint's `decision.json`.
            /// The prompt comes from the checkpoint's `decision_template.jinja`, not its chat template.
            /// The model directory must have the checkpoint's `decision.json`,
            /// `decision_template.jinja`, and `tokenizer.json`,
            /// and also `tokenizer_config.json`,
            /// which the model reads to encode the text of a control token in a state or question.
            ///
            /// In throughput mode, each answer's ``DecisionSession/Diagnostics/duration``
            /// includes a share of the time that the state's forward pass took.
            ///
            /// The state must be text or JSON, with finite numbers.
            /// ``MLXDecisionModel/systemPrompt``, ``MLXDecisionModel/closedThinkFallback``,
            /// ``MLXDecisionModel/rotationDebiasing``, ``MLXDecisionModel/prefixCaching``,
            /// and ``MLXDecisionModel/maximumBatchSize`` don't apply.
            ///
            /// - Parameter layout: How the state and the questions attend to each other,
            ///   or `nil` for the layout in the checkpoint's `decision.json`.
            case nemotronDecision(layout: AttentionLayout? = nil)

            /// The prompt, attention, and readout of SenseNova Decision models,
            /// such as SenseNova Decision 4B, for questions about text.
            ///
            /// This follows `processing.py` and `model.py` in the
            /// [sensenova/SenseNova-Decision-4B](https://huggingface.co/sensenova/SenseNova-Decision-4B)
            /// repository.
            /// The model reads the state and one question in each forward pass.
            /// Its full-attention layers attend in both directions,
            /// and its Gated DeltaNet layers read from start to end.
            /// A classifier that is separate from the token embedding
            /// gives one logit for each option at the prompt's last token,
            /// and the options are the question's whole answer space,
            /// so each answer's ``DecisionSession/Diagnostics/allowedAnswerMass`` is 1.
            ///
            /// A choice can have at most 255 options and a score at most 10 levels.
            /// A prompt can have at most 262,144 tokens,
            /// and fewer if its estimated memory is more than the device recommends for the GPU.
            /// A longer prompt throws ``DecisionError/unsupportedQuestion(index:reason:)`` before inference.
            /// A binary question lists true before false,
            /// as the publisher's code does for a question without criteria.
            ///
            /// The model must be a checkpoint
            /// that `scripts/convert-sensenova-decision.py` converted,
            /// such as `mattt/SenseNova-Decision-4B-MLX-8bit`.
            /// The script writes 8-bit weights by default.
            /// It can also write 4-bit weights, which take less memory but change more answers.
            /// The state must be text, or JSON with finite numbers
            /// that is an object, an array, or a string.
            /// The model's image, video, box, and event-time inputs aren't supported.
            /// ``MLXDecisionModel/systemPrompt``, ``MLXDecisionModel/closedThinkFallback``,
            /// ``MLXDecisionModel/rotationDebiasing``, ``MLXDecisionModel/prefixCaching``,
            /// and ``MLXDecisionModel/maximumBatchSize`` don't apply.
            case senseNovaDecision
        }

        /// How a Nemotron Decision model's state and questions attend to each other.
        ///
        /// See ``PromptFormat/nemotronDecision(layout:)``.
        #if hasAttribute(nonexhaustive)
            @nonexhaustive
        #endif
        public enum AttentionLayout: Hashable, Sendable {
            /// The model reads each question with its own copy of the state,
            /// and the state attends to the question.
            ///
            /// This is the checkpoint's accuracy mode, `state_sees_own_question`.
            /// Each question costs one forward pass over the state and the question.
            case stateSeesOwnQuestion

            /// The model reads the state once, attending only to itself,
            /// and then reads each question after it.
            ///
            /// This is the checkpoint's throughput mode, `state_sees_no_questions`.
            /// Each question costs one forward pass over the question's tokens only.
            /// A session keeps the state's keys and values for its next request with the same state.
            case stateSeesNoQuestions
        }

        /// The default system prompt for local decision models.
        public static let defaultSystemPrompt = TokenScoring.defaultSystemPrompt

        /// The default for the largest number of prompts evaluated together in one forward pass.
        public static let defaultMaximumBatchSize = 16

        /// The Hugging Face model identifier.
        public let modelID: String

        /// The Hugging Face Hub client used for downloads, or `nil` for the default client.
        public let hub: HubClient?

        /// A local directory with the model files, or `nil` to download the model.
        public let directory: URL?

        private let downloadHub: HubClient?
        let cacheKey: String

        /// The calibration applied to answer probabilities, or `nil` for raw probabilities.
        public var calibration: Calibration?

        /// Whether choice questions are asked once per rotation of the option order
        /// and the results averaged.
        ///
        /// This reduces position bias and requires one prompt evaluation per option.
        /// Several of these evaluations can share a batched forward pass.
        /// It is off by default.
        public var rotationDebiasing: Bool

        /// Whether sessions reuse a cache for the shared prompt prefix.
        ///
        /// This is off by default.
        /// mlx-swift 0.31.6 and earlier include MLX 0.31.1,
        /// whose Metal attention kernel applies the causal mask incorrectly
        /// for some split-prefill shapes.
        /// MLX 0.31.2 fixes this.
        /// For models whose layers use plain key-value caches, such as Qwen3,
        /// the model passes an explicit causal mask array instead of the affected symbolic mask.
        /// Enable it only after checking cached results for the selected model and workload.
        public var prefixCaching: Bool

        /// Whether to append a closed thinking block when the prompt has none.
        ///
        /// Enable this for reasoning models whose chat templates ignore
        /// `enable_thinking: false`.
        /// The tokenizer must have both `<think>` and `</think>` markers.
        /// This option is off by default because models without a thinking mode
        /// can also have these markers.
        /// The ``PromptFormat/d1LFM2`` format ignores it,
        /// including when ``PromptFormat/automatic`` selects that format.
        public var closedThinkFallback: Bool

        /// The system prompt.
        ///
        /// The ``PromptFormat/d1LFM2`` format has no system prompt and ignores this value,
        /// including when ``PromptFormat/automatic`` selects that format.
        public var systemPrompt: String

        /// The largest number of prompts evaluated together in one forward pass.
        ///
        /// When a request has several questions, or a choice with rotation debiasing,
        /// the model evaluates their prompts in batches of up to this size.
        /// Only the session's prefix cache can share evaluation across prompts.
        /// Batches also stay within fixed limits on padded tokens and cache memory.
        /// Batching applies to models whose layers use plain key-value caches, such as Qwen3;
        /// other models evaluate each prompt separately.
        /// Set it to 1 to evaluate each prompt separately.
        /// Values less than 1 are clamped to 1.
        /// It defaults to ``defaultMaximumBatchSize``.
        public var maximumBatchSize: Int {
            didSet { maximumBatchSize = max(1, maximumBatchSize) }
        }

        /// How the model writes prompts and reads answers.
        ///
        /// It defaults to ``PromptFormat/automatic``,
        /// which uses ``PromptFormat/d1LFM2`` for d1 models on LFM2-VL,
        /// ``PromptFormat/nemotronDecision(layout:)`` for Nemotron Decision models,
        /// ``PromptFormat/senseNovaDecision`` for SenseNova Decision models,
        /// and ``PromptFormat/standard`` for other models.
        public var promptFormat: PromptFormat

        /// The limits on MLX's cache of GPU buffers while the model works and while it is idle.
        ///
        /// It defaults to ``GPUMemoryConfiguration/automatic``.
        /// The limit is one setting for the whole process.
        /// See ``GPUMemoryConfiguration`` for when the model changes it.
        public let gpuMemory: GPUMemoryConfiguration

        /// Creates an MLX decision model.
        ///
        /// - Parameters:
        ///   - modelID: The Hugging Face model identifier.
        ///   - hub: A Hugging Face Hub client for downloads. Pass `nil` for the default client.
        ///   - directory: A local directory with the model files.
        ///     If you pass a directory, the model loads from it instead of downloading.
        ///   - calibration: A calibration for answer probabilities. Pass `nil` for raw probabilities.
        ///   - rotationDebiasing: Whether to average choice results over rotations of the option order.
        ///   - prefixCaching: Whether sessions reuse a cache for the shared prompt prefix.
        ///   - closedThinkFallback: Whether to append a closed thinking block
        ///     if the template omits it and the tokenizer has thinking markers.
        ///     Defaults to `false`.
        ///     The ``PromptFormat/d1LFM2`` format ignores it.
        ///   - systemPrompt: The system prompt.
        ///     The ``PromptFormat/d1LFM2`` format ignores it.
        ///   - maximumBatchSize: The largest number of prompts evaluated together in one forward pass.
        ///     Defaults to ``defaultMaximumBatchSize``.
        ///   - promptFormat: How the model writes prompts and reads answers.
        ///     Defaults to ``PromptFormat/automatic``.
        ///   - gpuMemory: The limits on MLX's cache of GPU buffers, which the whole process shares.
        ///     Defaults to ``GPUMemoryConfiguration/automatic``.
        public init(
            modelID: String,
            hub: HubClient? = nil,
            directory: URL? = nil,
            calibration: Calibration? = nil,
            rotationDebiasing: Bool = false,
            prefixCaching: Bool = false,
            closedThinkFallback: Bool = false,
            systemPrompt: String = MLXDecisionModel.defaultSystemPrompt,
            maximumBatchSize: Int = MLXDecisionModel.defaultMaximumBatchSize,
            promptFormat: PromptFormat = .automatic,
            gpuMemory: GPUMemoryConfiguration = .automatic
        ) {
            self.modelID = modelID
            self.hub = hub
            self.directory = directory
            if let directory {
                self.downloadHub = nil
                self.cacheKey = directory.standardizedFileURL.path
            } else {
                let client = hub ?? HubClient()
                self.downloadHub = client
                self.cacheKey = "\(client.host.absoluteString):\(modelID)"
            }
            self.calibration = calibration
            self.rotationDebiasing = rotationDebiasing
            self.prefixCaching = prefixCaching
            self.closedThinkFallback = closedThinkFallback
            self.systemPrompt = systemPrompt
            self.maximumBatchSize = max(1, maximumBatchSize)
            self.promptFormat = promptFormat
            self.gpuMemory = gpuMemory
        }

        /// The limits of the model's requests.
        ///
        /// With ``PromptFormat/nemotronDecision(layout:)``,
        /// the limits come from the checkpoint's `decision.json`,
        /// which the model reads when it loads,
        /// so the capabilities have no fixed limit on questions, options, or levels,
        /// and a request over the checkpoint's limits throws when the model reads it.
        /// ``PromptFormat/senseNovaDecision`` allows 255 choice options and 10 score levels.
        /// Every other format, including ``PromptFormat/automatic``,
        /// allows 26 choice options and 10 score levels.
        public var capabilities: DecisionCapabilities {
            if case .nemotronDecision = promptFormat {
                return DecisionCapabilities(
                    maximumChoiceOptions: nil,
                    maximumScoreLevels: nil,
                    probabilitySource: .native
                )
            }
            if promptFormat == .senseNovaDecision {
                return SenseNovaDecisionPrompt.capabilities
            }
            return DecisionCapabilities(
                maximumChoiceOptions: TokenScoring.choiceLabels.count,
                maximumScoreLevels: TokenScoring.scoreLabels.count,
                probabilitySource: .native
            )
        }

        public func makeExecutor() -> any DecisionModelExecutor {
            MLXDecisionExecutor(model: self)
        }

        /// Whether the weights for this model are loaded.
        public var isLoaded: Bool {
            containerCache.isLoaded(cacheKey)
        }

        /// Removes this model's weights from the shared cache.
        ///
        /// Requests in progress keep the weights until they finish.
        /// A session's next request loads the weights again.
        /// Sessions of a Nemotron Decision model drop their state's keys and values,
        /// and a state that a request filled before the removal isn't kept.
        ///
        /// This also sets the idle limit on MLX's cache and can free its buffers,
        /// as ``GPUMemoryConfiguration`` describes.
        public func removeFromCache() {
            containerCache.remove(cacheKey)
            NemotronDecisionStateCache.clearAll(forModelKey: cacheKey)
            GPUMemoryManager.shared.evict()
        }

        /// Removes all MLX decision models from the shared cache.
        ///
        /// Like ``removeFromCache()``, this can free the buffers in MLX's cache.
        public static func removeAllFromCache() {
            containerCache.removeAll()
            NemotronDecisionStateCache.clearAll(forModelKey: nil)
            GPUMemoryManager.shared.evict()
        }

        /// Returns the format that applies to a loaded model.
        ///
        /// - Parameters:
        ///   - declaresD1LFM2: Whether the model's `config.json` declares a d1 model.
        ///   - declaresNemotronDecision: Whether the model's `config.json` declares a Nemotron Decision model.
        ///   - declaresSenseNovaDecision: Whether the model's `config.json` declares a SenseNova Decision model.
        func resolvedFormat(
            declaresD1LFM2: Bool,
            declaresNemotronDecision: Bool = false,
            declaresSenseNovaDecision: Bool = false
        ) -> PromptFormat {
            guard promptFormat == .automatic else { return promptFormat }
            if declaresNemotronDecision { return .nemotronDecision() }
            if declaresSenseNovaDecision { return .senseNovaDecision }
            return declaresD1LFM2 ? .d1LFM2 : .standard
        }

        /// Returns the format that applies to a loaded model,
        /// after checking that the format can read the model.
        ///
        /// - Throws: ``DecisionError/unsupportedOption(_:)``
        ///   if the format is ``PromptFormat/nemotronDecision(layout:)`` and the model isn't a Nemotron Decision model,
        ///   or if the model is a Nemotron Decision model and the format is another one.
        ///   A Nemotron Decision model's output projection reads only its option codes,
        ///   so the other formats can't read it.
        ///   The same applies to ``PromptFormat/senseNovaDecision`` and SenseNova Decision models,
        ///   whose classifier has no row for a token.
        func resolvedFormat(for loaded: LoadedModel) throws -> PromptFormat {
            let format = resolvedFormat(
                declaresD1LFM2: loaded.declaresD1LFM2,
                declaresNemotronDecision: loaded.nemotronDecision != nil,
                declaresSenseNovaDecision: loaded.senseNovaDecision != nil
            )
            let isNemotronFormat = if case .nemotronDecision = format { true } else { false }
            if isNemotronFormat != (loaded.nemotronDecision != nil) {
                throw DecisionError.unsupportedOption(
                    isNemotronFormat
                        ? "The nemotronDecision prompt format needs a model whose architectures include "
                            + "NemotronForDecision."
                        : "A Nemotron Decision model needs the nemotronDecision or automatic prompt format."
                )
            }
            let isSenseNovaFormat = format == .senseNovaDecision
            if isSenseNovaFormat != (loaded.senseNovaDecision != nil) {
                throw DecisionError.unsupportedOption(
                    isSenseNovaFormat
                        ? "The senseNovaDecision prompt format needs a model whose architectures include "
                            + "SenseNovaDecisionModel."
                        : "A SenseNova Decision model needs the senseNovaDecision or automatic prompt format."
                )
            }
            return format
        }

        /// Loads the model, or returns it from the shared cache.
        ///
        /// An LFM2-VL model (`model_type` `lfm2_vl`), such as d1, loads through `MLXVLM`,
        /// because `MLXLLM` doesn't have that architecture.
        /// Only the language model runs; the vision tower stays loaded but unused.
        /// A Nemotron Decision model (`architectures` with `NemotronForDecision`)
        /// loads through a factory that knows its `ministral3` model type,
        /// with its `decision.json`, `decision_template.jinja`, and tokenizer files,
        /// and its output projection is replaced so that the model returns hidden states.
        /// A SenseNova Decision model (`architectures` with `SenseNovaDecisionModel`)
        /// loads through a factory that gives the Qwen3.5 text model the checkpoint's classifier.
        /// Every other model loads through `MLXLLM`.
        /// The loader depends only on `config.json`, not on ``promptFormat``,
        /// because models with the same directory or the same hub endpoint and model ID share a container.
        /// The model chooses the factory itself instead of calling `loadModelContainer`,
        /// which tries `MLXVLM` before `MLXLLM`
        /// and would load model types that both register, such as `gemma3`, as vision models.
        func loadModel() async throws -> LoadedModel {
            let modelID = modelID
            let hub = downloadHub
            let directory = directory
            do {
                return try await containerCache.value(for: cacheKey) {
                    // mlx-swift-lm 3 takes explicit downloader and tokenizer loaders.
                    // The macros back them with HubClient and AutoTokenizer.
                    let tokenizerLoader = #huggingFaceTokenizerLoader()
                    let downloader = hub.map { #hubDownloader($0) }

                    let configuration: Data
                    if let directory {
                        configuration = try Data(contentsOf: directory.appendingPathComponent("config.json"))
                    } else {
                        let snapshot = try await downloader!.download(
                            id: modelID,
                            revision: "main",
                            matching: ["config.json"],
                            useLatest: false,
                            progressHandler: { _ in }
                        )
                        configuration = try Data(contentsOf: snapshot.appendingPathComponent("config.json"))
                    }
                    let declaresD1LFM2 = D1LFM2Prompt.isD1LFM2Configuration(configuration)
                    let declaresNemotronDecision = NemotronDecisionPrompt.isNemotronDecisionConfiguration(configuration)
                    let declaresSenseNovaDecision =
                        SenseNovaDecisionPrompt.isSenseNovaDecisionConfiguration(configuration)
                    let architecture = ModelArchitecture(configuration: configuration)

                    /// Returns the model directory, with the files that mlx-swift-lm's loaders download.
                    func modelDirectory() async throws -> URL {
                        if let directory { return directory }
                        return try await downloader!.download(
                            id: modelID,
                            revision: "main",
                            matching: ["*.safetensors", "*.json", "*.jinja"],
                            useLatest: false,
                            progressHandler: { _ in }
                        )
                    }

                    let container: ModelContainer
                    var nemotronDirectory: URL?
                    if declaresNemotronDecision {
                        let modelDirectory = try await modelDirectory()
                        nemotronDirectory = modelDirectory
                        container = try await nemotronDecisionModelFactory.loadContainer(
                            from: modelDirectory,
                            using: tokenizerLoader
                        )
                    } else if declaresSenseNovaDecision {
                        container = try await senseNovaDecisionModelFactory.loadContainer(
                            from: modelDirectory(),
                            using: tokenizerLoader
                        )
                    } else if architecture == .lfm2VL {
                        container = try await VLMModelFactory.shared.loadContainer(
                            from: modelDirectory(),
                            using: tokenizerLoader
                        )
                    } else if let directory {
                        container = try await LLMModelFactory.shared.loadContainer(
                            from: directory,
                            using: tokenizerLoader
                        )
                    } else {
                        container = try await LLMModelFactory.shared.loadContainer(
                            from: downloader!,
                            using: tokenizerLoader,
                            configuration: ModelConfiguration(id: modelID, revision: "main")
                        )
                    }
                    let resourcesDirectory = nemotronDirectory
                    let (nemotronDecision, senseNovaDecision) = try await container.perform {
                        context -> (NemotronDecisionResources?, SenseNovaDecisionResources?) in
                        if declaresSenseNovaDecision {
                            let resources = try SenseNovaDecisionResources.convertingWeights(
                                of: context.model,
                                modelConfiguration: configuration,
                                tokenizer: context.tokenizer
                            )
                            return (nil, resources)
                        }
                        // A vision model's vision tower never runs, so it keeps its parameters.
                        convertFloatingPointParametersToFloat32(
                            context.model,
                            under: architecture == .lfm2VL ? "language_model" : nil
                        )
                        let nemotronDecision = try resourcesDirectory.map {
                            try NemotronDecisionResources(
                                directory: $0,
                                modelConfiguration: configuration,
                                model: context.model
                            )
                        }
                        return (nemotronDecision, nil)
                    }
                    return LoadedModel(
                        container: container,
                        declaresD1LFM2: declaresD1LFM2,
                        nemotronDecision: nemotronDecision,
                        senseNovaDecision: senseNovaDecision
                    )
                }
            } catch is CancellationError {
                throw CancellationError()
            } catch let error as DecisionError {
                throw error
            } catch {
                throw DecisionError.modelUnavailable(String(describing: error))
            }
        }
    }

    /// The architecture that decides which mlx-swift-lm library loads a model.
    enum ModelArchitecture: Equatable {
        /// A causal language model, which `MLXLLM` loads.
        case languageModel

        /// An LFM2-VL model (`model_type` `lfm2_vl`), which `MLXVLM` loads.
        case lfm2VL

        /// Reads the architecture from a model's `config.json`.
        init(configuration data: Data) {
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            self = object?["model_type"] as? String == "lfm2_vl" ? .lfm2VL : .languageModel
        }
    }

    /// A loaded model and what its `config.json` declares.
    struct LoadedModel: Sendable {
        let container: ModelContainer

        /// Whether the model's `config.json` declares a d1 model.
        let declaresD1LFM2: Bool

        /// The checkpoint files of a Nemotron Decision model, or `nil` for other models.
        var nemotronDecision: NemotronDecisionResources? = nil

        /// The tokenizer and limits of a SenseNova Decision model, or `nil` for other models.
        var senseNovaDecision: SenseNovaDecisionResources? = nil
    }

    /// Converts a model's half-precision parameters to float32,
    /// so that the forward pass computes in float32.
    ///
    /// Quantized weights keep their packed integer type;
    /// their scales and biases, norms, and unquantized weights become float32.
    ///
    /// In MLX 0.32, a half-precision matrix multiplication can round a row differently
    /// depending on how many rows the call has.
    /// So a prompt's logits depend on how much of it the prefix cache holds
    /// and on which other prompts share its batch.
    /// With Qwen3 4B 4-bit in bfloat16, one answer probability was 0.05, 0.10, 0.18, or 0.38,
    /// depending on prefix caching and batching;
    /// in float32, it was 0.075 on every path.
    /// The conversion makes Qwen3 4B 4-bit 11% larger, from 2.26 GB to 2.51 GB,
    /// and doubles the size of an unquantized half-precision model.
    ///
    /// - Parameters:
    ///   - model: The model.
    ///   - module: The key of the module whose parameters to convert,
    ///     or `nil` to convert every parameter.
    func convertFloatingPointParametersToFloat32(_ model: any LanguageModel, under module: String? = nil) {
        let parameters = model.parameters().flattened().compactMap { key, value -> (String, MLXArray)? in
            if let module, !key.hasPrefix(module + ".") { return nil }
            return isHalfPrecision(value) ? (key, value.asType(.float32)) : nil
        }
        guard !parameters.isEmpty else { return }
        model.update(parameters: ModuleParameters.unflattened(parameters))
        eval(model)
    }

    /// Returns the size that a model's parameters have
    /// after ``convertFloatingPointParametersToFloat32(_:under:)`` converts all of them, in bytes.
    ///
    /// This reads the shapes and types only, so it allocates nothing.
    func float32ByteCount(of model: any LanguageModel) -> Int {
        model.parameters().flattened().reduce(0) { count, parameter in
            let value = parameter.1
            return count + (isHalfPrecision(value) ? value.size * MemoryLayout<Float>.size : value.nbytes)
        }
    }

    /// Returns whether the conversion to float32 changes a parameter.
    private func isHalfPrecision(_ parameter: MLXArray) -> Bool {
        parameter.dtype == .bfloat16 || parameter.dtype == .float16
    }

    // MARK: - Shared weights

    private let containerCache = ModelCache<LoadedModel>()

    /// Lets one request at a time tokenize its prompts.
    private let tokenizationGate = AsyncMutex()

    // MARK: - Executor

    /// The prompt-prefix cache for one session.
    ///
    /// The cache is read and written only inside `ModelContainer.perform`,
    /// which serializes access across all sessions that share the container.
    private final class PrefixCache: @unchecked Sendable {
        var tokens: [Int] = []
        var layers: [any KVCache]?
        var state: DecisionState?
    }

    final class MLXDecisionExecutor: DecisionModelExecutor {
        let model: MLXDecisionModel
        private let memoryManager: GPUMemoryManager
        private let prefix = PrefixCache()
        private let tokenizer = Locked<(any MLXLMCommon.Tokenizer)?>(nil)

        /// The tokenizer and the throughput state of Nemotron Decision reads,
        /// bound to the container that produced them.
        let nemotronState: NemotronDecisionStateCache

        /// The number of tokens evaluated per forward pass when filling a cache.
        private let prefillStepSize = 512

        init(model: MLXDecisionModel, memoryManager: GPUMemoryManager = .shared) {
            self.model = model
            self.memoryManager = memoryManager
            self.nemotronState = NemotronDecisionStateCache(modelKey: model.cacheKey)
        }

        func prewarm(for state: DecisionState) async throws {
            try await memoryManager.withScope(model.gpuMemory) { try await fillCache(for: state) }
        }

        func decide(_ request: DecisionRequest) async throws -> DecisionSession.Response {
            try await memoryManager.withScope(model.gpuMemory) { try await answer(request) }
        }

        /// Loads the model and fills the session's cache for a state, if the session keeps one.
        private func fillCache(for state: DecisionState) async throws {
            let loaded = try await model.loadModel()
            let format = try model.resolvedFormat(for: loaded)
            if case .nemotronDecision(let layout) = format, let resources = loaded.nemotronDecision {
                let tokenizer = await nemotronState.tokenizer(for: loaded.container)
                try await NemotronDecisionReader.prewarm(
                    for: state,
                    layout: layout,
                    resources: resources,
                    tokenizer: tokenizer,
                    stateCache: nemotronState,
                    container: loaded.container
                )
                return
            }
            guard model.prefixCaching, loaded.senseNovaDecision == nil else { return }
            try await loaded.container.perform { context in
                try self.preparePrefix(for: state, format: format, context: context)
            }
        }

        /// Loads the model and answers a request, in the format that applies to the model.
        private func answer(_ request: DecisionRequest) async throws -> DecisionSession.Response {
            let questions = request.questions
            let state = request.state
            let loaded = try await model.loadModel()
            let container = loaded.container
            let format = try model.resolvedFormat(for: loaded)

            if case .nemotronDecision(let layout) = format, let resources = loaded.nemotronDecision {
                return try await NemotronDecisionReader.decide(
                    request,
                    layout: layout,
                    model: model,
                    resources: resources,
                    tokenizer: nemotronState.tokenizer(for: container),
                    stateCache: nemotronState,
                    container: container
                )
            }

            if let resources = loaded.senseNovaDecision {
                return try await SenseNovaDecisionReader.decide(
                    request,
                    model: model,
                    resources: resources,
                    container: container
                )
            }

            let tokenizer = await tokenizer(from: container)

            // Check every token mapping before running inference.
            let encode = { (text: String) in tokenizer.encode(text: text, addSpecialTokens: false) }
            let plans = try questions.enumerated().map { index, question -> Plan in
                let labels = TokenScoring.labels(for: question)
                var rotations = [Array(labels.indices)]
                if model.rotationDebiasing, case .choice = question {
                    rotations = labels.indices.map { r in
                        Array(labels.indices[r...]) + Array(labels.indices[..<r])
                    }
                }
                switch format {
                case .d1LFM2:
                    // d1's option codes can depend on the option order, so each rotation has its own tokens.
                    let prompts = try rotations.map { order in
                        let rendered = try D1LFM2Prompt.render(
                            question,
                            optionOrder: order,
                            index: index,
                            encode: encode
                        )
                        return PlannedPrompt(order: order, tokenMap: rendered.tokenGroups, d1Question: rendered)
                    }
                    return Plan(question: question, prompts: prompts)
                case .automatic, .standard, .nemotronDecision, .senseNovaDecision:
                    let tokenMap = try TokenScoring.tokenMap(for: labels, index: index, encode: encode)
                    let prompts = rotations.map { PlannedPrompt(order: $0, tokenMap: tokenMap, d1Question: nil) }
                    return Plan(question: question, prompts: prompts)
                }
            }

            // Prompt preparation needs only the CPU, so it runs outside the container's lock.
            // It can then run during the prefix prefill and during the GPU work of other sessions.
            async let prepared = tokenizationGate.withLock {
                let start = ContinuousClock.now
                let jobs = try await self.jobs(for: plans, about: state, tokenizer: tokenizer)
                return (jobs, start.duration(to: .now))
            }
            if model.prefixCaching {
                try await container.perform { context in
                    try self.preparePrefix(for: state, format: format, context: context)
                }
            }
            let (jobs, preparationDuration) = try await prepared

            return try await container.perform { context in
                try self.respond(
                    to: plans,
                    jobs: jobs,
                    format: format,
                    preparationDuration: preparationDuration,
                    context: context
                )
            }
        }

        private struct Plan: Sendable {
            let question: Question
            /// One prompt for each option-order rotation.
            let prompts: [PlannedPrompt]
        }

        /// One prompt for a question, before tokenization.
        private struct PlannedPrompt: Sendable {
            /// The order of the answers in the prompt, as indices into the question's answers.
            let order: [Int]
            /// The token IDs for each answer, in prompt order.
            let tokenMap: [[Int]]
            /// The rendered question for the d1 format, or `nil` for the standard format.
            let d1Question: D1LFM2Prompt.RenderedQuestion?
        }

        /// Returns the container's tokenizer.
        ///
        /// The container gives out its tokenizer under its lock,
        /// so the executor keeps it to not wait for the GPU work of other sessions again.
        private func tokenizer(from container: ModelContainer) async -> any MLXLMCommon.Tokenizer {
            if let tokenizer = tokenizer.withLock({ $0 }) { return tokenizer }
            let tokenizer = await container.tokenizer
            self.tokenizer.withLock { $0 = tokenizer }
            return tokenizer
        }

        /// The number of tasks that tokenize prompts at the same time.
        ///
        /// In measurements, tokenization got faster up to 4 tasks and slower above 6,
        /// so ``tokenizationGate`` also lets only one request tokenize at a time.
        private let tokenizationTaskCount = 4

        /// Renders and tokenizes one prompt for every question
        /// and for every option-order rotation of a choice.
        private func jobs(
            for plans: [Plan],
            about state: DecisionState,
            tokenizer: any MLXLMCommon.Tokenizer
        ) async throws -> [Job] {
            let prompts = plans.enumerated().flatMap { planIndex, plan in
                plan.prompts.map { (planIndex: planIndex, prompt: $0) }
            }
            let taskCount = min(tokenizationTaskCount, prompts.count)
            return try await withThrowingTaskGroup(of: [(Int, Job)].self) { group in
                for task in 0 ..< taskCount {
                    group.addTask {
                        try stride(from: task, to: prompts.count, by: taskCount).map { index in
                            try Task.checkCancellation()
                            let (planIndex, prompt) = prompts[index]
                            let tokens = try self.promptTokens(
                                state: state,
                                question: plans[planIndex].question,
                                prompt: prompt,
                                tokenizer: tokenizer
                            )
                            let job = Job(
                                planIndex: planIndex,
                                order: prompt.order,
                                tokens: tokens,
                                tokenMap: prompt.tokenMap
                            )
                            return (index, job)
                        }
                    }
                }
                var jobs = [Job?](repeating: nil, count: prompts.count)
                for try await lane in group {
                    for (index, job) in lane { jobs[index] = job }
                }
                return jobs.map { $0! }
            }
        }

        /// Evaluates the prompts and combines the results into one answer for each question.
        private func respond(
            to plans: [Plan],
            jobs: [Job],
            format: MLXDecisionModel.PromptFormat,
            preparationDuration: Duration,
            context: ModelContext
        ) throws -> DecisionSession.Response {
            let start = ContinuousClock.now
            let results = try evaluate(jobs, context: context)
            let elapsed = preparationDuration + start.duration(to: .now)

            var answers: [Answer] = []
            var diagnostics: [DecisionSession.Diagnostics] = []
            var inputTokenCount = 0

            for (planIndex, plan) in plans.enumerated() {
                let isBinary = if case .binary = plan.question { true } else { false }
                var totals = [Double](repeating: 0, count: plan.prompts[0].order.count)
                var mass = 0.0
                var cachedTokenCount = 0
                var evaluatedTokenCount = 0
                var jobCount = 0

                for (job, result) in zip(jobs, results) where job.planIndex == planIndex {
                    // d1 scores each answer by its best token; the standard format sums its tokens.
                    let (logMasses, allowedMass) =
                        format == .d1LFM2
                        ? D1LFM2Prompt.scores(result.tokenLogProbabilities)
                        : TokenScoring.logMasses(result.tokenLogProbabilities)
                    let probabilities = (model.calibration ?? .identity).probabilities(
                        logMasses: logMasses,
                        binary: isBinary
                    )
                    // Position i in this rotation holds answer order[i].
                    for (position, answerIndex) in job.order.enumerated() {
                        totals[answerIndex] += probabilities[position] / Double(plan.prompts.count)
                    }
                    mass += allowedMass / Double(plan.prompts.count)
                    cachedTokenCount += result.cachedTokenCount
                    evaluatedTokenCount += job.tokens.count - result.cachedTokenCount
                    inputTokenCount += job.tokens.count
                    jobCount += 1
                }

                answers.append(TokenScoring.answer(for: plan.question, probabilities: totals))
                diagnostics.append(
                    DecisionSession.Diagnostics(
                        allowedAnswerMass: mass,
                        cachedTokenCount: cachedTokenCount,
                        evaluatedTokenCount: evaluatedTokenCount,
                        // Batched prompts share the elapsed time in proportion to their number.
                        duration: elapsed * Double(jobCount) / Double(max(1, jobs.count))
                    )
                )
            }

            return DecisionSession.Response(
                modelID: model.modelID,
                answers: answers,
                diagnostics: diagnostics,
                usage: DecisionSession.Usage(
                    inputTokenCount: inputTokenCount,
                    outputTokenCount: 0,
                    cachedInputTokenCount: diagnostics.reduce(0) { $0 + ($1.cachedTokenCount ?? 0) }
                )
            )
        }

        /// Renders and tokenizes the prompt for a question about a state.
        private func promptTokens(
            state: DecisionState,
            question: Question,
            prompt: PlannedPrompt,
            tokenizer: any MLXLMCommon.Tokenizer
        ) throws -> [Int] {
            if let d1Question = prompt.d1Question {
                return try d1PromptTokens(state: state, question: d1Question, tokenizer: tokenizer)
            }
            let user = try TokenScoring.userMessage(state: state, question: question, optionOrder: prompt.order)
            return try promptTokens(user: user, tokenizer: tokenizer)
        }

        /// Tokenizes a d1 prompt.
        ///
        /// The prompt has its own chat markup and beginning-of-sequence token,
        /// so the tokenizer adds no special tokens, as in `prompt.py`.
        private func d1PromptTokens(
            state: DecisionState,
            question: D1LFM2Prompt.RenderedQuestion,
            tokenizer: any MLXLMCommon.Tokenizer
        ) throws -> [Int] {
            let text = try D1LFM2Prompt.prompt(state: state, question: question, bos: tokenizer.bosToken ?? "")
            return tokenizer.encode(text: text, addSpecialTokens: false)
        }

        private func promptTokens(user: String, tokenizer: any MLXLMCommon.Tokenizer) throws -> [Int] {
            let messages: [[String: any Sendable]] = [
                ["role": "system", "content": model.systemPrompt],
                ["role": "user", "content": user],
            ]
            // Disable thinking so that the answer token follows the generation prompt.
            let tokens = try tokenizer.applyChatTemplate(
                messages: messages,
                tools: nil,
                additionalContext: ["enable_thinking": false]
            )
            guard model.closedThinkFallback else { return tokens }
            return TokenScoring.appendingClosedThinkBlock(
                to: tokens,
                closedThinkTokens: closedThinkTokens(tokenizer: tokenizer),
                decode: { tokenizer.decode(tokenIds: $0, skipSpecialTokens: false) }
            )
        }

        private func closedThinkTokens(tokenizer: any MLXLMCommon.Tokenizer) -> [Int] {
            guard let opening = tokenizer.convertTokenToId("<think>"),
                let closing = tokenizer.convertTokenToId("</think>")
            else { return [] }

            let blankLines = tokenizer.encode(text: "\n\n", addSpecialTokens: false)
            return [opening] + blankLines + [closing] + blankLines
        }

        /// Fills the session's prefix cache for a state, if it is not already filled.
        ///
        /// The prefix is the longest run of tokens that two different questions share,
        /// which covers the system prompt, if any, and the state.
        private func preparePrefix(
            for state: DecisionState,
            format: MLXDecisionModel.PromptFormat,
            context: ModelContext
        ) throws {
            if prefix.state == state, prefix.layers != nil { return }

            let tokenizer = context.tokenizer
            let tokensA: [Int]
            let tokensB: [Int]
            if format == .d1LFM2 {
                let probeA = D1LFM2Prompt.RenderedQuestion(text: "A", tokenGroups: [])
                let probeB = D1LFM2Prompt.RenderedQuestion(text: "Z", tokenGroups: [])
                tokensA = try d1PromptTokens(state: state, question: probeA, tokenizer: tokenizer)
                tokensB = try d1PromptTokens(state: state, question: probeB, tokenizer: tokenizer)
            } else {
                let probeA = try TokenScoring.userMessage(state: state, question: .binary(instructions: "A"))
                let probeB = try TokenScoring.userMessage(state: state, question: .binary(instructions: "Z"))
                tokensA = try promptTokens(user: probeA, tokenizer: tokenizer)
                tokensB = try promptTokens(user: probeB, tokenizer: tokenizer)
            }
            let shared = zip(tokensA, tokensB).prefix { $0 == $1 }.count
            let prefixTokens = Array(tokensA.prefix(shared))

            guard !prefixTokens.isEmpty else {
                prefix.tokens = []
                prefix.layers = nil
                prefix.state = state
                return
            }

            let cache = try makeCache(for: context.model)
            try prefill(prefixTokens, cache: cache, model: context.model)
            prefix.tokens = prefixTokens
            prefix.layers = cache
            prefix.state = state
        }

        private func prefill(_ tokens: [Int], cache: [any KVCache], model: any LanguageModel) throws {
            var start = 0
            while start < tokens.count {
                try Task.checkCancellation()
                let end = min(start + prefillStepSize, tokens.count)
                let input = MLXArray(tokens[start ..< end].map { Int32($0) })[.newAxis]
                _ = model(input, cache: cache)
                eval(cache.flatMap(\.state))
                start = end
            }
        }

        private struct Job: Sendable {
            let planIndex: Int
            let order: [Int]
            let tokens: [Int]
            /// The token IDs for each answer, in prompt order.
            let tokenMap: [[Int]]
        }

        private struct EvaluationResult {
            let tokenLogProbabilities: [[Double]]
            let cachedTokenCount: Int
        }

        /// The largest number of padded prompt tokens in one batched forward pass.
        ///
        /// The model computes logits for every position, so this bounds the size of that array.
        private let batchTokenBudget = 1_024

        /// The largest number of bytes of cached keys and values copied for one batch.
        ///
        /// Attention needs a copy of the shared keys and values for each prompt in a batch.
        private let batchCacheByteBudget = 2 << 30

        /// The prompts, the caches, and the results of one call to `evaluate`.
        private struct Evaluation {
            let jobs: [Job]
            let context: ModelContext
            let maximumBatchSize: Int
            var results: [EvaluationResult?]
            /// The number of tokens that the current prompts read from the session's prefix cache.
            var cachedTokenCount = 0
        }

        /// Scores every prompt and returns the results in prompt order.
        ///
        /// When the model's cache supports it, several prompts run in one forward pass.
        /// Prefill boundaries must not depend on the other prompts in the request:
        /// changing those boundaries can change probabilities through rounding.
        private func evaluate(_ jobs: [Job], context: ModelContext) throws -> [EvaluationResult] {
            let empty = try makeCache(for: context.model)
            let maximumBatchSize = empty is [BatchKVCache] ? model.maximumBatchSize : 1

            // Prompts that are evaluated together must all begin with the prefix cache to use it.
            let groups = maximumBatchSize > 1 ? [Array(jobs.indices)] : jobs.indices.map { [$0] }
            var evaluation = Evaluation(
                jobs: jobs,
                context: context,
                maximumBatchSize: maximumBatchSize,
                results: [EvaluationResult?](repeating: nil, count: jobs.count)
            )
            for group in groups {
                var cache = empty
                var depth = 0
                if model.prefixCaching, let layers = prefix.layers,
                    group.allSatisfy({
                        jobs[$0].tokens.count > prefix.tokens.count && jobs[$0].tokens.starts(with: prefix.tokens)
                    })
                {
                    cache = layers
                    depth = prefix.tokens.count
                }
                evaluation.cachedTokenCount = depth
                try scoreBatches(of: group, after: depth, cache: cache, in: &evaluation)
            }
            return evaluation.results.map { $0! }
        }

        /// Scores prompts in batches.
        ///
        /// `cache` holds the first `depth` tokens of every prompt and is not changed.
        private func scoreBatches(
            of group: [Int],
            after depth: Int,
            cache: [any KVCache],
            in evaluation: inout Evaluation
        ) throws {
            let jobs = evaluation.jobs
            let model = evaluation.context.model

            // Each prompt in a batch gets a copy of the cached keys and values.
            let cacheByteCount = cache.flatMap(\.state).reduce(0) { $0 + $1.nbytes }
            let maximumBatchSize = min(
                evaluation.maximumBatchSize,
                max(1, batchCacheByteBudget / max(1, cacheByteCount))
            )

            // Sort the prompts by length so that each batch needs little padding.
            var batches: [[Int]] = []
            for job in group.sorted(by: { jobs[$0].tokens.count < jobs[$1].tokens.count }) {
                // This prompt is the longest so far, so it sets the width of the batch.
                let width = jobs[job].tokens.count - depth
                if let count = batches.last?.count,
                    count < maximumBatchSize, (count + 1) * width <= batchTokenBudget
                {
                    batches[batches.count - 1].append(job)
                } else {
                    batches.append([job])
                }
            }

            for batch in batches {
                try Task.checkCancellation()
                var suffixes = batch.map { Array(jobs[$0].tokens[depth...]) }
                // Only a ``BatchKVCache`` allows a batch size above 1.
                let cache: [any KVCache] =
                    batch.count == 1
                    ? cache.map { $0.copy() }
                    : cache.map { ($0 as! BatchKVCache).broadcast(to: batch.count) }

                if batch.count == 1, suffixes[0].count > prefillStepSize {
                    // A prompt too long for one forward pass has all but its last token prefilled.
                    try prefill(Array(suffixes[0].dropLast()), cache: cache, model: model)
                    suffixes[0] = [suffixes[0].last!]
                }

                // Right-pad each suffix with its last token.
                // Causal attention keeps the padding from affecting the real positions.
                let width = suffixes.map(\.count).max()!
                var input: [Int32] = []
                input.reserveCapacity(batch.count * width)
                for suffix in suffixes {
                    input += suffix.map { Int32($0) }
                    input += [Int32](repeating: Int32(suffix.last!), count: width - suffix.count)
                }
                let logits = model(MLXArray(input, [batch.count, width]), cache: cache)
                let vocabularySize = logits.dim(-1)

                // Read the logits after each prompt's last real token.
                let positions = suffixes.enumerated().map { Int32($0 * width + $1.count - 1) }
                let last = take(logits.reshaped(-1, vocabularySize), MLXArray(positions), axis: 0)
                    .asType(.float32)
                let logProbabilities = last - logSumExp(last, axis: -1, keepDims: true)

                var indices: [Int32] = []
                for (row, job) in batch.enumerated() {
                    for id in jobs[job].tokenMap.joined() {
                        indices.append(Int32(row * vocabularySize + id))
                    }
                }
                let gathered = take(logProbabilities.reshaped(-1), MLXArray(indices)).asArray(Float.self)

                var offset = 0
                for job in batch {
                    // Group the log-probabilities by label, in label position order.
                    let tokenLogProbabilities = jobs[job].tokenMap.map { ids in
                        defer { offset += ids.count }
                        return gathered[offset ..< offset + ids.count].map(Double.init)
                    }
                    evaluation.results[job] = EvaluationResult(
                        tokenLogProbabilities: tokenLogProbabilities,
                        cachedTokenCount: evaluation.cachedTokenCount
                    )
                }
            }
        }

        /// Returns an empty cache for the model.
        ///
        /// Models whose layers all use plain key-value caches get a ``BatchKVCache`` for each layer.
        /// It can hold a batch of prompts,
        /// and it uses an explicit causal mask when queries follow cached keys.
        private func makeCache(for model: any LanguageModel) throws -> [any KVCache] {
            let cache = try model.newCache(parameters: nil)
            guard cache.allSatisfy({ type(of: $0) == KVCacheSimple.self }) else { return cache }
            return cache.map { _ in BatchKVCache() }
        }
    }
#endif
