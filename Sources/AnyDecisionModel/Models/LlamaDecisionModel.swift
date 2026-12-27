// Adapted in part from AnyLanguageModel (https://github.com/huggingface/AnyLanguageModel).
// Copyright AnyLanguageModel contributors. Licensed under the Apache License, Version 2.0.

import Foundation

#if Llama
    import LlamaSwift

    /// The state that llama.cpp keeps for the whole process.
    enum LlamaRuntime {
        /// The minimum level of the messages that the log callback writes,
        /// which ``LlamaDecisionModel/logLevel`` changes.
        ///
        /// A C callback can't capture Swift context,
        /// so the callback reads this value.
        static let logLevel = Locked(LlamaDecisionModel.LogLevel.warn)

        /// The key of a thread-local value
        /// that is set if the callback wrote the last message on the thread
        /// that wasn't a continuation.
        ///
        /// llama.cpp writes a message and its continuations from one thread,
        /// and messages from other threads can come in between.
        private static let continuationKey: pthread_key_t = {
            var key = pthread_key_t()
            precondition(pthread_key_create(&key, nil) == 0, "Failed to create a thread-local key.")
            return key
        }()

        /// Returns whether the callback writes a message,
        /// and records the decision for the message's continuations
        /// on the current thread.
        ///
        /// A continuation has no level of its own,
        /// so it follows the decision for the last message on the same thread,
        /// even if the level changed after that message.
        /// At ``LlamaDecisionModel/LogLevel/none``, no message is written.
        static func shouldWrite(level: ggml_log_level, minimum: LlamaDecisionModel.LogLevel) -> Bool {
            let writes: Bool
            if level == GGML_LOG_LEVEL_CONT {
                writes = pthread_getspecific(continuationKey) != nil
            } else {
                writes = minimum != .none && level.rawValue >= minimum.ggmlLevel.rawValue
                pthread_setspecific(continuationKey, writes ? UnsafeRawPointer(bitPattern: 1) : nil)
            }
            return writes && minimum != .none
        }

        /// Installs the log callback and initializes the llama.cpp backend, once.
        ///
        /// This is the only place that sets a llama.cpp logger.
        /// `llama.h` says that the logger state is global
        /// and that its functions aren't thread-safe,
        /// and llama.cpp reads the callback on every message
        /// without synchronization.
        /// So the callback is installed before any other llama.cpp call
        /// and never replaced.
        static let initialized: Void = {
            llama_log_set(llamaLogCallback, nil)
            llama_backend_init()
        }()
    }

    /// Writes llama.cpp messages at or above ``LlamaDecisionModel/logLevel`` to standard error.
    ///
    /// Besides the write, each message costs one lock and unlock to read the level,
    /// and one or two reads or writes of a thread-local value.
    private func llamaLogCallback(
        level: ggml_log_level,
        text: UnsafePointer<CChar>?,
        userData: UnsafeMutableRawPointer?
    ) {
        #if DEBUG
            LlamaTestHooks.onLog.withLock { $0 }?()
        #endif
        let minimum = LlamaRuntime.logLevel.withLock { $0 }
        guard LlamaRuntime.shouldWrite(level: level, minimum: minimum), let text else {
            return
        }
        fputs(String(cString: text), stderr)
    }

    /// A decision model that runs a GGUF model locally with llama.cpp.
    ///
    /// The model reads decisions from next-token probabilities in one forward pass,
    /// with no text generation, like ``MLXDecisionModel``.
    /// For each allowed answer label, it sums the probability of the label's
    /// single-token variants, then normalizes across the allowed answers.
    /// Logits are read in float32.
    ///
    /// Choice options are labeled A to Z, so a choice can have at most 26 options.
    /// Score levels are labeled 0 to 9, so a score can have at most 10 levels.
    ///
    /// The prompt uses the chat template embedded in the GGUF file,
    /// applied by `llama_chat_apply_template`,
    /// which supports a predefined list of templates rather than full Jinja.
    /// A decision with a file that has no template throws an error
    /// with the kind ``DecisionError/Kind/modelUnavailable``.
    ///
    /// Sessions share loaded weights.
    /// Each session keeps its own llama.cpp context
    /// and clears its memory between questions,
    /// so the shared state prefix is evaluated again for every question.
    ///
    /// Probabilities are raw by default. Set ``calibration`` to apply a fitted calibration.
    ///
    /// ```swift
    /// let model = LlamaDecisionModel(modelPath: "/path/to/model.gguf")
    /// ```
    ///
    /// llama.cpp's Metal backend stops a process with an assertion
    /// if the process exits while a model has layers on the GPU.
    /// So the model registers an exit handler when a load ends,
    /// which stops new loads and decisions,
    /// waits up to three seconds for running work,
    /// and then frees every loaded model and session context.
    /// After the handler starts, loads and decisions throw
    /// ``DecisionError/modelUnavailable(_:)``.
    /// The handler can't help in these cases:
    ///
    /// - An exit during the first load.
    /// - An exit from inside a load, a decision, or the release of a model or a session,
    ///   such as from a llama.cpp callback.
    ///   On the thread that runs that work, the handler returns at once.
    ///   On a thread that llama.cpp or another library owns,
    ///   the handler can't tell that the work is waiting for the exit,
    ///   so it waits the full three seconds and then frees nothing.
    /// - Work that is still running after three seconds.
    ///   On the CPU, one batch of ``batchSize`` prompt tokens can take longer;
    ///   a smaller batch size shortens the wait.
    /// - An exit that runs no exit handlers, such as `_exit` or a crash.
    ///
    /// If freeing the models takes more than ten seconds,
    /// the handler aborts the process, so that the exit can't hang.
    /// A crash report shows `abortAfterExitCleanupTimeout()` in its backtrace,
    /// which first tries to write one line to standard error.
    /// If the cleanup ends just after the limit,
    /// the cleanup's thread can abort first, without the line,
    /// and the backtrace shows `abortAfterLateExitCleanup()`.
    ///
    /// To be certain that no model is loaded when the process exits,
    /// wait until every call to a ``DecisionSession`` that uses a llama.cpp model returns,
    /// start no new calls, release every such session,
    /// and then call ``removeAllFromCache()``.
    /// A session keeps its weights until it is released,
    /// and the removal doesn't wait for a load that is still running,
    /// which keeps its weights for the session that started it.
    ///
    /// To be certain that the assertion can't stop the process,
    /// even with a model loaded on the GPU,
    /// set the environment variable `GGML_METAL_NO_RESIDENCY` to any value
    /// before the first model loads:
    /// in the process's environment,
    /// or with `setenv("GGML_METAL_NO_RESIDENCY", "1", 1)` before the first load,
    /// because this package starts llama.cpp's backend at the first load.
    /// If another library in the process uses llama.cpp,
    /// set the variable before that library starts llama.cpp with `llama_backend_init`.
    /// The Metal backend then doesn't use residency sets,
    /// so the assertion has nothing to count.
    /// Residency sets keep a model's Metal buffers wired for a keep-alive period;
    /// without them, the OS can reclaim that memory while the GPU is idle,
    /// and the next decision waits for it again.
    /// This package doesn't set the variable.
    /// A decision that is still running at exit can still crash.
    public struct LlamaDecisionModel: DecisionModel {
        /// The verbosity level for llama.cpp logging.
        public enum LogLevel: Int, Hashable, Comparable, Sendable, CaseIterable {
            /// No logging output.
            case none = 0
            /// Debug messages and above (most verbose).
            case debug = 1
            /// Info messages and above.
            case info = 2
            /// Warning messages and above (default).
            case warn = 3
            /// Only error messages.
            case error = 4

            /// Maps to the corresponding ggml log level.
            var ggmlLevel: ggml_log_level {
                switch self {
                case .none: return GGML_LOG_LEVEL_NONE
                case .debug: return GGML_LOG_LEVEL_DEBUG
                case .info: return GGML_LOG_LEVEL_INFO
                case .warn: return GGML_LOG_LEVEL_WARN
                case .error: return GGML_LOG_LEVEL_ERROR
                }
            }

            public static func < (lhs: LogLevel, rhs: LogLevel) -> Bool {
                lhs.rawValue < rhs.rawValue
            }
        }

        /// The minimum log level for llama.cpp output.
        ///
        /// This is a global setting that affects all `LlamaDecisionModel` instances
        /// since llama.cpp uses a single global log callback.
        /// The model installs its callback once, before its first call to llama.cpp,
        /// and setting this property changes only the level that the callback reads,
        /// so you can set it at any time, from any thread.
        /// The default is ``LogLevel/warn``.
        ///
        /// Another library in the process that uses llama.cpp,
        /// such as `LlamaLanguageModel` in AnyLanguageModel
        /// or `LlamaEmbeddingModel` in AnyEmbeddingModel,
        /// can install its own callback.
        /// The callback that was installed last decides which messages appear,
        /// and this setting has no effect on it.
        public static var logLevel: LogLevel {
            get { LlamaRuntime.logLevel.withLock { $0 } }
            set { LlamaRuntime.logLevel.withLock { $0 = newValue } }
        }

        /// The default GPU layer count for the current platform.
        ///
        /// All layers are offloaded by default.
        /// The simulator defaults to CPU-only execution,
        /// which remains the reliable configuration there.
        public static var defaultGPULayerCount: Int32 {
            #if targetEnvironment(simulator)
                return 0
            #else
                return -1
            #endif
        }

        /// The default system prompt for local decision models.
        public static let defaultSystemPrompt = TokenScoring.defaultSystemPrompt

        /// The path to the GGUF model file.
        public let modelPath: String

        /// The number of model layers offloaded to the GPU.
        ///
        /// The default is ``defaultGPULayerCount``.
        /// Pass 0 for CPU-only execution.
        public let gpuLayers: Int32

        /// The calibration applied to answer probabilities, or `nil` for raw probabilities.
        public var calibration: Calibration?

        /// Whether choice questions are asked once per rotation of the option order
        /// and the results averaged.
        ///
        /// This reduces position bias and requires one prompt evaluation per option.
        /// It is off by default.
        public var rotationDebiasing: Bool

        /// Whether to append a closed thinking block when the prompt has none.
        ///
        /// Enable this for reasoning models whose chat templates
        /// open a thinking block in the generation prompt,
        /// so that the answer token follows the prompt.
        /// The vocabulary must have both `<think>` and `</think>` markers.
        /// This option is off by default because models without a thinking mode
        /// can also have these markers.
        public var closedThinkFallback: Bool

        /// The system prompt.
        public var systemPrompt: String

        /// The context size to allocate for each session, in tokens.
        public var contextSize: UInt32

        /// The largest number of tokens evaluated in one batch.
        public var batchSize: UInt32

        /// The number of threads to use for computation.
        public var threads: Int32

        /// Creates a llama.cpp decision model.
        ///
        /// - Parameters:
        ///   - modelPath: The path to the GGUF model file.
        ///   - gpuLayers: The number of model layers offloaded to the GPU.
        ///   - calibration: A calibration for answer probabilities. Pass `nil` for raw probabilities.
        ///   - rotationDebiasing: Whether to average choice results over rotations of the option order.
        ///   - closedThinkFallback: Whether to append a closed thinking block
        ///     if the template omits it and the vocabulary has thinking markers.
        ///     Defaults to `false`.
        ///   - systemPrompt: The system prompt.
        ///   - contextSize: The context size to allocate for each session, in tokens.
        ///   - batchSize: The largest number of tokens evaluated in one batch.
        ///   - threads: The number of threads to use for computation.
        public init(
            modelPath: String,
            gpuLayers: Int32 = LlamaDecisionModel.defaultGPULayerCount,
            calibration: Calibration? = nil,
            rotationDebiasing: Bool = false,
            closedThinkFallback: Bool = false,
            systemPrompt: String = LlamaDecisionModel.defaultSystemPrompt,
            contextSize: UInt32 = 4096,
            batchSize: UInt32 = 512,
            threads: Int32 = Int32(ProcessInfo.processInfo.processorCount)
        ) {
            self.modelPath = modelPath
            self.gpuLayers = gpuLayers
            self.calibration = calibration
            self.rotationDebiasing = rotationDebiasing
            self.closedThinkFallback = closedThinkFallback
            self.systemPrompt = systemPrompt
            self.contextSize = contextSize
            self.batchSize = batchSize
            self.threads = threads
        }

        /// The model identifier reported in responses.
        ///
        /// This is the model file's name without its extension.
        public var modelID: String {
            URL(fileURLWithPath: modelPath).deletingPathExtension().lastPathComponent
        }

        /// The limits of the model's requests.
        ///
        /// Choice options are labeled A to Z and score levels 0 to 9,
        /// so a choice can have at most 26 options and a score at most 10 levels.
        /// The number of questions has no limit,
        /// and the state can't have attachments.
        /// Probabilities come from the model's next-token distribution.
        public var capabilities: DecisionCapabilities {
            DecisionCapabilities(
                maximumChoiceOptions: TokenScoring.choiceLabels.count,
                maximumScoreLevels: TokenScoring.scoreLabels.count,
                probabilitySource: .native
            )
        }

        public func makeExecutor() -> any DecisionModelExecutor {
            LlamaDecisionExecutor(model: self)
        }

        /// Whether the weights for this model are loaded.
        public var isLoaded: Bool {
            modelCache.isLoaded(cacheKey)
        }

        /// Removes this model's weights from the shared cache.
        ///
        /// Existing sessions keep their loaded weights until they are released.
        /// The removal doesn't wait for a load that is running,
        /// and that load still gives its weights to the sessions that wait for it.
        ///
        /// After the exit handler starts, the removal still releases the cache's reference.
        /// If the handler freed the weights, releasing them frees nothing again;
        /// if it freed nothing, the last release frees them as usual.
        public func removeFromCache() {
            modelCache.remove(cacheKey)
        }

        /// Removes all llama.cpp decision models from the shared cache.
        ///
        /// Existing sessions keep their loaded weights until they are released,
        /// and the removal doesn't wait for a load that is running.
        /// To be certain that no model is loaded when the process exits,
        /// wait until every decision and prewarm returns,
        /// start no new ones, release every session,
        /// and then call this method.
        /// The package's exit handler is best effort; see ``LlamaDecisionModel``.
        ///
        /// After the exit handler starts, the removal behaves as ``removeFromCache()`` does.
        public static func removeAllFromCache() {
            modelCache.removeAll()
        }

        var cacheKey: String {
            "\(URL(fileURLWithPath: modelPath).standardizedFileURL.path)|gpuLayers=\(gpuLayers)"
        }

        func loadModel() async throws -> LlamaModel {
            // Check before any other validation,
            // so that every request after the exit handler starts throws the same error.
            try LlamaLifecycle.shared.stopIfExiting()
            let modelPath = modelPath
            let gpuLayers = gpuLayers
            do {
                return try await modelCache.value(for: cacheKey) {
                    guard FileManager.default.fileExists(atPath: modelPath) else {
                        throw DecisionError.modelUnavailable("No model file at \"\(modelPath)\".")
                    }
                    // The exit handler waits for this load.
                    return try LlamaLifecycle.shared.perform {
                        try LlamaModel(modelPath: modelPath, gpuLayers: gpuLayers)
                    }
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

    // MARK: - Shared weights

    private let modelCache = ModelCache<LlamaModel>()

    /// A loaded llama.cpp model and its vocabulary.
    ///
    /// Creating contexts from one model at the same time is not safe,
    /// so context creation takes `contextMutex`,
    /// which doesn't block a thread, unlike a lock.
    /// Reading the vocabulary needs no lock.
    ///
    /// Create a model only inside ``LlamaLifecycle/perform(_:)``.
    final class LlamaModel: @unchecked Sendable {
        let resources: LlamaModelResources
        let contextMutex = AsyncMutex()

        var pointer: OpaquePointer { resources.model }
        var vocab: OpaquePointer { resources.vocab }

        init(modelPath: String, gpuLayers: Int32) throws {
            // Initialize the backend lazily, before loading the model.
            LlamaRuntime.initialized

            var params = llama_model_default_params()
            params.n_gpu_layers = gpuLayers
            params.load_mode = LLAMA_LOAD_MODE_MMAP
            params.progress_callback = { _, _ in
                #if DEBUG
                    LlamaTestHooks.onLoadProgress.withLock { $0 }?()
                #endif
                // Returning false stops the load, so that the exit handler doesn't wait for all of it.
                return !LlamaLifecycle.shared.isStopping
            }

            guard let model = llama_model_load_from_file(modelPath, params) else {
                try LlamaLifecycle.shared.stopIfExiting()
                throw DecisionError.modelUnavailable("Failed to load the model at \"\(modelPath)\".")
            }
            resources = LlamaModelResources(model: model, vocab: llama_model_get_vocab(model))
            LlamaLifecycle.shared.track(resources)
            LlamaRuntime.registerExitHandler()
        }

        deinit {
            // The resources free the session contexts and the model,
            // unless the exit handler freed them already.
            LlamaLifecycle.shared.free(resources)
        }
    }

    // MARK: - Token log-probabilities

    extension LlamaDecisionModel {
        /// Returns the log-probability of each mapped token under the full distribution.
        ///
        /// - Parameters:
        ///   - logits: The logits for every token in the vocabulary.
        ///   - tokenMap: For each answer, the token IDs of its label variants.
        static func tokenLogProbabilities(logits: [Float], tokenMap: [[Int]]) -> [[Double]] {
            tokenLogProbabilities(logits: logits.withUnsafeBufferPointer { $0 }, tokenMap: tokenMap)
        }

        static func tokenLogProbabilities(
            logits: UnsafeBufferPointer<Float>,
            tokenMap: [[Int]]
        ) -> [[Double]] {
            let maximum = logits.max() ?? 0
            var sum = 0.0
            for logit in logits {
                sum += exp(Double(logit - maximum))
            }
            let logDenominator = Double(maximum) + log(sum)
            return tokenMap.map { ids in
                ids.map { id in
                    guard id >= 0, id < logits.count else { return -Double.infinity }
                    return Double(logits[id]) - logDenominator
                }
            }
        }
    }

    // MARK: - Executor

    private final class LlamaDecisionExecutor: DecisionModelExecutor, @unchecked Sendable {
        let model: LlamaDecisionModel
        private let mutex = AsyncMutex()

        /// The loaded weights, retained for the executor's lifetime.
        ///
        /// The context is created from these weights,
        /// so they must stay loaded even if the shared cache drops its entry.
        /// `deinit` frees the context before stored properties release the weights.
        private let retainedModel = Locked<LlamaModel?>(nil)

        // The context and batch are used only while `mutex` is held.
        // The model's resources track the context, so that the exit handler can free it.
        private var context: OpaquePointer?
        private var batch: llama_batch?

        init(model: LlamaDecisionModel) {
            self.model = model
        }

        deinit {
            if let batch {
                llama_batch_free(batch)
            }
            // The context exists only if the weights are retained.
            // The resources free it, unless the exit handler freed it already.
            if let context, let loaded = retainedModel.withLock({ $0 }) {
                LlamaLifecycle.shared.free(context, of: loaded.resources)
            }
        }

        func prewarm(for state: DecisionState) async throws {
            try LlamaLifecycle.shared.stopIfExiting()
            let loaded = try await retainedLoadedModel()
            try await mutex.withLock {
                _ = try await self.ensureContext(for: loaded)
            }
        }

        func decide(_ request: DecisionRequest) async throws -> DecisionSession.Response {
            // A retained model skips `loadModel()`, so check here too.
            try LlamaLifecycle.shared.stopIfExiting()
            let questions = request.questions
            let state = request.state
            let loaded = try await retainedLoadedModel()
            return try await mutex.withLock {
                let context = try await self.ensureContext(for: loaded)
                // The exit handler waits for this decision.
                return try LlamaLifecycle.shared.perform {
                    try self.decide(questions, about: state, loaded: loaded, context: context)
                }
            }
        }

        /// Returns the weights this executor retains, loading them on first use.
        private func retainedLoadedModel() async throws -> LlamaModel {
            if let loaded = retainedModel.withLock({ $0 }) {
                return loaded
            }
            let loaded = try await model.loadModel()
            return retainedModel.withLock { state in
                if let existing = state {
                    return existing
                }
                state = loaded
                return loaded
            }
        }

        private func decide(
            _ questions: [Question],
            about state: DecisionState,
            loaded: LlamaModel,
            context: OpaquePointer
        ) throws -> DecisionSession.Response {
            try checkNullCharacters(in: questions, about: state)

            let vocab = loaded.vocab
            let vocabSize = Int(llama_vocab_n_tokens(vocab))

            let encode = { (text: String) in
                Self.tokenize(vocab: vocab, text: text, addSpecial: false, parseSpecial: false)
                    .map { Int($0) }
            }
            let plans = try questions.enumerated().map { index, question -> Plan in
                let labels = TokenScoring.labels(for: question)
                let tokenMap = try TokenScoring.tokenMap(for: labels, index: index, encode: encode)
                var rotations = [Array(labels.indices)]
                if model.rotationDebiasing, case .choice = question {
                    rotations = labels.indices.map { r in
                        Array(labels.indices[r...]) + Array(labels.indices[..<r])
                    }
                }
                return Plan(question: question, tokenMap: tokenMap, rotations: rotations)
            }

            var answers: [Answer] = []
            var diagnostics: [DecisionSession.Diagnostics] = []
            var inputTokenCount = 0

            for (index, plan) in plans.enumerated() {
                let questionStart = ContinuousClock.now
                let isBinary = if case .binary = plan.question { true } else { false }
                var totals = [Double](repeating: 0, count: plan.tokenMap.count)
                var mass = 0.0
                var evaluatedTokenCount = 0

                for order in plan.rotations {
                    try Task.checkCancellation()
                    let user = try TokenScoring.userMessage(
                        state: state,
                        question: plan.question,
                        optionOrder: order
                    )
                    let tokens = try promptTokens(user: user, loaded: loaded)
                    guard tokens.count < Int(model.contextSize) else {
                        throw DecisionError.unsupportedQuestion(
                            index: index,
                            reason:
                                "The prompt has \(tokens.count) tokens, "
                                + "which does not fit the context size of \(model.contextSize)."
                        )
                    }
                    let logProbabilities = try evaluate(
                        tokens: tokens,
                        context: context,
                        vocabSize: vocabSize,
                        tokenMap: plan.tokenMap
                    )
                    let (logMasses, allowedMass) = TokenScoring.logMasses(logProbabilities)
                    let probabilities = (model.calibration ?? .identity).probabilities(
                        logMasses: logMasses,
                        binary: isBinary
                    )
                    // Position i in this rotation holds answer order[i].
                    for (position, answerIndex) in order.enumerated() {
                        totals[answerIndex] += probabilities[position] / Double(plan.rotations.count)
                    }
                    mass += allowedMass / Double(plan.rotations.count)
                    evaluatedTokenCount += tokens.count
                    inputTokenCount += tokens.count
                }

                answers.append(TokenScoring.answer(for: plan.question, probabilities: totals))
                diagnostics.append(
                    DecisionSession.Diagnostics(
                        allowedAnswerMass: mass,
                        cachedTokenCount: 0,
                        evaluatedTokenCount: evaluatedTokenCount,
                        duration: questionStart.duration(to: .now)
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
                    cachedInputTokenCount: 0
                )
            )
        }

        /// Checks that no text in the prompt has a null character.
        ///
        /// `llama_chat_apply_template` reads C strings,
        /// so it would leave out the rest of a message after the character.
        ///
        /// - Throws: A ``DecisionError`` that names the text to change:
        ///   the system prompt, the state, or a question.
        private func checkNullCharacters(in questions: [Question], about state: DecisionState) throws {
            let reason =
                "has a null character (U+0000), which ends a prompt early in llama.cpp. "
                + "Remove or replace the character."
            guard !model.systemPrompt.utf8.contains(0) else {
                throw DecisionError.unsupportedOption("The system prompt \(reason)")
            }
            // JSON text escapes the character, so only a state that is a string can have it.
            if case .string(let text) = try state.textOrJSONValue(), text.utf8.contains(0) {
                throw DecisionError.unsupportedState("The state \(reason)")
            }
            for (index, question) in questions.enumerated() {
                // A direct call to the executor can have more options than labels.
                let order = Array(TokenScoring.labels(for: question).indices)
                guard !TokenScoring.questionText(question, optionOrder: order).utf8.contains(0) else {
                    throw DecisionError.unsupportedQuestion(index: index, reason: "The question \(reason)")
                }
            }
        }

        private struct Plan: Sendable {
            let question: Question
            let tokenMap: [[Int]]
            let rotations: [[Int]]
        }

        /// Returns the session's context, creating it on first use.
        ///
        /// Call it only while `mutex` is held.
        private func ensureContext(for loaded: LlamaModel) async throws -> OpaquePointer {
            if let context { return context }

            try await loaded.contextMutex.withLock {
                // The exit handler waits for this work,
                // and the context is tracked before the work ends,
                // so the handler can't free the model in between.
                try LlamaLifecycle.shared.perform {
                    var params = llama_context_default_params()
                    params.n_ctx = self.model.contextSize
                    params.n_batch = self.model.batchSize
                    params.n_threads = self.model.threads
                    params.n_threads_batch = self.model.threads

                    guard let created = llama_init_from_model(loaded.pointer, params) else {
                        throw DecisionError.modelUnavailable("Failed to create a llama.cpp context.")
                    }
                    loaded.resources.add(created)
                    self.context = created
                }
            }
            guard let context else {
                throw DecisionError.modelUnavailable("Failed to create a llama.cpp context.")
            }
            return context
        }

        /// Returns the session's batch, allocating it on first use.
        private func ensureBatch() -> llama_batch {
            if let batch { return batch }
            let allocated = llama_batch_init(Int32(model.batchSize), 0, 1)
            batch = allocated
            return allocated
        }

        /// Renders the system and user messages with the model's chat template
        /// and tokenizes the result.
        ///
        /// Text in the user message that looks like a control token is encoded as ordinary text,
        /// except with an RWKV vocabulary, for which llama.cpp always reads it as the token.
        private func promptTokens(user: String, loaded: LlamaModel) throws -> [llama_token] {
            let tokens = try chatTokens(user: user, loaded: loaded)
            guard !tokens.isEmpty else {
                throw DecisionError.modelUnavailable("Failed to tokenize the prompt.")
            }
            guard model.closedThinkFallback else { return tokens }
            let vocab = loaded.vocab
            return TokenScoring.appendingClosedThinkBlock(
                to: tokens.map { Int($0) },
                closedThinkTokens: Self.closedThinkTokens(vocab: vocab),
                decode: { ids in
                    ids.compactMap { Self.tokenText(vocab: vocab, token: llama_token($0)) }.joined()
                }
            ).map { llama_token($0) }
        }

        /// Returns the tokens of the rendered chat, with control tokens only from the template
        /// and the system prompt.
        private func chatTokens(user: String, loaded: LlamaModel) throws -> [llama_token] {
            let vocab = loaded.vocab
            let encode = { (text: String, addSpecial: Bool, parseSpecial: Bool) in
                Self.tokenize(vocab: vocab, text: text, addSpecial: addSpecial, parseSpecial: parseSpecial)
            }
            let ordinaryTokens = encode(user, false, false)
            guard ordinaryTokens != encode(user, false, true) else {
                // The user message has no text of a control token, so the whole prompt is encoded at once.
                let rendered = try Self.renderPrompt(
                    system: model.systemPrompt,
                    user: user,
                    model: loaded.pointer
                )
                return encode(rendered, true, true)
            }

            // Encode the template around the user message separately from the message.
            // Text on each side of a join can't merge into one token,
            // so this path is only for messages that need it.
            let placeholder = UUID().uuidString
            let parts = try Self.renderPrompt(
                system: model.systemPrompt,
                user: placeholder,
                model: loaded.pointer
            ).components(separatedBy: placeholder)
            guard parts.count == 2 else {
                throw DecisionError.modelUnavailable(
                    "The model's chat template doesn't write the user message exactly once."
                )
            }

            // A SentencePiece vocabulary can add a space before text at the start of a call.
            // In a whole prompt, it adds the space only after a special token.
            let isSentencePiece = llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_SPM
            let lineBreak = encode("\n", false, false)
            let encodeAfterText = { (text: String, parseSpecial: Bool) in
                // The added space goes before the line break, whose tokens are then dropped.
                let tokens = encode("\n" + text, false, parseSpecial)
                guard isSentencePiece, tokens.starts(with: lineBreak) else {
                    return encode(text, false, parseSpecial)
                }
                return Array(tokens.dropFirst(lineBreak.count))
            }
            let opening = encode(parts[0], true, true)
            let special = LLAMA_TOKEN_ATTR_CONTROL.rawValue | LLAMA_TOKEN_ATTR_USER_DEFINED.rawValue
            let followsSpecialToken =
                opening.last.map { llama_vocab_get_attr(vocab, $0).rawValue & special != 0 } ?? true
            return opening
                + (followsSpecialToken ? ordinaryTokens : encodeAfterText(user, false))
                + encodeAfterText(parts[1], true)
        }

        private static func closedThinkTokens(vocab: OpaquePointer) -> [Int] {
            let opening = tokenize(vocab: vocab, text: "<think>", addSpecial: false, parseSpecial: true)
            let closing = tokenize(vocab: vocab, text: "</think>", addSpecial: false, parseSpecial: true)
            guard opening.count == 1, closing.count == 1 else { return [] }

            let blankLines = tokenize(vocab: vocab, text: "\n\n", addSpecial: false, parseSpecial: false)
            return ([opening[0]] + blankLines + [closing[0]] + blankLines).map { Int($0) }
        }

        /// Returns the text of a token, keeping special tokens.
        private static func tokenText(vocab: OpaquePointer, token: llama_token) -> String? {
            var capacity: Int32 = 64
            var buffer = UnsafeMutablePointer<CChar>.allocate(capacity: Int(capacity))
            defer { buffer.deallocate() }

            var written = llama_token_to_piece(vocab, token, buffer, capacity, 0, true)
            if written < 0 {
                capacity = -written
                buffer.deallocate()
                buffer = UnsafeMutablePointer<CChar>.allocate(capacity: Int(capacity))
                written = llama_token_to_piece(vocab, token, buffer, capacity, 0, true)
            }

            let count = Int(max(0, written))
            guard count > 0 else { return nil }
            return String(decoding: UnsafeRawBufferPointer(start: buffer, count: count), as: UTF8.self)
        }

        /// Applies the GGUF chat template to a system and a user message,
        /// ending with the start of an assistant message.
        private static func renderPrompt(
            system: String,
            user: String,
            model: OpaquePointer
        ) throws -> String {
            let messages = [(role: "system", content: system), (role: "user", content: user)]

            // Keep C strings alive while using them
            let cRoles = messages.map { strdup($0.role) }
            let cContents = messages.map { strdup($0.content) }
            defer {
                cRoles.forEach { free($0) }
                cContents.forEach { free($0) }
            }

            var cMessages = [llama_chat_message]()
            for i in 0 ..< messages.count {
                cMessages.append(llama_chat_message(role: cRoles[i], content: cContents[i]))
            }

            // llama.cpp applies ChatML in place of a null template,
            // which is the wrong prompt for a model that wasn't trained on it.
            guard let template = llama_model_chat_template(model, nil) else {
                throw DecisionError.modelUnavailable(
                    "The GGUF file has no chat template. "
                        + "Use a file with a `tokenizer.chat_template` value, "
                        + "such as a conversion of an instruction-tuned model."
                )
            }

            let requiredSize = llama_chat_apply_template(
                template,
                cMessages,
                cMessages.count,
                true,
                nil,
                0
            )
            guard requiredSize > 0 else {
                throw DecisionError.modelUnavailable(
                    "The model's chat template is not supported by llama.cpp."
                )
            }

            var buffer = [CChar](repeating: 0, count: Int(requiredSize) + 1)
            let result = llama_chat_apply_template(
                template,
                cMessages,
                cMessages.count,
                true,
                &buffer,
                Int32(buffer.count)
            )
            guard result > 0 else {
                throw DecisionError.modelUnavailable(
                    "The model's chat template is not supported by llama.cpp."
                )
            }

            return buffer.withUnsafeBytes { rawBuffer in
                String(decoding: rawBuffer.prefix(Int(result)), as: UTF8.self)
            }
        }

        /// Evaluates one prompt and returns the log-probability of each mapped token
        /// at the last position.
        private func evaluate(
            tokens: [llama_token],
            context: OpaquePointer,
            vocabSize: Int,
            tokenMap: [[Int]]
        ) throws -> [[Double]] {
            llama_memory_clear(llama_get_memory(context), true)
            var batch = ensureBatch()
            defer { self.batch = batch }

            let capacity = Int(model.batchSize)
            var start = 0
            while start < tokens.count {
                #if DEBUG
                    LlamaTestHooks.beforeBatch.withLock { $0 }?()
                #endif
                // The exit handler waits for this decision, so stop it early.
                try LlamaLifecycle.shared.stopIfExiting()
                let count = min(capacity, tokens.count - start)
                batch.n_tokens = Int32(count)
                for i in 0 ..< count {
                    batch.token[i] = tokens[start + i]
                    batch.pos[i] = Int32(start + i)
                    batch.n_seq_id[i] = 1
                    if let seqIDs = batch.seq_id, let seqID = seqIDs[i] {
                        seqID[0] = 0
                    }
                    batch.logits[i] = 0
                }
                if start + count == tokens.count {
                    batch.logits[count - 1] = 1
                }

                guard llama_decode(context, batch) == 0 else {
                    throw DecisionError.modelUnavailable("llama.cpp failed to evaluate the prompt.")
                }
                start += count
            }

            guard let logits = llama_get_logits_ith(context, -1) else {
                throw DecisionError.modelUnavailable("llama.cpp returned no logits for the prompt.")
            }
            return LlamaDecisionModel.tokenLogProbabilities(
                logits: UnsafeBufferPointer(start: logits, count: vocabSize),
                tokenMap: tokenMap
            )
        }

        /// Tokenizes text with the model's vocabulary.
        private static func tokenize(
            vocab: OpaquePointer,
            text: String,
            addSpecial: Bool,
            parseSpecial: Bool
        ) -> [llama_token] {
            let utf8Count = text.utf8.count
            var capacity = Int32(max(utf8Count * 2, 8))
            var tokens = UnsafeMutablePointer<llama_token>.allocate(capacity: Int(capacity))
            defer { tokens.deallocate() }

            var tokenCount = llama_tokenize(
                vocab,
                text,
                Int32(utf8Count),
                tokens,
                capacity,
                addSpecial,
                parseSpecial
            )
            if tokenCount < 0 {
                // The buffer was too small. The result is the needed capacity, negated.
                tokens.deallocate()
                capacity = -tokenCount
                tokens = UnsafeMutablePointer<llama_token>.allocate(capacity: Int(capacity))
                tokenCount = llama_tokenize(
                    vocab,
                    text,
                    Int32(utf8Count),
                    tokens,
                    capacity,
                    addSpecial,
                    parseSpecial
                )
            }
            guard tokenCount > 0 else { return [] }
            return Array(UnsafeBufferPointer(start: tokens, count: Int(tokenCount)))
        }
    }
#endif
