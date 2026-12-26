import Foundation
import Testing

@testable import AnyDecisionModel

#if Llama
    @Suite("LlamaDecisionModel basics")
    struct LlamaDecisionModelBasicsTests {
        @Test func initialization() {
            let model = LlamaDecisionModel(modelPath: "/path/to/nimble-q4.gguf")
            #expect(model.modelPath == "/path/to/nimble-q4.gguf")
            #expect(model.modelID == "nimble-q4")
            #expect(model.gpuLayers == LlamaDecisionModel.defaultGPULayerCount)
            #expect(model.capabilities.maximumChoiceOptions == 26)
            #expect(model.capabilities.maximumScoreLevels == 10)
            #expect(model.capabilities.probabilitySource == .native)
            #expect(!model.isLoaded)

            let cpuOnly = LlamaDecisionModel(modelPath: "/path/to/model.gguf", gpuLayers: 0)
            #expect(cpuOnly.gpuLayers == 0)
        }

        @Test func cacheKeyIncludesGPULayers() {
            let cpu = LlamaDecisionModel(modelPath: "/path/to/model.gguf", gpuLayers: 0)
            let gpu = LlamaDecisionModel(modelPath: "/path/to/model.gguf", gpuLayers: -1)
            #expect(cpu.cacheKey != gpu.cacheKey)
            #expect(cpu.cacheKey == LlamaDecisionModel(modelPath: "/path/to/model.gguf", gpuLayers: 0).cacheKey)
        }

        @Test func missingModelFile() async throws {
            let model = LlamaDecisionModel(modelPath: "/nonexistent/model.gguf")
            let session = DecisionSession(model: model, state: "ticket")

            await #expect(throws: DecisionError.self) {
                _ = try await session.probability(of: "Is this urgent?")
            }
        }

        @Test func logLevelCanChangeFromManyThreads() {
            let original = LlamaDecisionModel.logLevel
            defer { LlamaDecisionModel.logLevel = original }
            DispatchQueue.concurrentPerform(iterations: 1_000) { index in
                LlamaDecisionModel.logLevel = LlamaDecisionModel.LogLevel.allCases[index % 5]
                _ = LlamaDecisionModel.logLevel
            }
            LlamaDecisionModel.logLevel = .error
            #expect(LlamaDecisionModel.logLevel == .error)
        }

        @Test func tokenLogProbabilities() {
            // Label "yes" has tokens 0 and 1; label "no" has token 2.
            let logits: [Float] = [2, 0, 1, -1]
            let result = LlamaDecisionModel.tokenLogProbabilities(logits: logits, tokenMap: [[0, 1], [2]])

            let denominator = log(exp(2.0) + exp(0.0) + exp(1.0) + exp(-1.0))
            #expect(abs(result[0][0] - (2 - denominator)) < 1e-9)
            #expect(abs(result[0][1] - (0 - denominator)) < 1e-9)
            #expect(abs(result[1][0] - (1 - denominator)) < 1e-9)
        }
    }

    @Suite("LlamaDecisionModel chat template")
    struct LlamaDecisionModelChatTemplateTests {
        @Test func modelWithTemplateAnswers() async throws {
            try await TinyLlamaModel.withFile(chatTemplate: TinyLlamaModel.chatML) { path in
                let model = LlamaDecisionModel(modelPath: path, gpuLayers: 0)
                defer { model.removeFromCache() }
                let session = DecisionSession(model: model, state: "ticket")
                let probability = try await session.probability(of: "Is this urgent?")
                #expect(abs(probability - 0.5) < 1e-6)
            }
        }

        @Test func modelWithoutTemplateIsUnavailable() async throws {
            try await TinyLlamaModel.withFile(chatTemplate: nil) { path in
                let model = LlamaDecisionModel(modelPath: path, gpuLayers: 0)
                defer { model.removeFromCache() }
                let session = DecisionSession(model: model, state: "ticket")
                await expectDecisionError(
                    .modelUnavailable(
                        "The GGUF file has no chat template. "
                            + "Use a file with a `tokenizer.chat_template` value, "
                            + "such as a conversion of an instruction-tuned model."
                    )
                ) {
                    _ = try await session.probability(of: "Is this urgent?")
                }
            }
        }
    }

    @Suite(
        "LlamaDecisionModel inference",
        .serialized,
        .enabled(if: ProcessInfo.processInfo.environment["LLAMA_MODEL_PATH"] != nil)
    )
    struct LlamaDecisionModelInferenceTests {
        let model = LlamaDecisionModel(
            modelPath: ProcessInfo.processInfo.environment["LLAMA_MODEL_PATH"]!
        )

        @Test func binaryChoiceAndScore() async throws {
            let session = DecisionSession(
                model: model,
                state: .text("Our checkout has returned 500 errors since 9am. Customers cannot pay.")
            )

            let probability = try await session.probability(
                of: "Is this ticket about a software error?"
            )
            #expect((0 ... 1).contains(probability))

            let response = try await session.decide([
                .choice(
                    instructions: "Which label fits this ticket?",
                    options: [
                        ChoiceOption("billing", description: "Payments and refunds"),
                        ChoiceOption("bug", description: "Software errors"),
                    ]
                ),
                .score(
                    instructions: "How urgent is this ticket?",
                    levels: ["Routine", "Soon", "Immediate"]
                ),
            ])
            #expect(try response.answers().count == 2)
            #expect((response.usage.inputTokenCount ?? 0) > 0)
            // The model has no prefix cache.
            #expect(response.usage.cachedInputTokenCount == 0)

            guard case .choice(let choice) = try response.answers()[0] else {
                Issue.record("Expected a choice answer.")
                return
            }
            #expect(choice.distribution.contains { $0.option == choice.value })

            guard case .score(let score) = try response.answers()[1] else {
                Issue.record("Expected a score answer.")
                return
            }
            #expect(score.probabilities.count == 3)
            #expect((0 ... 2).contains(score.value))
        }

        @Test func sessionSurvivesCacheRemoval() async throws {
            let model = self.model
            let session = DecisionSession(
                model: model,
                state: .text("I was charged twice for my subscription this month.")
            )

            _ = try await session.probability(of: "Is the customer requesting a refund?")
            #expect(model.isLoaded)

            model.removeFromCache()
            #expect(!model.isLoaded)

            // The session retains its weights,
            // so it keeps answering without loading them into the cache again.
            let probability = try await session.probability(of: "Is the customer requesting a refund?")
            #expect((0 ... 1).contains(probability))
            #expect(!model.isLoaded)
        }

        @Test func diagnosticsDurationIsPerQuestion() async throws {
            var model = self.model
            model.rotationDebiasing = true
            let session = DecisionSession(
                model: model,
                state: .text("I was charged twice for my subscription this month.")
            )

            let response = try await session.decide([
                .choice(
                    instructions: "Which label fits this ticket?",
                    options: [
                        ChoiceOption("billing", description: "Payments and refunds"),
                        ChoiceOption("bug", description: "Software errors"),
                        ChoiceOption("account", description: "Login and account access"),
                        ChoiceOption("sales", description: "Pricing and upgrades"),
                    ]
                ),
                .binary(instructions: "Is the customer requesting a refund?"),
            ])

            #expect(response.testDiagnostics.count == 2)
            // Rotation debiasing evaluates the choice once per option (four prompts)
            // and the binary question once,
            // so the first answer's attributed duration is the longer one.
            #expect(response.testDiagnostics[0].duration > response.testDiagnostics[1].duration)
            #expect(response.testDiagnostics[1].duration > .zero)
        }

        @Test func promptLongerThanBatchSize() async throws {
            var model = self.model
            model.batchSize = 32
            let filler = Array(
                repeating: "The quick brown fox jumps over the lazy dog.",
                count: 30
            ).joined(separator: " ")
            let session = DecisionSession(model: model, state: .text(filler))

            let probability = try await session.probability(of: "Is this text about an animal?")
            #expect((0 ... 1).contains(probability))
        }
    }
#endif
