import Foundation
import Testing

@testable import AnyDecisionModel

#if MLX
    // MLX's cache limit is one setting for the process, and tests run at the same time.
    // So these tests give each manager functions that record its calls,
    // and no test here reads or changes MLX's settings.

    /// What a manager does to MLX.
    private enum Call: Equatable {
        case limit(Int)
        case clear
    }

    /// A manager that records its calls and doesn't run them.
    private struct RecordingManager {
        let manager: GPUMemoryManager
        private let recorded: Locked<[Call]>

        /// - Parameter cacheMemory: The size that the manager reads for MLX's cache.
        init(cacheMemory: Int = 1) {
            let recorded = Locked<[Call]>([])
            self.recorded = recorded
            manager = GPUMemoryManager(
                setCacheLimit: { limit in recorded.withLock { $0.append(.limit(limit)) } },
                cacheMemory: { cacheMemory },
                clearCache: { recorded.withLock { $0.append(.clear) } }
            )
        }

        var calls: [Call] { recorded.withLock { $0 } }
    }

    /// Lets a test hold a scope open until it chooses to end it.
    private actor Gate {
        private var isOpen = false
        private var waiters: [CheckedContinuation<Void, Never>] = []

        func wait() async {
            if isOpen { return }
            await withCheckedContinuation { waiters.append($0) }
        }

        func open() {
            isOpen = true
            waiters.forEach { $0.resume() }
            waiters = []
        }
    }

    private struct Failure: Error {}

    private let small = GPUMemoryConfiguration(activeCacheLimit: 100, idleCacheLimit: 10)
    private let large = GPUMemoryConfiguration(activeCacheLimit: 200, idleCacheLimit: 20)

    @Suite("GPUMemoryConfiguration")
    struct GPUMemoryConfigurationTests {
        @Test(arguments: [
            (3, 128_000_000), (4, 256_000_000), (6, 512_000_000), (8, 768_000_000), (36, 768_000_000),
        ])
        func automaticLimitDependsOnMemory(gigabytes: UInt64, limit: Int) {
            #expect(
                GPUMemoryConfiguration.automatic(physicalMemory: gigabytes << 30)
                    == GPUMemoryConfiguration(activeCacheLimit: limit, idleCacheLimit: 50_000_000)
            )
        }

        @Test func unconstrainedHasNoLimits() {
            let configuration = GPUMemoryConfiguration.unconstrained
            #expect(configuration.activeCacheLimit == .max)
            #expect(configuration.idleCacheLimit == .max)
            #expect(!configuration.clearCacheOnEviction)
        }

        /// MLX takes an unsigned limit, so a negative value would turn the limit off.
        @Test func negativeLimitsAreClamped() {
            var configuration = GPUMemoryConfiguration(activeCacheLimit: -1, idleCacheLimit: -1)
            #expect(configuration == GPUMemoryConfiguration(activeCacheLimit: 0, idleCacheLimit: 0))
            configuration.activeCacheLimit = .min
            configuration.idleCacheLimit = .min
            #expect(configuration == GPUMemoryConfiguration(activeCacheLimit: 0, idleCacheLimit: 0))
        }

        @Test func modelsUseTheAutomaticConfigurationByDefault() {
            #expect(MLXDecisionModel(modelID: "model").gpuMemory == .automatic)
            #expect(MLXHeadDecisionModel(modelID: "model", head: .jointSchema).gpuMemory == .automatic)
            #expect(MLXDecisionModel(modelID: "model", gpuMemory: small).gpuMemory == small)
            #expect(MLXHeadDecisionModel(modelID: "model", head: .jointSchema, gpuMemory: small).gpuMemory == small)
        }
    }

    @Suite("GPUMemoryManager", .timeLimit(.minutes(1)))
    struct GPUMemoryManagerTests {
        private let recording = RecordingManager()
        private var manager: GPUMemoryManager { recording.manager }

        /// Starts a scope in a task, and returns after the scope is active.
        private func startScope(
            _ configuration: GPUMemoryConfiguration,
            until gate: Gate
        ) async -> Task<Void, any Error> {
            let started = Gate()
            let task = Task { [manager] in
                try await manager.withScope(configuration) {
                    await started.open()
                    await gate.wait()
                    try Task.checkCancellation()
                }
            }
            await started.wait()
            return task
        }

        @Test func aScopeSetsTheActiveLimitAndThenTheIdleLimit() async {
            let value = await manager.withScope(small) {
                #expect(recording.calls == [.limit(100)])
                return 42
            }
            #expect(value == 42)
            #expect(recording.calls == [.limit(100), .limit(10)])
        }

        @Test func overlappingScopesUseTheLargestActiveLimit() async throws {
            let (first, second, third) = (Gate(), Gate(), Gate())
            let smallScope = await startScope(small, until: first)
            let largeScope = await startScope(large, until: second)
            let otherSmallScope = await startScope(small, until: third)
            #expect(recording.calls == [.limit(100), .limit(200), .limit(200)])

            await first.open()
            try await smallScope.value
            #expect(recording.calls.last == .limit(200))

            // The limit falls to that of the scope that remains, and not to the idle limit.
            await second.open()
            try await largeScope.value
            #expect(recording.calls.last == .limit(100))

            // The idle limit is the largest of every configuration that the process has used.
            await third.open()
            try await otherSmallScope.value
            #expect(recording.calls.last == .limit(20))
            #expect(recording.calls.count == 6)
        }

        @Test func aThrowEndsTheScope() async {
            await #expect(throws: Failure.self) {
                try await manager.withScope(small) { throw Failure() }
            }
            #expect(recording.calls == [.limit(100), .limit(10)])
        }

        @Test func aCancelledScopeEndsWhenItsWorkStops() async {
            let gate = Gate()
            let task = await startScope(small, until: gate)
            task.cancel()
            // The work hasn't stopped, so it can still use the GPU.
            #expect(recording.calls == [.limit(100)])

            await gate.open()
            await #expect(throws: CancellationError.self) { try await task.value }
            #expect(recording.calls == [.limit(100), .limit(10)])
        }

        /// MLX applies a lower limit only at its next allocation, so the manager frees a cache over the limit.
        @Test(arguments: [(10, false), (11, true)])
        func theLastScopeFreesACacheOverTheIdleLimit(cacheMemory: Int, isFreed: Bool) async {
            let recording = RecordingManager(cacheMemory: cacheMemory)
            await recording.manager.withScope(small) {
                await recording.manager.withScope(small) {}
                #expect(recording.calls == [.limit(100), .limit(100), .limit(100)])
            }
            #expect(recording.calls.dropFirst(3) == (isFreed ? [.limit(10), .clear] : [.limit(10)]))
        }

        /// MLX lets the cache exceed its limit by one buffer, which isn't a reason to free all of it.
        @Test func equalLimitsKeepTheCache() async {
            let recording = RecordingManager(cacheMemory: 101)
            let configuration = GPUMemoryConfiguration(activeCacheLimit: 100, idleCacheLimit: 100)
            await recording.manager.withScope(configuration) {}
            #expect(recording.calls == [.limit(100), .limit(100)])
            recording.manager.evict()
            #expect(recording.calls.last == .clear)
        }

        @Test func evictionWhenIdleSetsTheIdleLimitAndClearsTheCache() async {
            await manager.withScope(small) {}
            manager.evict()
            #expect(recording.calls == [.limit(100), .limit(10), .limit(10), .clear])
        }

        /// A removal during work doesn't write the limit, because an app can set its own during a request.
        @Test func evictionDuringWorkWaitsForTheLastScope() async throws {
            let (first, second) = (Gate(), Gate())
            let one = await startScope(small, until: first)
            let two = await startScope(small, until: second)
            manager.evict()
            #expect(recording.calls == [.limit(100), .limit(100)])

            await first.open()
            try await one.value
            #expect(recording.calls == [.limit(100), .limit(100), .limit(100)])

            await second.open()
            try await two.value
            #expect(recording.calls == [.limit(100), .limit(100), .limit(100), .limit(10), .clear])

            // The eviction happens once.
            await manager.withScope(small) {}
            #expect(recording.calls.dropFirst(5) == [.limit(100), .limit(10)])
        }

        /// The size that MLX reports can be out of date, so an eviction doesn't depend on it.
        @Test func evictionClearsTheCacheWhateverItsSize() async {
            let recording = RecordingManager(cacheMemory: 0)
            await recording.manager.withScope(small) { recording.manager.evict() }
            #expect(recording.calls == [.limit(100), .limit(10), .clear])
            recording.manager.evict()
            #expect(recording.calls.dropFirst(3) == [.limit(10), .clear])
        }

        @Test func evictionBeforeAnyWorkDoesNothing() async {
            manager.evict()
            #expect(recording.calls.isEmpty)
            await manager.withScope(small) {}
            #expect(recording.calls == [.limit(100), .limit(10)])
        }

        @Test func evictionFollowsTheConfigurationWithTheLargestIdleLimit() async {
            await manager.withScope(small) {}
            await manager.withScope(.unconstrained) {}
            manager.evict()
            #expect(recording.calls.last == .limit(.max))
            #expect(!recording.calls.contains(.clear))
        }

        /// With equal idle limits, the result doesn't depend on which configuration came first.
        @Test(arguments: [false, true])
        func evictionClearsTheCacheIfAnyTiedConfigurationDoes(clearsFirst: Bool) async {
            for clears in [clearsFirst, !clearsFirst] {
                let configuration = GPUMemoryConfiguration(
                    activeCacheLimit: 100,
                    idleCacheLimit: 10,
                    clearCacheOnEviction: clears
                )
                await manager.withScope(configuration) {}
            }
            manager.evict()
            #expect(recording.calls == [.limit(100), .limit(10), .limit(100), .limit(10), .limit(10), .clear])
        }

        @Test func evictionKeepsTheCacheIfNoConfigurationClearsIt() async {
            let configuration = GPUMemoryConfiguration(
                activeCacheLimit: 100,
                idleCacheLimit: 10,
                clearCacheOnEviction: false
            )
            await manager.withScope(configuration) {}
            manager.evict()
            #expect(recording.calls == [.limit(100), .limit(10), .limit(10)])
        }

        /// Limits that were set outside the lock could apply in the wrong order.
        @Test func concurrentScopesLeaveTheIdleLimit() async {
            await withTaskGroup(of: Void.self) { group in
                for index in 0 ..< 500 {
                    group.addTask { [manager] in
                        await manager.withScope(index.isMultiple(of: 2) ? small : large) { await Task.yield() }
                    }
                }
            }
            #expect(recording.calls.count == 1_000)
            #expect(recording.calls.last == .limit(20))
        }
    }

    /// Checks that every request and prewarm runs in a scope.
    ///
    /// The scope starts before the model loads,
    /// so a model that can't load shows it without a download or the GPU.
    @Suite("MLX executors' memory scopes")
    struct MLXExecutorMemoryTests {
        private static let directory = URL(fileURLWithPath: "/nonexistent/\(UUID().uuidString)")

        private func expectScopes(_ makeExecutor: (GPUMemoryManager) -> any DecisionModelExecutor) async {
            let recording = RecordingManager()
            let executor = makeExecutor(recording.manager)
            await #expect(throws: DecisionError.self) { try await executor.prewarm(for: "state") }
            #expect(recording.calls == [.limit(100), .limit(10)])
            await #expect(throws: DecisionError.self) {
                _ = try await executor.decide(
                    DecisionRequest(state: "state", questions: [.binary(instructions: "A?")])
                )
            }
            #expect(recording.calls == [.limit(100), .limit(10), .limit(100), .limit(10)])
        }

        @Test(arguments: [MLXDecisionModel.PromptFormat.automatic, .standard, .d1LFM2, .nemotronDecision()])
        func decisionModelRunsInAScope(format: MLXDecisionModel.PromptFormat) async {
            let model = MLXDecisionModel(
                modelID: "model",
                directory: Self.directory,
                promptFormat: format,
                gpuMemory: small
            )
            await expectScopes { MLXDecisionExecutor(model: model, memoryManager: $0) }
        }

        @Test func headDecisionModelRunsInAScope() async {
            let model = MLXHeadDecisionModel(
                modelID: "model",
                directory: Self.directory,
                head: .jointSchema,
                gpuMemory: small
            )
            await expectScopes { HeadDecisionExecutor<JointSchemaHead>(model: model, memoryManager: $0) }
        }
    }
#endif
