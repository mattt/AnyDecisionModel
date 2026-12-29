import Foundation
import Testing

@testable import AnyDecisionModel

#if MLX
    import MLX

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

        /// - Parameters:
        ///   - cacheMemory: The size that the manager reads for MLX's cache.
        ///   - failures: The number of calls, from the first, in which MLX reports an error.
        ///     The manager's calls for the size of the cache count, but aren't recorded.
        init(cacheMemory: Int = 1, failures: Int = 0) {
            let recorded = Locked<[Call]>([])
            let remainingFailures = Locked(failures)
            /// Runs a call, or reports an MLX error in its place.
            @Sendable func attempt(_ call: () -> Void) {
                let fails = remainingFailures.withLock { remaining in
                    defer { remaining = max(0, remaining - 1) }
                    return remaining > 0
                }
                if fails { reportMLXError() } else { call() }
            }
            self.recorded = recorded
            manager = GPUMemoryManager(
                setCacheLimit: { limit in attempt { recorded.withLock { $0.append(.limit(limit)) } } },
                cacheMemory: {
                    attempt {}
                    return cacheMemory
                },
                clearCache: { attempt { recorded.withLock { $0.append(.clear) } } }
            )
        }

        var calls: [Call] { recorded.withLock { $0 } }
    }

    /// Makes MLX report an error through its error handler, as it does when it can't start Metal.
    ///
    /// Outside `withError`, this stops the process.
    /// An empty array has no shape to read, so this needs neither Metal nor memory from MLX.
    private func reportMLXError() {
        _ = MLXArray.mlxNone.ndim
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

        /// The limit can fall while another scope is active, and MLX might not allocate after that.
        @Test(arguments: [(outer: 0, inner: 768_000_000), (outer: 100, inner: 200)])
        func aCacheThatAnEarlierScopeFilledIsFreed(outer: Int, inner: Int) async {
            let recording = RecordingManager(cacheMemory: inner)
            let low = GPUMemoryConfiguration(activeCacheLimit: outer, idleCacheLimit: outer)
            let high = GPUMemoryConfiguration(activeCacheLimit: inner, idleCacheLimit: outer)
            await recording.manager.withScope(low) {
                await recording.manager.withScope(high) {}
                #expect(recording.calls == [.limit(outer), .limit(inner), .limit(outer)])
            }
            #expect(recording.calls.dropFirst(3) == [.limit(outer), .clear])

            // Work that starts from idle doesn't count the earlier scope again.
            await recording.manager.withScope(low) {}
            #expect(recording.calls.dropFirst(5) == [.limit(outer), .limit(outer)])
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

        /// If MLX can't start, the operation still runs and its own error reaches the caller.
        @Test func aFailedFirstWriteIsIgnoredAndTheNextOneApplies() async {
            let recording = RecordingManager(failures: 1)
            await #expect(throws: Failure.self) {
                try await recording.manager.withScope(small) {
                    #expect(recording.calls.isEmpty)
                    throw Failure()
                }
            }
            #expect(recording.calls == [.limit(10)])
            #expect(await recording.manager.withScope(small) { 42 } == 42)
            #expect(recording.calls == [.limit(10), .limit(100), .limit(10)])
        }

        /// The first two calls are the writes of a scope.
        /// The third is the read of the size, the clear of a pending eviction, or the write of an idle one.
        @Test func everyCallToMLXCanFail() async {
            let read = RecordingManager(cacheMemory: 11, failures: 3)
            await read.manager.withScope(small) {}
            #expect(read.calls.isEmpty)

            let clear = RecordingManager(failures: 3)
            await clear.manager.withScope(small) { clear.manager.evict() }
            #expect(clear.calls.isEmpty)

            let evict = RecordingManager(cacheMemory: 0, failures: 5)
            await evict.manager.withScope(small) {}
            evict.manager.evict()
            #expect(evict.calls.isEmpty)
            await evict.manager.withScope(small) {}
            #expect(evict.calls == [.limit(100), .limit(10)])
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

        /// With equal idle limits, the result doesn't depend on which configuration came first,
        /// or on the order of a set, which can differ for each limit.
        @Test(arguments: [false, true], 1 ... 10)
        func evictionClearsTheCacheIfAnyTiedConfigurationDoes(clearsFirst: Bool, idleCacheLimit: Int) async {
            for clears in [clearsFirst, !clearsFirst] {
                let configuration = GPUMemoryConfiguration(
                    activeCacheLimit: idleCacheLimit,
                    idleCacheLimit: idleCacheLimit,
                    clearCacheOnEviction: clears
                )
                await manager.withScope(configuration) {}
            }
            manager.evict()
            #expect(recording.calls == Array(repeating: .limit(idleCacheLimit), count: 5) + [.clear])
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

        /// A missing file is still a `modelUnavailable` error if MLX can't start Metal.
        @Test func missingFilesAreReportedWhenMLXFails() async {
            let models: [(GPUMemoryManager) -> any DecisionModelExecutor] = [
                {
                    MLXDecisionExecutor(
                        model: MLXDecisionModel(modelID: "model", directory: Self.directory),
                        memoryManager: $0
                    )
                },
                {
                    HeadDecisionExecutor<JointSchemaHead>(
                        model: MLXHeadDecisionModel(modelID: "model", directory: Self.directory, head: .jointSchema),
                        memoryManager: $0
                    )
                },
            ]
            for makeExecutor in models {
                let executor = makeExecutor(RecordingManager(failures: .max).manager)
                await #expect {
                    try await executor.prewarm(for: "state")
                } throws: { ($0 as? DecisionError)?.kind == .modelUnavailable }
                await #expect {
                    _ = try await executor.decide(
                        DecisionRequest(state: "state", questions: [.binary(instructions: "A?")])
                    )
                } throws: { ($0 as? DecisionError)?.kind == .modelUnavailable }
            }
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
