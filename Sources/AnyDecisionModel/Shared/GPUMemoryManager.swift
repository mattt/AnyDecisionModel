import Foundation

#if MLX
    import MLX

    /// Sets MLX's cache limit for the requests and prewarms of every MLX model in the process.
    ///
    /// This follows the memory manager of AnyLanguageModel's `MLXLanguageModel`.
    /// See ``GPUMemoryConfiguration`` for the rules.
    final class GPUMemoryManager: Sendable {
        /// The manager that all MLX models share, because MLX has one cache for the process.
        static let shared = GPUMemoryManager(
            setCacheLimit: { Memory.cacheLimit = $0 },
            cacheMemory: { Memory.cacheMemory },
            clearCache: { Memory.clearCache() }
        )

        private struct State {
            /// Every configuration that a scope has used.
            var configurations: Set<GPUMemoryConfiguration> = []
            var activeScopes: [UUID: GPUMemoryConfiguration] = [:]
            /// Whether a model was removed while a scope was active.
            var isEvictionPending = false
            /// The highest active limit since the last time that no scope was active.
            var highestActiveCacheLimit = 0

            var idleCacheLimit: Int? { configurations.map(\.idleCacheLimit).max() }

            /// The limit that applies now, or `nil` before the first scope.
            var cacheLimit: Int? { activeScopes.values.map(\.activeCacheLimit).max() ?? idleCacheLimit }

            var clearsCacheOnEviction: Bool {
                configurations.contains { $0.idleCacheLimit == idleCacheLimit && $0.clearCacheOnEviction }
            }
        }

        private let state = Locked(State())
        private let setCacheLimit: @Sendable (Int) -> Void
        private let cacheMemory: @Sendable () -> Int
        private let clearCache: @Sendable () -> Void

        /// Creates a manager. Tests pass functions that record the calls and don't change MLX's settings.
        init(
            setCacheLimit: @escaping @Sendable (Int) -> Void,
            cacheMemory: @escaping @Sendable () -> Int,
            clearCache: @escaping @Sendable () -> Void
        ) {
            self.setCacheLimit = setCacheLimit
            self.cacheMemory = cacheMemory
            self.clearCache = clearCache
        }

        /// Runs an operation that uses the GPU, with a configuration's active limit.
        ///
        /// The scope ends when the operation returns or throws.
        /// A cancelled operation keeps its scope until it stops.
        func withScope<T>(
            _ configuration: GPUMemoryConfiguration,
            isolation: isolated (any Actor)? = #isolation,
            _ operation: () async throws -> T
        ) async rethrows -> T {
            let id = UUID()
            state.withLock { state in
                state.configurations.insert(configuration)
                state.activeScopes[id] = configuration
                state.highestActiveCacheLimit = max(state.highestActiveCacheLimit, configuration.activeCacheLimit)
                writeCacheLimit(of: state)
            }
            // The operation has released the weights that it held when the scope ends,
            // so a pending eviction can also free their buffers.
            defer { endScope(id) }
            return try await operation()
        }

        /// Sets the idle limit and clears the cache, now or when the last active scope ends.
        ///
        /// Call this after a model is removed from its shared cache.
        /// Before the first scope, it does nothing, because no model has used MLX.
        /// During a scope, it only records the eviction,
        /// so that a limit that other code set during a request stays until a scope starts or ends.
        func evict() {
            let clearsCache = state.withLock { state in
                guard !state.configurations.isEmpty else { return false }
                guard state.activeScopes.isEmpty else {
                    state.isEvictionPending = true
                    return false
                }
                writeCacheLimit(of: state)
                return state.clearsCacheOnEviction
            }
            if clearsCache { freeCache() }
        }

        /// What to do with the cache when a scope ends.
        private enum Cleanup {
            case none
            /// Free the cache if it is larger than a limit.
            case freeIfLarger(than: Int)
            case free
        }

        private func endScope(_ id: UUID) {
            let cleanup = state.withLock { state -> Cleanup in
                state.activeScopes[id] = nil
                writeCacheLimit(of: state)
                guard state.activeScopes.isEmpty, let idleCacheLimit = state.idleCacheLimit else { return .none }
                defer {
                    state.isEvictionPending = false
                    state.highestActiveCacheLimit = 0
                }
                if state.isEvictionPending, state.clearsCacheOnEviction { return .free }
                // MLX applies a lower limit only when it next allocates, which an idle process might never do.
                // The limit can also have fallen earlier, when a scope with a larger limit ended.
                // If it never fell, leave the cache alone: MLX lets it exceed its limit by one buffer.
                return idleCacheLimit < state.highestActiveCacheLimit ? .freeIfLarger(than: idleCacheLimit) : .none
            }
            switch cleanup {
            case .none: break
            case .freeIfLarger(let limit):
                // MLX reads this size without its allocator's lock, so the value can be out of date.
                // The worst result is to free the cache once too often or once too seldom.
                if let size = ignoringMLXErrors(cacheMemory), size > limit { freeCache() }
            case .free: freeCache()
            }
        }

        /// Sets the limit that applies now.
        ///
        /// Call this under the lock, so that two changes can't apply their limits in the wrong order.
        private func writeCacheLimit(of state: State) {
            guard let limit = state.cacheLimit else { return }
            ignoringMLXErrors { setCacheLimit(limit) }
        }

        /// Frees all of MLX's cached buffers, because MLX has no function that frees a part of them.
        ///
        /// Call this without the lock, because it waits for other calls that evaluate arrays.
        /// It doesn't wait for the GPU to finish work that is already submitted,
        /// so buffers that this work releases later can return to the cache, within the limit.
        /// A scope that starts in the meantime loses only buffers that it could have reused.
        private func freeCache() {
            ignoringMLXErrors(clearCache)
        }

        /// Calls MLX, and returns `nil` if MLX reports an error.
        ///
        /// The first call to MLX's allocator starts Metal,
        /// which fails without a Metal device or MLX's shader library.
        /// By default, MLX then stops the process.
        /// A limit isn't necessary for a correct answer, so the manager ignores the error.
        /// The model then loads, and reports a missing file or any other problem, as it would without a limit.
        /// The next change of the limit tries again.
        @discardableResult
        private func ignoringMLXErrors<T>(_ body: () -> T) -> T? {
            try? withError { body() }
        }
    }
#endif
