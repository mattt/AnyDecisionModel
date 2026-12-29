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
            update { state in
                state.configurations.insert(configuration)
                state.activeScopes[id] = configuration
            }
            // The operation has released the weights that it held when the scope ends,
            // so a pending eviction also frees their buffers.
            defer { update { $0.activeScopes[id] = nil } }
            return try await operation()
        }

        /// Sets the idle limit and clears the cache, now or when the last active scope ends.
        ///
        /// Call this after a model is removed from its shared cache.
        /// Before the first scope, it does nothing, because no model has used MLX.
        func evict() {
            update { state in
                state.isEvictionPending = !state.configurations.isEmpty
            }
        }

        /// Changes the state, and applies the limit and any eviction that follow from it.
        private func update(_ change: (inout State) -> Void) {
            // The largest size that the cache can keep, or `nil` to leave the cache to MLX.
            let maximumCacheMemory: Int? = state.withLock { state in
                let previousLimit = state.cacheLimit
                change(&state)
                // Set the limit under the lock, so that two changes can't apply their limits in the wrong order.
                if let limit = state.cacheLimit { setCacheLimit(limit) }
                guard state.activeScopes.isEmpty, let previousLimit, let idleCacheLimit = state.idleCacheLimit
                else { return nil }
                defer { state.isEvictionPending = false }
                if state.isEvictionPending, state.clearsCacheOnEviction { return 0 }
                // MLX applies a lower limit only when it next allocates, which an idle process might never do.
                // Without a lower limit, leave the cache alone: MLX lets it exceed its limit by one buffer.
                return idleCacheLimit < previousLimit ? idleCacheLimit : nil
            }
            guard let maximumCacheMemory, cacheMemory() > maximumCacheMemory else { return }
            // MLX has no function that frees a part of the cache, so this frees all of it.
            // Clearing the cache waits for evaluations in progress, so it runs after the lock.
            // A scope that starts in the meantime loses only buffers that it could have reused.
            clearCache()
        }
    }
#endif
