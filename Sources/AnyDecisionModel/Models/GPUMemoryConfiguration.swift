import Foundation

#if MLX
    /// The limits that the MLX models, ``MLXDecisionModel`` and ``MLXHeadDecisionModel``,
    /// set on MLX's cache of GPU buffers.
    ///
    /// The Core AI and llama.cpp models don't use this configuration.
    ///
    /// MLX keeps freed GPU buffers in a cache so that later allocations can reuse them.
    /// `MLX.Memory.cacheLimit` sets the size of that cache.
    /// MLX's own default is close to the memory of the device,
    /// and prompts of many different lengths fill the cache with buffers that few later prompts can reuse.
    /// The limit doesn't include the weights or the arrays that a request is using.
    ///
    /// ```swift
    /// let limit = 256 * 1024 * 1024
    /// let model = MLXDecisionModel(
    ///     modelID: "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    ///     gpuMemory: .init(activeCacheLimit: limit, idleCacheLimit: limit)
    /// )
    /// ```
    ///
    /// The limit is one setting for the whole process.
    /// Every ``MLXDecisionModel`` and ``MLXHeadDecisionModel``, your app,
    /// and any other package that uses MLX write the same value.
    ///
    /// The models set the limit at these times:
    ///
    /// - When a request or a prewarm starts, including the time that it loads the model,
    ///   they set the largest ``activeCacheLimit`` of all requests and prewarms in progress.
    /// - When a request or a prewarm ends,
    ///   they set the largest active limit of those that remain,
    ///   or the idle limit if none remains.
    ///   MLX applies a lower limit only at its next allocation,
    ///   so when none remains, they also free all of MLX's cached buffers in the process
    ///   if the cache is larger than the idle limit
    ///   and an active limit since the models were last idle was higher than the idle limit.
    /// - When you remove a model from the shared cache while no request or prewarm is in progress,
    ///   they set the idle limit and, if ``clearCacheOnEviction`` is `true`,
    ///   free all of MLX's cached buffers in the process.
    ///   During a request or a prewarm, a removal doesn't change the limit.
    ///   The buffers are freed when the last one ends.
    ///   Before the first request or prewarm, a removal does neither.
    ///
    /// The idle limit is the largest ``idleCacheLimit`` of all configurations
    /// that requests and prewarms in the process have used.
    /// It doesn't decrease when you remove a model.
    /// Creating a model doesn't change the limit.
    ///
    /// The models don't read the limit before they change it, and they don't restore an earlier value.
    /// If your app or another package, such as AnyLanguageModel, sets `MLX.Memory.cacheLimit`,
    /// that value applies until a model's next change,
    /// and a value set during a request replaces the active limit.
    /// To keep one limit, use the same value for both limits of every model in each package,
    /// and don't set `MLX.Memory.cacheLimit` in other code.
    public struct GPUMemoryConfiguration: Hashable, Sendable {
        /// The limit on the size of the cache, in bytes, while a request or a prewarm is in progress.
        ///
        /// MLX can exceed the limit by one buffer.
        /// Values less than 0 are clamped to 0, which turns the cache off.
        public var activeCacheLimit: Int {
            didSet { activeCacheLimit = max(0, activeCacheLimit) }
        }

        /// The limit on the size of the cache, in bytes, while no request or prewarm is in progress.
        ///
        /// MLX can exceed the limit by one buffer.
        /// With a value less than ``activeCacheLimit``,
        /// the next request can start with an empty cache and allocate its buffers again.
        /// Values less than 0 are clamped to 0, which turns the cache off.
        public var idleCacheLimit: Int {
            didSet { idleCacheLimit = max(0, idleCacheLimit) }
        }

        /// Whether removing a model from the shared cache also frees MLX's cached buffers.
        ///
        /// The removed model's configuration doesn't decide this.
        /// The value comes from the configuration with the largest ``idleCacheLimit``
        /// of all configurations that requests and prewarms in the process have used.
        /// If several configurations have that limit, the buffers are freed if the value is `true` in any of them.
        public var clearCacheOnEviction: Bool

        /// Creates a memory configuration.
        ///
        /// - Parameters:
        ///   - activeCacheLimit: The limit on the size of the cache, in bytes,
        ///     while a request or a prewarm is in progress.
        ///   - idleCacheLimit: The limit on the size of the cache, in bytes,
        ///     while no request or prewarm is in progress.
        ///   - clearCacheOnEviction: Whether removing a model from the shared cache
        ///     also frees MLX's cached buffers.
        public init(activeCacheLimit: Int, idleCacheLimit: Int, clearCacheOnEviction: Bool = true) {
            self.activeCacheLimit = max(0, activeCacheLimit)
            self.idleCacheLimit = max(0, idleCacheLimit)
            self.clearCacheOnEviction = clearCacheOnEviction
        }

        /// Limits that depend on the memory of the device.
        ///
        /// The active limit is 128 MB with less than 4 GB of memory,
        /// 256 MB with less than 6 GB, 512 MB with less than 8 GB, and 768 MB otherwise.
        /// The idle limit is 50 MB.
        public static var automatic: GPUMemoryConfiguration {
            automatic(physicalMemory: ProcessInfo.processInfo.physicalMemory)
        }

        static func automatic(physicalMemory: UInt64) -> GPUMemoryConfiguration {
            let activeCacheLimit =
                switch physicalMemory >> 30 {
                case ..<4: 128_000_000
                case ..<6: 256_000_000
                case ..<8: 512_000_000
                default: 768_000_000
                }
            return GPUMemoryConfiguration(activeCacheLimit: activeCacheLimit, idleCacheLimit: 50_000_000)
        }

        /// No limit on the cache.
        ///
        /// The cache can grow to most of the device's memory,
        /// and removing a model doesn't free MLX's cached buffers,
        /// unless another configuration with the same idle limit does, as ``clearCacheOnEviction`` describes.
        /// After one request with this configuration,
        /// the idle limit stays off for the life of the process.
        public static var unconstrained: GPUMemoryConfiguration {
            GPUMemoryConfiguration(activeCacheLimit: .max, idleCacheLimit: .max, clearCacheOnEviction: false)
        }
    }
#endif
