import Foundation

#if MLX
    import MLX
    import MLXLMCommon

    /// A key-value cache for one sequence whose attention is bidirectional.
    ///
    /// The cache returns no attention mask,
    /// so each query attends to every key in the cache and in its own forward pass,
    /// including the keys after it.
    /// Language models in mlx-swift-lm ask their cache for the mask,
    /// so this cache makes a causal model's layers attend bidirectionally without changing the model.
    ///
    /// Positions continue from the cached tokens:
    /// a forward pass after `n` cached tokens starts at position `n`.
    final class BidirectionalKVCache: KVCache {
        private var keys: MLXArray?
        private var values: MLXArray?
        private(set) var offset = 0

        var maxSize: Int? { nil }

        func innerState() -> [MLXArray] {
            [keys, values].compactMap { $0 }
        }

        func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
            if let currentKeys = self.keys, let currentValues = self.values {
                self.keys = concatenated([currentKeys, keys], axis: 2)
                self.values = concatenated([currentValues, values], axis: 2)
            } else {
                self.keys = keys
                self.values = values
            }
            offset += keys.dim(2)
            return (self.keys!, self.values!)
        }

        var state: [MLXArray] {
            get { innerState() }
            set {
                keys = newValue.first
                values = newValue.last
                offset = keys?.dim(2) ?? 0
            }
        }

        var metaState: [String] {
            get { [""] }
            set {}
        }

        var isTrimmable: Bool { false }

        func trim(_ n: Int) -> Int { 0 }

        func makeMask(n: Int, windowSize: Int?, returnArray: Bool) -> MLXFast.ScaledDotProductAttentionMaskMode {
            .none
        }

        func copy() -> any KVCache {
            let copy = BidirectionalKVCache()
            copy.keys = keys
            copy.values = values
            copy.offset = offset
            return copy
        }
    }
#endif
