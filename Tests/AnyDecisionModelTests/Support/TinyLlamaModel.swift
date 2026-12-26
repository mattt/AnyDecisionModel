import Foundation

#if Llama
    import LlamaSwift

    /// A GGUF model file that a test writes, so that a decision can run without a download.
    ///
    /// The model is a one-layer llama whose weights are all zero,
    /// so every token is equally likely after any prompt.
    /// The vocabulary has a token for each byte, the "yes" and "no" labels,
    /// and the ChatML control tokens.
    enum TinyLlamaModel {
        private struct WriteError: Error {}

        /// A chat template that llama.cpp recognizes as ChatML.
        static let chatML =
            "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' "
            + "+ message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}"

        /// Writes a model to a new temporary file and passes its path to `body`.
        ///
        /// - Parameters:
        ///   - chatTemplate: The chat template to store in the file, or `nil` for none.
        ///   - body: A function that uses the file, which is deleted when the function returns.
        static func withFile<R>(
            chatTemplate: String?,
            _ body: (String) async throws -> R
        ) async throws -> R {
            let url = FileManager.default.temporaryDirectory
                .appendingPathComponent("tiny-llama-\(UUID().uuidString).gguf")
            defer { try? FileManager.default.removeItem(at: url) }
            try write(to: url.path, chatTemplate: chatTemplate)
            return try await body(url.path)
        }

        private static func write(to path: String, chatTemplate: String?) throws {
            // Token types: 1 is normal, 2 unknown, 3 control, and 6 byte.
            var tokens: [(text: String, type: Int32)] = [("<unk>", 2), ("<s>", 3), ("</s>", 3)]
            tokens += (0 ... 255).map { (String(format: "<0x%02X>", $0), 6) }
            // The tokenizer builds "yes" from "ye", because it merges two pieces at a time.
            tokens += [("ye", 1), ("yes", 1), ("no", 1), ("<|im_start|>", 3), ("<|im_end|>", 3)]

            let file = gguf_init_empty()
            defer { gguf_free(file) }
            gguf_set_val_str(file, "general.architecture", "llama")
            gguf_set_val_u32(file, "llama.context_length", 4096)
            gguf_set_val_u32(file, "llama.embedding_length", 32)
            gguf_set_val_u32(file, "llama.block_count", 1)
            gguf_set_val_u32(file, "llama.feed_forward_length", 32)
            gguf_set_val_u32(file, "llama.attention.head_count", 1)
            gguf_set_val_f32(file, "llama.attention.layer_norm_rms_epsilon", 1e-5)
            gguf_set_val_str(file, "tokenizer.ggml.model", "llama")
            gguf_set_val_bool(file, "tokenizer.ggml.add_space_prefix", false)
            if let chatTemplate {
                gguf_set_val_str(file, "tokenizer.chat_template", chatTemplate)
            }

            let texts = tokens.map { strdup($0.text) }
            defer { texts.forEach { free($0) } }
            var textPointers = texts.map { UnsafePointer($0) }
            gguf_set_arr_str(file, "tokenizer.ggml.tokens", &textPointers, tokens.count)
            let types = tokens.map(\.type)
            gguf_set_arr_data(file, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types, types.count)
            let scores = [Float](repeating: 0, count: tokens.count)
            gguf_set_arr_data(file, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores, scores.count)

            guard
                let context = ggml_init(
                    ggml_init_params(mem_size: 1 << 20, mem_buffer: nil, no_alloc: false)
                )
            else { throw WriteError() }
            defer { ggml_free(context) }
            let vocabularySize = Int64(tokens.count)
            let tensors: [(name: String, shape: [Int64])] = [
                ("token_embd.weight", [32, vocabularySize]),
                ("output_norm.weight", [32]),
                ("output.weight", [32, vocabularySize]),
                ("blk.0.attn_norm.weight", [32]),
                ("blk.0.attn_q.weight", [32, 32]),
                ("blk.0.attn_k.weight", [32, 32]),
                ("blk.0.attn_v.weight", [32, 32]),
                ("blk.0.attn_output.weight", [32, 32]),
                ("blk.0.ffn_norm.weight", [32]),
                ("blk.0.ffn_gate.weight", [32, 32]),
                ("blk.0.ffn_down.weight", [32, 32]),
                ("blk.0.ffn_up.weight", [32, 32]),
            ]
            for (name, shape) in tensors {
                let tensor = ggml_new_tensor(context, GGML_TYPE_F32, Int32(shape.count), shape)
                ggml_set_name(tensor, name)
                memset(ggml_get_data(tensor), 0, ggml_nbytes(tensor))
                gguf_add_tensor(file, tensor)
            }
            guard gguf_write_to_file(file, path, false) else { throw WriteError() }
        }
    }
#endif
