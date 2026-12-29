/// The token IDs that a local model reads.
struct Vocabulary: Hashable, Sendable {
    /// The number of token IDs, which start at 0.
    let size: Int

    /// Returns whether an ID is in the vocabulary and an exact `Int32`,
    /// the type of the token IDs that MLX reads.
    func contains(_ id: Int) -> Bool {
        (0 ..< size).contains(id) && Int32(exactly: id) != nil
    }

    /// Checks that every token of a rendered text is in the vocabulary.
    ///
    /// - Parameters:
    ///   - tokens: The token IDs from the tokenizer.
    ///   - part: The name of the rendered text, for the error.
    /// - Throws: ``DecisionError/modelUnavailable(_:)`` for a token ID outside the vocabulary.
    func checkInput(_ tokens: [Int], part: String) throws {
        if let id = tokens.first(where: { !contains($0) }) {
            throw DecisionError.modelUnavailable(
                "The rendered \(part) has the token ID \(id), "
                    + "outside the model's vocabulary of \(size) tokens."
            )
        }
    }
}
