import Foundation

/// JSON for a request body in which some objects keep the caller's order.
///
/// `JSONEncoder` chooses the order of an object's members:
/// with `.sortedKeys`, it sorts them,
/// and without it, the order can change between processes.
/// A remote backend sends the questions of a batch
/// and the options of a choice question in the caller's order,
/// so it writes those objects with this type.
/// Other objects use ``sortedObject(_:)``,
/// so the same request always has the same bytes.
indirect enum OrderedJSON {
    /// A value that the encoder writes.
    ///
    /// Pass an encoder with `.sortedKeys`,
    /// so that the objects in the value are sorted.
    case value(any Encodable)

    /// An object whose members are written in this order.
    case object([(key: String, value: OrderedJSON)])

    /// Returns an object whose members are sorted by key.
    ///
    /// Keys are compared by Unicode scalar values,
    /// which is the order that `JSONEncoder` uses for `.sortedKeys`.
    static func sortedObject(_ members: [String: OrderedJSON]) -> OrderedJSON {
        .object(
            members.sorted { $0.key.unicodeScalars.lexicographicallyPrecedes($1.key.unicodeScalars) }
                .map { (key: $0.key, value: $0.value) }
        )
    }

    /// Returns the JSON text of the value.
    ///
    /// The encoder writes each key and each ``value(_:)``,
    /// so they use its options, such as how it escapes slashes.
    /// The encoder must not use `.prettyPrinted`,
    /// because the text that this method adds has no whitespace.
    ///
    /// - Throws: The encoder's error for a value that it can't encode.
    ///   An `EncodingError` has the full coding path from the top of this value,
    ///   such as `state.score`, as if one encoder had written the whole body.
    func data(using encoder: JSONEncoder) throws -> Data {
        var data = Data()
        try append(to: &data, using: encoder, codingPath: [])
        return data
    }

    private func append(to data: inout Data, using encoder: JSONEncoder, codingPath: [any CodingKey]) throws {
        switch self {
        case .value(let value):
            do {
                data.append(try encoder.encode(value))
            } catch EncodingError.invalidValue(let value, let context) {
                // Each value is encoded as a separate root,
                // so its coding path starts at the value.
                // Add the keys of the objects that contain it.
                throw EncodingError.invalidValue(
                    value,
                    EncodingError.Context(
                        codingPath: codingPath + context.codingPath,
                        debugDescription: context.debugDescription,
                        underlyingError: context.underlyingError
                    )
                )
            }
        case .object(let members):
            data.append(UInt8(ascii: "{"))
            for (index, member) in members.enumerated() {
                if index > 0 {
                    data.append(UInt8(ascii: ","))
                }
                data.append(try encoder.encode(member.key))
                data.append(UInt8(ascii: ":"))
                try member.value.append(
                    to: &data,
                    using: encoder,
                    codingPath: codingPath + [MemberKey(stringValue: member.key)]
                )
            }
            data.append(UInt8(ascii: "}"))
        }
    }

    /// The key of an object member in a coding path.
    private struct MemberKey: CodingKey {
        var stringValue: String
        var intValue: Int? { nil }

        init(stringValue: String) {
            self.stringValue = stringValue
        }

        init?(intValue: Int) {
            return nil
        }
    }
}
