import Foundation

/// Writes JSON as Python's `json.dumps(value, ensure_ascii=False)` does,
/// for prompts that model repositories build with Python.
///
/// A ``JSONValue/int(_:)`` is written as a Python `int`,
/// and a ``JSONValue/double(_:)`` as a Python `float`, by ``float(_:)``.
///
/// A JSON state can differ from what Python writes for the same JSON text
/// in three ways, which the d1, Nemotron, and Clef prompts share:
///
/// - `JSONValue` objects have no key order, so object keys are sorted by code point.
/// - `JSONDecoder` reads a JSON number such as `27.0`, `-0.0`, or `1e+16`
///   as a whole number, so it decodes as ``JSONValue/int(_:)``
///   and is written as an integer, such as `27`, `0`, or `10000000000000000`.
///   Python reads a `float` and writes `27.0`, `-0.0`, or `1e+16`.
/// - An integer outside the range of `Int`, such as `-9223372036854775809`,
///   decodes as the nearest ``JSONValue/double(_:)``, which can lose digits,
///   and is written in exponent form, such as `-9.223372036854776e+18`.
///   Python keeps every digit of an `int`.
///   For an exact identifier outside the range of `Int`,
///   send a JSON string if the input schema allows one.
enum PythonJSON {
    /// Encodes a JSON value.
    ///
    /// - Parameters:
    ///   - value: The value.
    ///   - indent: The number of spaces for each level, as Python's `indent`,
    ///     or `nil` for Python's default compact form,
    ///     which separates items with `", "` and keys from values with `": "`.
    static func encode(_ value: JSONValue, indent: Int? = nil) -> String {
        encode(value, indent: indent, space: " ", level: 0)
    }

    /// Encodes a JSON value with no spaces between items,
    /// as Python's `json.dumps(value, ensure_ascii=False, separators=(",", ":"))` does.
    static func encodeWithoutSpaces(_ value: JSONValue) -> String {
        encode(value, indent: nil, space: "", level: 0)
    }

    /// - Parameter space: The text after each colon, and after each comma if there is no indent.
    private static func encode(_ value: JSONValue, indent: Int?, space: String, level: Int) -> String {
        switch value {
        case .null:
            return "null"
        case .bool(let value):
            return value ? "true" : "false"
        case .int(let value):
            return String(value)
        case .double(let value):
            return float(value)
        case .string(let value):
            return string(value)
        case .array(let elements):
            guard !elements.isEmpty else { return "[]" }
            let items = elements.map { encode($0, indent: indent, space: space, level: level + 1) }
            return container(items, open: "[", close: "]", indent: indent, space: space, level: level)
        case .object(let members):
            guard !members.isEmpty else { return "{}" }
            let keys = members.keys.sorted { $0.unicodeScalars.lexicographicallyPrecedes($1.unicodeScalars) }
            let items = keys.map { key in
                "\(string(key)):\(space)\(encode(members[key]!, indent: indent, space: space, level: level + 1))"
            }
            return container(items, open: "{", close: "}", indent: indent, space: space, level: level)
        }
    }

    /// Lays out the items of an array or object.
    private static func container(
        _ items: [String],
        open: String,
        close: String,
        indent: Int?,
        space: String,
        level: Int
    ) -> String {
        guard let indent else {
            return open + items.joined(separator: ",\(space)") + close
        }
        let inner = String(repeating: " ", count: indent * (level + 1))
        let outer = String(repeating: " ", count: indent * level)
        return "\(open)\n" + items.map { inner + $0 }.joined(separator: ",\n") + "\n\(outer)\(close)"
    }

    /// Encodes a string as a JSON string literal,
    /// escaping only what Python's JSON encoder escapes with `ensure_ascii=False`.
    static func string(_ string: String) -> String {
        var result = "\""
        for scalar in string.unicodeScalars {
            switch scalar {
            case "\"": result += "\\\""
            case "\\": result += "\\\\"
            case "\n": result += "\\n"
            case "\r": result += "\\r"
            case "\t": result += "\\t"
            case "\u{08}": result += "\\b"
            case "\u{0C}": result += "\\f"
            case _ where scalar.value < 0x20:
                let hex = String(scalar.value, radix: 16)
                result += "\\u" + String(repeating: "0", count: 4 - hex.count) + hex
            default:
                result.unicodeScalars.append(scalar)
            }
        }
        return result + "\""
    }

    /// Encodes a number as Python writes a `float` in JSON,
    /// which is Python's `repr` of the `float`,
    /// such as `27.0`, `-0.0`, `89.5`, `1e-05`, or `1e+16`.
    ///
    /// NaN and the infinities are written as `NaN`, `Infinity`, and `-Infinity`,
    /// as Python's `json.dumps` writes them by default.
    static func float(_ value: Double) -> String {
        if value.isNaN { return "NaN" }
        if value.isInfinite { return value < 0 ? "-Infinity" : "Infinity" }

        // Swift and Python both print the shortest digits that round-trip.
        // Read those digits and the decimal exponent from Swift's text,
        // then lay them out as Python's `repr` does.
        let text = String(abs(value))
        let (mantissa, exponent): (Substring, Int) =
            if let e = text.firstIndex(where: { $0 == "e" || $0 == "E" }) {
                (text[..<e], Int(text[text.index(after: e)...])!)
            } else {
                (text[...], 0)
            }
        let point = mantissa.firstIndex(of: ".") ?? mantissa.endIndex
        let integerDigits = mantissa[..<point]
        let fractionDigits = point == mantissa.endIndex ? "" : mantissa[mantissa.index(after: point)...]
        var digits = String(integerDigits + fractionDigits)
        // The position of the decimal point, counted from the start of `digits`.
        var decimalPoint = integerDigits.count + exponent
        while digits.count > 1, digits.first == "0" {
            digits.removeFirst()
            decimalPoint -= 1
        }
        while digits.count > 1, digits.last == "0" {
            digits.removeLast()
        }

        // Each layout is interpolated from typed parts,
        // because Swift 6.2 is slow to type-check long chains of `+`.
        let sign: String = value.sign == .minus ? "-" : ""
        if -4 < decimalPoint, decimalPoint <= 16 {
            if decimalPoint <= 0 {
                let zeros = String(repeating: "0", count: -decimalPoint)
                return "\(sign)0.\(zeros)\(digits)"
            }
            if decimalPoint >= digits.count {
                let zeros = String(repeating: "0", count: decimalPoint - digits.count)
                return "\(sign)\(digits)\(zeros).0"
            }
            let split = digits.index(digits.startIndex, offsetBy: decimalPoint)
            let integerPart = String(digits[..<split])
            let fractionPart = String(digits[split...])
            return "\(sign)\(integerPart).\(fractionPart)"
        }
        let leadingDigit = String(digits.first!)
        let fraction = String(digits.dropFirst())
        let fractionText: String = fraction.isEmpty ? "" : ".\(fraction)"
        let power = decimalPoint - 1
        let powerSign: String = power < 0 ? "-" : "+"
        let powerText: String = abs(power) < 10 ? "0\(abs(power))" : String(abs(power))
        return "\(sign)\(leadingDigit)\(fractionText)e\(powerSign)\(powerText)"
    }
}
