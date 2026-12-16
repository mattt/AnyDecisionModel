import Foundation

/// Writes JSON as Python's `json.dumps(value, ensure_ascii=False)` does,
/// for prompts that model repositories build with Python.
///
/// `JSONValue` differs from Python's values in two ways that affect the text.
/// `JSONValue` objects have no key order, so object keys are sorted by code point.
/// `JSONValue` keeps every number as a `Double`,
/// so ``number(_:)`` writes whole numbers below 2^53 as integers,
/// where Python keeps a `float` such as `27.0` or `-0.0` as it is.
enum PythonJSON {
    /// Encodes a JSON value.
    ///
    /// - Parameters:
    ///   - value: The value.
    ///   - indent: The number of spaces for each level, as Python's `indent`,
    ///     or `nil` for Python's default compact form,
    ///     which separates items with `", "` and keys from values with `": "`.
    static func encode(_ value: JSONValue, indent: Int? = nil) -> String {
        encode(value, indent: indent, level: 0)
    }

    private static func encode(_ value: JSONValue, indent: Int?, level: Int) -> String {
        switch value {
        case .null:
            return "null"
        case .bool(let value):
            return value ? "true" : "false"
        case .number(let value):
            return number(value)
        case .string(let value):
            return string(value)
        case .array(let elements):
            guard !elements.isEmpty else { return "[]" }
            let items = elements.map { encode($0, indent: indent, level: level + 1) }
            return container(items, open: "[", close: "]", indent: indent, level: level)
        case .object(let members):
            guard !members.isEmpty else { return "{}" }
            let keys = members.keys.sorted { $0.unicodeScalars.lexicographicallyPrecedes($1.unicodeScalars) }
            let items = keys.map { key in
                "\(string(key)): \(encode(members[key]!, indent: indent, level: level + 1))"
            }
            return container(items, open: "{", close: "}", indent: indent, level: level)
        }
    }

    /// Lays out the items of an array or object.
    private static func container(_ items: [String], open: String, close: String, indent: Int?, level: Int)
        -> String
    {
        guard let indent else {
            return open + items.joined(separator: ", ") + close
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

    /// Encodes a number as Python writes it in JSON, as far as a `Double` allows.
    ///
    /// `JSONValue` keeps every number as a `Double`,
    /// so it can't tell a Python `int` from a `float` with the same value.
    /// A whole number below 2^53 in magnitude is written as an `int`:
    /// `27.0` as `27` and `-0.0` as `0`, where Python writes `27.0` and `-0.0` for a `float`.
    /// Any other number is written as Python's `repr` of a `float`, such as `89.5` or `1e-05`,
    /// so the integer 2^53 is written as `9007199254740992.0`.
    static func number(_ value: Double) -> String {
        if value.isNaN { return "NaN" }
        if value.isInfinite { return value < 0 ? "-Infinity" : "Infinity" }
        if value == value.rounded(), abs(value) < 0x1p53 {
            return String(Int64(value))
        }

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
        let sign: String = value < 0 ? "-" : ""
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
