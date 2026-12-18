#!/usr/bin/env bash
# Writes the JSONValue fixture for the AnyDecisionModel tests.
#
# The fixture records how AnyLanguageModel's JSONValue decodes each JSON text,
# so that the tests can check that AnyDecisionModel's JSONValue
# decodes the same text to the same cases,
# without a package dependency on AnyLanguageModel.
#
#     scripts/jsonvalue-fixtures.sh [path to an AnyLanguageModel checkout]
#
# The default path is ~/Code/AnyLanguageModel.
# The checkout can have any directory name.
# The script builds a temporary package that depends on that checkout,
# so it needs network access to resolve AnyLanguageModel's dependencies.
set -euo pipefail

repository_root="$(cd "$(dirname "$0")/.." && pwd)"
anylanguagemodel="${1:-$HOME/Code/AnyLanguageModel}"
if [ ! -f "$anylanguagemodel/Package.swift" ]; then
    echo "error: no Swift package at $anylanguagemodel" >&2
    exit 1
fi
anylanguagemodel="$(cd "$anylanguagemodel" && pwd)"
if ! revision="$(git -C "$anylanguagemodel" describe --tags --always --dirty)"; then
    echo "error: can't read the revision of $anylanguagemodel" >&2
    exit 1
fi
output="$repository_root/Tests/AnyDecisionModelTests/Fixtures/JSONValue/anylanguagemodel.json"

scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
mkdir -p "$scratch/Sources/Fixtures"

cat >"$scratch/Package.swift" <<EOF
// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "Fixtures",
    platforms: [.macOS(.v26)],
    dependencies: [.package(name: "AnyLanguageModel", path: "$anylanguagemodel")],
    targets: [
        .executableTarget(
            name: "Fixtures",
            dependencies: [.product(name: "AnyLanguageModel", package: "AnyLanguageModel")]
        )
    ]
)
EOF

cat >"$scratch/Sources/Fixtures/main.swift" <<'EOF'
import AnyLanguageModel
import Foundation

/// The JSON texts to decode.
/// The tests read the texts from the fixture.
let texts = [
    "null", "true", "false",
    "0", "-7", "27", "27.0", "-0.0", "-0", "1e3", "1E3", "2.5e1", "1e+16", "1e21",
    "0.5", "-2.5", "0.1", "1e-05", "5e-324", "1.7976931348623157e308",
    "9007199254740992", "9007199254740993", "-9007199254740993",
    "9223372036854775807", "-9223372036854775808",
    "9223372036854775808", "-9223372036854775809", "18446744073709551616",
    "1e400",
    #""""#, #""text""#, #""27""#, #""é😀\n""#,
    "[]", "{}", #"[1, 2.5, "x", null, true]"#,
    #"{"b": 1, "a": [27.0, {"c": 9007199254740993}], "é": 0.25}"#,
]

/// Writes a value's cases as text, with object keys sorted.
func cases(_ value: JSONValue) -> String {
    switch value {
    case .null:
        return "null"
    case .bool(let value):
        return "bool(\(value))"
    case .int(let value):
        return "int(\(value))"
    case .double(let value):
        return "double(\(value))"
    case .string(let value):
        return "string(\(String(reflecting: value)))"
    case .array(let values):
        return "array([\(values.map(cases).joined(separator: ", "))])"
    case .object(let members):
        let items = members.keys.sorted().map { "\(String(reflecting: $0)): \(cases(members[$0]!))" }
        return "object([\(items.joined(separator: ", "))])"
    }
}

struct Fixture: Encodable {
    struct Case: Encodable {
        var json: String
        /// The cases, or `nil` if the text doesn't decode.
        var cases: String?
    }

    var revision: String
    var cases: [Case]
}

let fixture = Fixture(
    revision: CommandLine.arguments[1],
    cases: texts.map { text in
        let value = try? JSONDecoder().decode(JSONValue.self, from: Data(text.utf8))
        return Fixture.Case(json: text, cases: value.map(cases))
    }
)
let encoder = JSONEncoder()
encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
FileHandle.standardOutput.write(try encoder.encode(fixture))
FileHandle.standardOutput.write(Data("\n".utf8))
EOF

mkdir -p "$(dirname "$output")"
if [ "$(uname -s)" = "Darwin" ]; then
    swift=(xcrun swift)
else
    swift=(swift)
fi
"${swift[@]}" build --package-path "$scratch" --configuration release >&2
"${swift[@]}" run --package-path "$scratch" --configuration release --skip-build Fixtures "$revision" >"$output"
echo "Wrote $output" >&2
