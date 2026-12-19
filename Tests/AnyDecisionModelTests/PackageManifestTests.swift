import Foundation
import Testing

/// Checks the version ranges of the dependencies whose types are public.
///
/// A release of one of these dependencies must not change
/// this package's public API for callers.
@Suite("Package manifest")
struct PackageManifestTests {
    /// `ModelStore` and `EngineVariant` are public in `CoreAIDecisionModel`,
    /// so the range must exclude the next 0.x minor release.
    /// coreai-kit 0.8.1 is the first release that accepts swift-huggingface 1.x,
    /// so the range starts at 0.8.1.
    @Test func coreAIKitAcceptsOnlyPatchReleases() throws {
        let range = try requirement(for: "https://github.com/john-rocky/coreai-kit")
        #expect(range == PackageVersion(0, 8, 1) ..< PackageVersion(0, 9, 0))
    }

    /// `HubClient` is public in the MLX models,
    /// so the range must accept only the 1.x releases.
    @Test func swiftHuggingFaceAcceptsOnlyVersion1() throws {
        let range = try requirement(for: "https://github.com/huggingface/swift-huggingface")
        #expect(range == PackageVersion(1, 0, 0) ..< PackageVersion(2, 0, 0))
    }

    /// `HTTPResponse` is public in `DecisionError`,
    /// so the range must stop before the next major release.
    @Test func swiftHTTPTypesStopsBeforeTheNextMajorRelease() throws {
        let range = try requirement(for: "https://github.com/apple/swift-http-types")
        #expect(range.upperBound == PackageVersion(2, 0, 0))
    }
}

/// A semantic version without prerelease or build identifiers.
private struct PackageVersion: Comparable, CustomStringConvertible {
    var major: Int
    var minor: Int
    var patch: Int

    init(_ major: Int, _ minor: Int, _ patch: Int) {
        self.major = major
        self.minor = minor
        self.patch = patch
    }

    init?(_ string: Substring) {
        let parts = string.split(separator: ".").compactMap { Int($0) }
        guard parts.count == 3 else { return nil }
        self.init(parts[0], parts[1], parts[2])
    }

    var description: String { "\(major).\(minor).\(patch)" }

    static func < (lhs: Self, rhs: Self) -> Bool {
        (lhs.major, lhs.minor, lhs.patch) < (rhs.major, rhs.minor, rhs.patch)
    }
}

private struct ManifestError: Error, CustomStringConvertible {
    var description: String
}

/// Returns the version range that `Package.swift` requires for a dependency.
///
/// This reads the manifest's source
/// and supports the requirement forms that it uses:
/// `from:`, `.upToNextMajor(from:)`, `.upToNextMinor(from:)`, and `"a" ..< "b"`.
private func requirement(for url: String) throws -> Range<PackageVersion> {
    let manifestURL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("Package.swift")
    let manifest = try String(contentsOf: manifestURL, encoding: .utf8)
    let prefix = ".package(url: \"\(url)\", "
    let lines = manifest.split(separator: "\n").filter { $0.contains(prefix) }
    guard lines.count == 1, let line = lines.first, let start = line.range(of: prefix) else {
        throw ManifestError(description: "Expected one dependency on \(url), found \(lines.count)")
    }
    let text = line[start.upperBound...].trimmingCharacters(in: CharacterSet(charactersIn: " ),"))

    let versions = text.split(separator: "\"").compactMap(PackageVersion.init)
    if versions.count == 2, text.contains("..<") {
        return versions[0] ..< versions[1]
    }
    if versions.count == 1, text.hasPrefix(".upToNextMinor(from:") {
        let lower = versions[0]
        return lower ..< PackageVersion(lower.major, lower.minor + 1, 0)
    }
    if versions.count == 1, text.hasPrefix("from:") || text.hasPrefix(".upToNextMajor(from:") {
        let lower = versions[0]
        return lower ..< PackageVersion(lower.major + 1, 0, 0)
    }
    throw ManifestError(description: "Unsupported requirement for \(url): \(text)")
}
