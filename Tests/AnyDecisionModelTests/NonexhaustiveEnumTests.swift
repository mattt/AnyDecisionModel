#if hasAttribute(nonexhaustive) && (os(macOS) || os(Linux))
    import Foundation
    import Testing

    /// Checks that a client in another package
    /// must handle unknown cases of the public enums that can grow.
    ///
    /// Code in this package needs no `@unknown default` case,
    /// so these tests type-check client source with `swiftc`
    /// against the `AnyDecisionModel` module that the test build produced.
    /// The client has no package name,
    /// so the compiler treats it as code in another package.
    /// The tests need a compiler that has the `nonexhaustive` attribute.
    ///
    /// On Linux, the suite is skipped
    /// if it finds no `swiftc` and built module that a client can import.
    /// On macOS, the suite always runs,
    /// so a module that the suite can't find fails the tests instead.
    @Suite(
        "Nonexhaustive enums",
        .disabled(if: hasCModuleDependencies, cModuleDependencyReason),
        .enabled(if: ClientCompiler.isAvailable, ClientCompiler.unavailableReason)
    )
    struct NonexhaustiveEnumTests {
        /// The enums that later versions can extend, as the compiler names them,
        /// with an exhaustive `switch` over the known cases of each.
        static let switches: [(name: String, source: String)] = {
            var switches: [(name: String, source: String)] = [
                (
                    "DecisionState",
                    "func f(_ x: DecisionState) -> Int { switch x { case .text: 0; case .json: 1; case .segments: 2 FALLBACK } }"
                ),
                (
                    "DecisionState.Segment",
                    "func f(_ x: DecisionState.Segment) -> Int { switch x { case .text: 0; case .attachment: 1 FALLBACK } }"
                ),
                (
                    "DecisionState.Attachment.Kind",
                    """
                    func f(_ x: DecisionState.Attachment.Kind) -> Int {
                        switch x { case .image: 0; case .audio: 1; case .video: 2; case .document: 3 FALLBACK }
                    }
                    """
                ),
                (
                    "DecisionState.Attachment.Source",
                    "func f(_ x: DecisionState.Attachment.Source) -> Int { switch x { case .data: 0; case .url: 1 FALLBACK } }"
                ),
                (
                    "GeminiDecisionModel.MediaResolution",
                    """
                    func f(_ x: GeminiDecisionModel.MediaResolution) -> Int {
                        switch x { case .low: 0; case .medium: 1; case .high: 2; case .ultraHigh: 3 FALLBACK }
                    }
                    """
                ),
                (
                    "RetryPolicy.Strategy",
                    "func f(_ x: RetryPolicy.Strategy) -> Int { switch x { case .constant: 0; case .exponential: 1 FALLBACK } }"
                ),
            ]
            #if canImport(CoreGraphics) && canImport(ImageIO)
                switches.append(
                    (
                        "DecisionState.Attachment.ImageEncodingError",
                        """
                        func f(_ x: DecisionState.Attachment.ImageEncodingError) -> Int {
                            switch x { case .imageConversionFailed: 0 FALLBACK }
                        }
                        """
                    )
                )
            #endif
            return switches
        }()

        /// An exhaustive `switch` over `JSONValue`, which stays exhaustive.
        static let control = """
            func f(_ x: JSONValue) -> Int {
                switch x { case .null: 0; case .bool: 1; case .int: 2; case .double: 3; case .string: 4; case .array: 5; case .object: 6 }
            }
            """

        /// Returns client source with each `switch`, and the given fallback case.
        static func clientSource(fallback: String) -> String {
            let functions = (switches.map(\.source) + [control]).enumerated().map { index, source in
                source
                    .replacingOccurrences(of: "func f(", with: "func f\(index)(")
                    .replacingOccurrences(of: " FALLBACK", with: fallback)
            }
            return (["import AnyDecisionModel"] + functions).joined(separator: "\n\n") + "\n"
        }

        @Test func swift6ClientMustHandleUnknownCases() throws {
            let result = try typeCheckClient(Self.clientSource(fallback: ""), swiftVersion: "6")
            #expect(result.status != 0)
            for (name, _) in Self.switches {
                #expect(
                    result.output.contains(
                        "error: switch covers known cases, but '\(name)' may have additional unknown values"
                    ),
                    "No error for \(name):\n\(result.output)"
                )
            }
            #expect(!result.output.contains("'JSONValue' may have additional unknown values"))
        }

        @Test func swift5ClientIsWarnedAboutUnknownCases() throws {
            let result = try typeCheckClient(Self.clientSource(fallback: ""), swiftVersion: "5")
            #expect(result.status == 0, "\(result.output)")
            for (name, _) in Self.switches {
                #expect(
                    result.output.contains(
                        "warning: switch covers known cases, but '\(name)' may have additional unknown values"
                    ),
                    "No warning for \(name):\n\(result.output)"
                )
            }
        }

        @Test func clientWithUnknownDefaultCompiles() throws {
            let result = try typeCheckClient(Self.clientSource(fallback: "; @unknown default: -1"), swiftVersion: "6")
            #expect(result.status == 0, "\(result.output)")
            #expect(!result.output.contains("may have additional unknown values"))
        }

        /// The documentation recommends `@unknown default` over `default`,
        /// because only `@unknown default` keeps the warning for a known case that a `switch` leaves out.
        @Test func unknownDefaultStillWarnsAboutAMissingKnownCase() throws {
            let source = """
                import AnyDecisionModel

                func unknown(_ x: DecisionState) -> Int { switch x { case .text: 0; case .json: 1; @unknown default: -1 } }

                func plain(_ x: DecisionState) -> Int { switch x { case .text: 0; case .json: 1; default: -1 } }
                """
            let result = try typeCheckClient(source, swiftVersion: "6")
            #expect(result.status == 0, "\(result.output)")
            #expect(result.output.contains("Client.swift:3:"), "\(result.output)")
            #expect(result.output.contains("warning: switch must be exhaustive"), "\(result.output)")
            #expect(result.output.contains("add missing case: '.segments(_)'"), "\(result.output)")
            #expect(!result.output.contains("Client.swift:5:"), "\(result.output)")
        }

        #if os(macOS)
            /// The lookup searches the enclosing `.build` directory
            /// when the directory of the tests has no module,
            /// as with the Swift Build system on Linux.
            /// This test runs that search on macOS, where it can be checked,
            /// from a directory in `.build` without a module or a `Modules` directory.
            @Test func buildDirectorySearchFindsTheModule() throws {
                let expected = try #require(ClientCompiler.shared).modules.standardizedFileURL
                let start = expected.deletingLastPathComponent().appendingPathComponent("NoModules")
                #expect(!FileManager.default.fileExists(atPath: start.path))
                let found = try #require(ClientCompiler.findInBuildDirectory(of: start))
                #expect(found.modules.standardizedFileURL == expected)
            }
        #endif
    }

    #if MLX || CoreAI
        /// Whether the module depends on C modules that the client can't find.
        ///
        /// With the MLX or CoreAI trait, the module depends on C modules,
        /// such as `yyjson` and `_NumericsShims`,
        /// whose module maps are in the build directory and in dependency checkouts.
        /// A `swiftc` call with only the products directory can't load them.
        /// The traits add backends, not cases of these enums,
        /// so the tests without these traits cover the enums.
        private let hasCModuleDependencies = true
    #else
        private let hasCModuleDependencies = false
    #endif

    private let cModuleDependencyReason: Comment =
        "With the MLX or CoreAI trait, swiftc can't load the module's C dependencies."

    /// Type-checks client source against the built `AnyDecisionModel` module,
    /// and returns the compiler's exit status and output.
    private func typeCheckClient(_ source: String, swiftVersion: String) throws -> (status: Int32, output: String) {
        let compiler = try #require(
            ClientCompiler.shared,
            "No AnyDecisionModel.swiftmodule next to the test bundle or in .build."
        )
        return try compiler.typeCheck(source, swiftVersion: swiftVersion)
    }

    /// A `swiftc` command and a directory with the built `AnyDecisionModel` module
    /// that a client can import.
    private struct ClientCompiler: Sendable {
        /// The directory that holds the module.
        let modules: URL

        /// The compiler and module that the tests use,
        /// or `nil` if the tests found none.
        static let shared: ClientCompiler? = find()

        #if os(macOS)
            /// Whether the suite runs.
            ///
            /// The suite always runs on macOS,
            /// so that a module it can't find fails the tests
            /// rather than hiding a missing attribute.
            static var isAvailable: Bool { true }
        #else
            /// Whether the suite runs.
            static var isAvailable: Bool { shared != nil }
        #endif

        static let unavailableReason: Comment =
            "No swiftc and built AnyDecisionModel module that a client can import."

        /// Type-checks client source and returns the compiler's exit status and output.
        func typeCheck(_ source: String, swiftVersion: String) throws -> (status: Int32, output: String) {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("NonexhaustiveEnumTests-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: directory) }
            let file = directory.appendingPathComponent("Client.swift")
            try source.write(to: file, atomically: true, encoding: .utf8)

            let arguments = [
                "swiftc", "-typecheck", "-swift-version", swiftVersion, "-module-name", "Client",
                // The module of a binary dependency, such as llama.cpp with the Llama trait,
                // is a framework in the directory of the modules with the Swift Build system,
                // and in its parent directory with the native build system.
                "-I", modules.path, "-F", modules.path, "-F", modules.deletingLastPathComponent().path,
                file.path,
            ]
            let process = Process()
            #if os(macOS)
                process.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
            #else
                process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            #endif
            process.arguments = arguments
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = pipe
            try process.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            return (process.terminationStatus, String(decoding: data, as: UTF8.self))
        }

        /// Returns the compiler and module that the tests use.
        ///
        /// The search starts from the directory of the test bundle on macOS,
        /// and from the directory of the test executable on Linux.
        /// It doesn't read `Bundle.allBundles` on Linux,
        /// because that crashes in the Foundation of Swift 6.2 on Linux.
        private static func find() -> ClientCompiler? {
            #if os(macOS)
                let packageRoot = URL(fileURLWithPath: #filePath)
                    .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
                let start =
                    Bundle.allBundles.map(\.bundleURL)
                    .first { $0.pathExtension == "xctest" }?
                    .deletingLastPathComponent()
                    ?? packageRoot.appendingPathComponent(".build")
                return findInBuildDirectory(of: start)
            #else
                return findInBuildDirectory(of: Bundle.main.bundleURL)
            #endif
        }

        /// Returns the first directory with a module that a client can import,
        /// starting from the directory of the tests.
        ///
        /// The native build system puts the modules
        /// in a `Modules` directory beside the tests.
        /// The Swift Build system puts them beside the tests on macOS
        /// and in another directory on Linux,
        /// so the search continues in the enclosing `.build` directory.
        /// A candidate counts only if a client that imports the module type-checks.
        static func findInBuildDirectory(of executableDirectory: URL) -> ClientCompiler? {
            let executableDirectory = executableDirectory.standardizedFileURL
            var candidates = [executableDirectory, executableDirectory.appendingPathComponent("Modules")]
                .filter(containsModule)
            if let buildDirectory = enclosingBuildDirectory(of: executableDirectory) {
                let found = moduleDirectories(in: buildDirectory)
                    .filter { !candidates.contains($0) }
                    .sorted { lhs, rhs in
                        // Prefer products to intermediates,
                        // then the directories nearest the test executable.
                        let lhsIntermediate = lhs.path.contains("Intermediates")
                        let rhsIntermediate = rhs.path.contains("Intermediates")
                        if lhsIntermediate != rhsIntermediate { return !lhsIntermediate }
                        return commonPrefixLength(lhs.path, executableDirectory.path)
                            > commonPrefixLength(rhs.path, executableDirectory.path)
                    }
                candidates += found.prefix(4)
            }
            for modules in candidates {
                let compiler = ClientCompiler(modules: modules)
                if let probe = try? compiler.typeCheck("import AnyDecisionModel\n", swiftVersion: "6"),
                    probe.status == 0
                {
                    return compiler
                }
            }
            return nil
        }

        private static func enclosingBuildDirectory(of directory: URL) -> URL? {
            var current = directory
            while current.pathComponents.count > 1 {
                if current.lastPathComponent == ".build" { return current }
                current = current.deletingLastPathComponent()
            }
            return nil
        }

        /// Returns the directories in a build directory that hold the module,
        /// leaving out dependency checkouts and caches.
        static func moduleDirectories(in buildDirectory: URL) -> [URL] {
            let skipped: Set<String> = ["checkouts", "repositories", "artifacts", "prebuilts", "index-build"]
            let rootDepth = buildDirectory.standardizedFileURL.pathComponents.count
            guard let enumerator = FileManager.default.enumerator(at: buildDirectory, includingPropertiesForKeys: nil)
            else { return [] }
            var directories: [URL] = []
            while let url = enumerator.nextObject() as? URL {
                let name = url.lastPathComponent
                if name == "AnyDecisionModel.swiftmodule" {
                    directories.append(url.deletingLastPathComponent().standardizedFileURL)
                    enumerator.skipDescendants()
                } else if skipped.contains(name) || name.hasSuffix(".swiftmodule")
                    || url.standardizedFileURL.pathComponents.count - rootDepth >= 6
                {
                    enumerator.skipDescendants()
                }
            }
            return directories
        }

        private static func commonPrefixLength(_ lhs: String, _ rhs: String) -> Int {
            zip(lhs, rhs).prefix { $0 == $1 }.count
        }

        private static func containsModule(_ directory: URL) -> Bool {
            FileManager.default.fileExists(
                atPath: directory.appendingPathComponent("AnyDecisionModel.swiftmodule").path
            )
        }
    }
#endif
