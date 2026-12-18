// swift-tools-version: 6.2
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "AnyDecisionModel",
    platforms: [
        .macOS(.v26),
        .iOS(.v26),
    ],
    products: [
        .library(
            name: "AnyDecisionModel",
            targets: ["AnyDecisionModel"]
        )
    ],
    traits: [
        .trait(name: "MLX"),
        .trait(name: "CoreAI"),
        .trait(name: "Llama"),
        .default(enabledTraits: []),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift-lm", .upToNextMinor(from: "3.33.0")),
        // `HubClient` is public in the MLX models.
        // coreai-kit 0.8.0 requires swift-huggingface `0.11.0..<1.0.0`,
        // so the range keeps 0.11 and later 0.x releases
        // until coreai-kit allows 1.x.
        .package(url: "https://github.com/huggingface/swift-huggingface", "0.11.0" ..< "2.0.0"),
        .package(url: "https://github.com/huggingface/swift-transformers", from: "1.4.0"),
        .package(url: "https://github.com/huggingface/swift-jinja", "2.4.2" ..< "4.0.0"),
        // `ModelStore` and `EngineVariant` are public in `CoreAIDecisionModel`,
        // and a 0.x minor release of coreai-kit can change them.
        .package(url: "https://github.com/john-rocky/coreai-kit", .upToNextMinor(from: "0.8.0")),
        .package(url: "https://github.com/mattt/llama.swift", .upToNextMajor(from: "3.0.0")),
        .package(url: "https://github.com/apple/swift-http-types", from: "1.5.0"),
    ],
    targets: [
        .target(
            name: "AnyDecisionModel",
            dependencies: [
                .product(name: "HTTPTypes", package: "swift-http-types"),
                .product(
                    name: "HTTPTypesFoundation",
                    package: "swift-http-types",
                    // It extends URLSession, which WASI doesn't have.
                    condition: .when(platforms: [
                        .macOS, .macCatalyst, .iOS, .tvOS, .watchOS, .visionOS, .linux, .windows, .android,
                    ])
                ),
                .product(
                    name: "MLXLLM",
                    package: "mlx-swift-lm",
                    condition: .when(traits: ["MLX"])
                ),
                .product(
                    name: "MLXVLM",
                    package: "mlx-swift-lm",
                    condition: .when(traits: ["MLX"])
                ),
                .product(
                    name: "MLXLMCommon",
                    package: "mlx-swift-lm",
                    condition: .when(traits: ["MLX"])
                ),
                .product(
                    name: "MLXHuggingFace",
                    package: "mlx-swift-lm",
                    condition: .when(traits: ["MLX"])
                ),
                .product(
                    name: "HuggingFace",
                    package: "swift-huggingface",
                    condition: .when(traits: ["MLX"])
                ),
                .product(
                    name: "Tokenizers",
                    package: "swift-transformers",
                    condition: .when(traits: ["MLX", "CoreAI"])
                ),
                .product(
                    name: "Hub",
                    package: "swift-transformers",
                    condition: .when(traits: ["MLX"])
                ),
                .product(
                    name: "Jinja",
                    package: "swift-jinja",
                    condition: .when(traits: ["MLX"])
                ),
                .product(
                    name: "CoreAIKit",
                    package: "coreai-kit",
                    condition: .when(traits: ["CoreAI"])
                ),
                .product(
                    name: "LlamaSwift",
                    package: "llama.swift",
                    condition: .when(traits: ["Llama"])
                ),
            ]
        ),
        .testTarget(
            name: "AnyDecisionModelTests",
            dependencies: ["AnyDecisionModel"],
            resources: [.copy("Fixtures")]
        ),
    ]
)
