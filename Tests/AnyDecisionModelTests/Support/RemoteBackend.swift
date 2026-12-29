import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A remote backend, whose model sends the key "secret".
enum RemoteBackend: CaseIterable {
    case openAI, gemini, systemOne, jev, ollama

    func model(
        baseURL: URL,
        session: URLSession,
        retryPolicy: RetryPolicy = .never
    ) throws -> any DecisionModel {
        switch self {
        case .openAI:
            OpenAIDecisionModel(baseURL: baseURL, apiKey: "secret", session: session, retryPolicy: retryPolicy)
        case .gemini:
            GeminiDecisionModel(baseURL: baseURL, apiKey: "secret", session: session, retryPolicy: retryPolicy)
        case .systemOne:
            try SystemOneDecisionModel(
                baseURL: baseURL,
                modelID: "m",
                apiKey: "secret",
                headers: ["Cache-Control": "max-age=60"],
                session: session,
                retryPolicy: retryPolicy
            )
        case .jev:
            SystemOneDecisionModel.jev(
                baseURL: baseURL,
                apiKey: "secret",
                session: session,
                retryPolicy: retryPolicy
            )
        case .ollama:
            SystemOneDecisionModel.ollama(
                modelID: "m",
                baseURL: baseURL,
                apiKey: "secret",
                session: session,
                retryPolicy: retryPolicy
            )
        }
    }

    /// The header that carries the key, as the server receives it.
    var keyHeader: String {
        self == .gemini ? "x-goog-api-key: secret" : "authorization: bearer secret"
    }
}

/// Asks `model` a question about the state "prompt", which must throw, and returns the error.
func errorOfDecision(with model: any DecisionModel) async throws -> any Error {
    try #require(
        await #expect(throws: (any Error).self) {
            _ = try await DecisionSession(model: model, state: .text("prompt")).probability(of: "Is it urgent?")
        }
    )
}
