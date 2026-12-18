import Foundation
import HTTPTypes
import Testing

@testable import AnyDecisionModel

/// Returns whether an error is a decision error with the kind, message, and question index of another.
///
/// `DecisionError` is not `Equatable`, because its underlying error can be any error,
/// so tests compare these fields.
func isDecisionError(_ error: any Error, like expected: DecisionError) -> Bool {
    guard let error = error as? DecisionError else { return false }
    return error.kind == expected.kind
        && error.message == expected.message
        && error.questionIndex == expected.questionIndex
}

/// Expects `body` to throw a decision error with the kind, message, and question index of `expected`.
func expectDecisionError<R>(
    _ expected: DecisionError,
    sourceLocation: SourceLocation = #_sourceLocation,
    performing body: () throws -> R
) {
    #expect(sourceLocation: sourceLocation) {
        try body()
    } throws: { error in
        isDecisionError(error, like: expected)
    }
}

/// Expects `body` to throw a decision error with the kind, message, and question index of `expected`.
func expectDecisionError<R>(
    _ expected: DecisionError,
    sourceLocation: SourceLocation = #_sourceLocation,
    performing body: () async throws -> R
) async {
    await #expect(sourceLocation: sourceLocation) {
        try await body()
    } throws: { error in
        isDecisionError(error, like: expected)
    }
}

extension DecisionError {
    /// The response body as text.
    var bodyText: String? {
        body.flatMap { String(data: $0, encoding: .utf8) }
    }

    /// Returns the value of a response header.
    func header(_ name: String) -> String? {
        HTTPField.Name(name).flatMap { response?.headerFields[$0] }
    }
}

extension DecisionError {
    /// Returns the error for an HTTP response with a status code, body text, and headers.
    ///
    /// - Parameters:
    ///   - statusCode: The HTTP status code, from 0 to 999.
    ///   - detail: The response body as text.
    ///   - headers: The response headers.
    static func responseError(
        statusCode: Int,
        detail: String = "",
        headers: [String: String] = [:]
    ) -> DecisionError {
        var fields = HTTPFields()
        for name in headers.keys.sorted() {
            fields.append(HTTPField(name: HTTPField.Name(name)!, value: headers[name]!))
        }
        return DecisionError(
            response: HTTPResponse(status: .init(code: statusCode), headerFields: fields),
            body: Data(detail.utf8)
        )
    }
}
