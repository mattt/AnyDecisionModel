import Foundation

extension StubURLProtocol.Host {
    /// An error that stops a test when a stub host does not receive the expected requests.
    struct MissingRequests: Error, CustomStringConvertible {
        let expected: Int
        let received: Int

        var description: String {
            "Expected \(expected) request(s), but the stub host received \(received) after \(maximumPollChecks) checks."
        }
    }

    /// Waits until this host records at least `count` requests.
    ///
    /// Use this instead of a fixed sleep
    /// when a test must act after a request reaches the stub,
    /// because a slow runner can take longer than any fixed sleep
    /// to start the request.
    /// If the requests do not arrive,
    /// this method throws ``MissingRequests``, which fails the test.
    func waitForRequests(count: Int = 1) async throws {
        guard try await poll(until: { recorded.count >= count }) else {
            throw MissingRequests(expected: count, received: recorded.count)
        }
    }
}
