import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A redirect decides where a model's key and state go next,
/// so a remote backend follows one only to the server that the caller chose.
@Suite("Redirects", .timeLimit(.minutes(1)))
struct RedirectTests {
    /// The other origin has another port, and with `localhost` another host too.
    @Test(arguments: RemoteBackend.allCases, ["127.0.0.1", "localhost"])
    func aRedirectToAnotherOriginThrows(backend: RemoteBackend, host: String) async throws {
        for status in [301, 302, 303, 307, 308] {
            let other = try LoopbackServer()
            defer { other.stop() }
            let location = "http://\(host):\(other.url.port!)/moved"
            let server = try LoopbackServer { _ in
                .init(status: status, headers: ["Location": location], body: "moved")
            }
            defer { server.stop() }

            // The default policy repeats some requests, but not one that was redirected.
            let model = try backend.model(
                baseURL: server.url,
                session: .makeWithoutCache(),
                retryPolicy: .default
            )
            let error = try await #require(errorOfDecision(with: model) as? DecisionError)

            #expect(error.kind == .httpError)
            #expect(error.response?.status.code == status)
            #expect(error.response?.headerFields[.location] == location)
            #expect(!error.isRetryable)
            #expect(server.requests.count == 1)
            #expect(server.requests.first?.lowercased().contains(backend.keyHeader) == true)
            #expect(other.requests.isEmpty, "The other origin received a request after a \(status).")
        }
    }

    @Test(arguments: RemoteBackend.allCases, [307, 308])
    func aRedirectToTheSameOriginKeepsTheKey(backend: RemoteBackend, status: Int) async throws {
        // The second redirect checks that the key isn't lost after the first one.
        let server = try LoopbackServer { path in
            switch path {
            case "/moved": .init(status: status, headers: ["Location": "/again"])
            case "/again": .init()
            default: .init(status: status, headers: ["Location": "/moved"])
            }
        }
        defer { server.stop() }

        _ = try await errorOfDecision(with: backend.model(baseURL: server.url, session: .makeWithoutCache()))

        #expect(server.requests.count == 3)
        for request in server.requests {
            #expect(request.lowercased().contains(backend.keyHeader))
            #if !canImport(FoundationNetworking)
                // FoundationNetworking follows every redirect without the body.
                #expect(request.contains("prompt"))
            #endif
        }
    }

    @Test(arguments: [301, 302, 303])
    func theseRedirectsToTheSameOriginDropTheBody(status: Int) async throws {
        let server = try LoopbackServer { path in
            path == "/moved" ? .init() : .init(status: status, headers: ["Location": "/moved"])
        }
        defer { server.stop() }

        _ = try await URLSession.makeWithoutCache().send(.post, url: server.url, body: Data("prompt".utf8))

        #expect(server.requests.count == 2)
        let last = try #require(server.requests.last)
        #expect(last.hasPrefix("GET /moved "))
        #expect(!last.contains("prompt"))
    }

    /// A caller's delegate that sends every redirected request to `target`, or refuses it.
    private final class CallersDelegate: NSObject, URLSessionTaskDelegate, Sendable {
        let target: URL?
        let redirects = LockedState(0)
        let challenges = LockedState(0)
        /// The name of the queue that each message arrived on.
        let queues = LockedState<[String?]>([])

        init(target: URL?) { self.target = target }

        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            willPerformHTTPRedirection response: HTTPURLResponse,
            newRequest request: URLRequest,
            completionHandler: @escaping @Sendable (URLRequest?) -> Void
        ) {
            redirects.withLock { $0 += 1 }
            queues.withLock { $0.append(OperationQueue.current?.name) }
            var request = request
            request.url = target
            completionHandler(target == nil ? nil : request)
        }

        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            didReceive challenge: URLAuthenticationChallenge,
            completionHandler:
                @escaping @Sendable (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
        ) {
            challenges.withLock { $0 += 1 }
            queues.withLock { $0.append(OperationQueue.current?.name) }
            completionHandler(.performDefaultHandling, nil)
        }
    }

    /// Sends a request that the server redirects, and returns the status of the answer.
    private static func status(from server: LoopbackServer, delegate: CallersDelegate) async throws -> Int? {
        let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }
        do {
            let (_, response) = try await session.send(
                .post,
                url: server.url,
                headers: ["Authorization": "Bearer secret"],
                body: Data("prompt".utf8)
            )
            return response.statusCode
        } catch let error as DecisionError {
            return error.response?.status.code
        }
    }

    @Test func theCallersDelegateCantSendARequestToAnotherOrigin() async throws {
        let other = try LoopbackServer()
        defer { other.stop() }
        for location in ["/moved", "\(other.url)/moved"] {
            let server = try LoopbackServer { _ in .init(status: 307, headers: ["Location": location]) }
            defer { server.stop() }
            let delegate = CallersDelegate(target: other.url)

            #expect(try await Self.status(from: server, delegate: delegate) == 307)

            // The delegate isn't asked about a redirect that is refused in any case.
            #expect(delegate.redirects.withLock { $0 } == (location == "/moved" ? 1 : 0))
            #expect(server.requests.count == 1)
            #expect(other.requests.isEmpty)
        }
    }

    @Test(arguments: [true, false])
    func theCallersDelegateDecidesAboutTheSameOrigin(follows: Bool) async throws {
        let server = try LoopbackServer { path in
            path == "/chosen" ? .init() : .init(status: 307, headers: ["Location": "/moved"])
        }
        defer { server.stop() }
        let delegate = CallersDelegate(target: follows ? server.url.appendingPathComponent("chosen") : nil)

        #expect(try await Self.status(from: server, delegate: delegate) == (follows ? 200 : 307))
        #expect(delegate.redirects.withLock { $0 } == 1)
        #expect(server.requests.count == (follows ? 2 : 1))
        #expect(server.requests.allSatisfy { $0.lowercased().contains("authorization: bearer secret") })
    }

    @Test func theCallersDelegateStillReceivesAChallenge() async throws {
        let server = try LoopbackServer { _ in
            .init(status: 401, headers: ["WWW-Authenticate": #"Basic realm="test""#])
        }
        defer { server.stop() }
        let delegate = CallersDelegate(target: nil)
        let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
        defer { session.finishTasksAndInvalidate() }

        let error = await #expect(throws: DecisionError.self) {
            _ = try await session.send(.post, url: server.url, body: Data("{}".utf8))
        }

        #expect(error?.kind == .authenticationFailed)
        #expect(delegate.challenges.withLock { $0 } == 1)
    }

    /// Before Swift 6.3, FoundationNetworking never ends such a request by itself.
    @Test func aChallengeWithoutADelegateThrows() async throws {
        let server = try LoopbackServer { _ in
            .init(status: 401, headers: ["WWW-Authenticate": #"Basic realm="test""#])
        }
        defer { server.stop() }

        let error = await #expect(throws: DecisionError.self) {
            _ = try await URLSession.makeWithoutCache().send(.post, url: server.url, body: Data("{}".utf8))
        }

        #expect(error?.kind == .authenticationFailed)
        #expect(error?.response?.status.code == 401)
    }

    @Test(arguments: [307, 401])
    func theCallersDelegateIsAskedOnItsOwnQueue(status: Int) async throws {
        let server = try LoopbackServer { _ in
            .init(status: status, headers: ["Location": "/moved", "WWW-Authenticate": #"Basic realm="test""#])
        }
        defer { server.stop() }
        let delegate = CallersDelegate(target: nil)
        let queue = OperationQueue()
        queue.name = "The caller's queue"
        queue.maxConcurrentOperationCount = 1
        let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: queue)
        defer { session.finishTasksAndInvalidate() }

        await #expect(throws: DecisionError.self) {
            _ = try await session.send(.post, url: server.url, body: Data("{}".utf8))
        }

        #expect(delegate.queues.withLock { $0 } == ["The caller's queue"])
    }

    @Test(arguments: [
        ("https://example.com/a", "https://EXAMPLE.com:443/b?c", true),
        ("http://localhost:11434", "http://localhost:11434/v1", true),
        ("http://example.com", "https://example.com", false),
        ("https://example.com:8443", "http://example.com:8443", false),
        ("https://example.com", "https://www.example.com", false),
        ("https://example.com", "https://example.com:8443", false),
        ("https://example.com", "https://example.com.evil.test", false),
        ("https://example.com", "https://example.com@evil.test", false),
    ])
    func anOriginIsASchemeAHostAndAPort(first: String, second: String, isSame: Bool) throws {
        let first = try #require(URL(string: first))
        let second = try #require(URL(string: second))
        #expect(haveSameOrigin(first, second) == isSame)
        #expect(haveSameOrigin(second, first) == isSame)
    }
}
