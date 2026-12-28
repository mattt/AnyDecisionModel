import Foundation
import Testing

@testable import AnyDecisionModel

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

/// A URL cache can keep a request's headers and body in files, without encryption,
/// so a model's key and state must not reach one.
@Suite("URL cache", .timeLimit(.minutes(1)))
struct URLCacheTests {
    @Test func theDefaultSessionHasNoCache() throws {
        let baseURL = URL(string: "https://example.com")!
        let models: [any DecisionModel] = [
            OpenAIDecisionModel(),
            GeminiDecisionModel(),
            try SystemOneDecisionModel(baseURL: baseURL, modelID: "m"),
            SystemOneDecisionModel.jev(),
            SystemOneDecisionModel.ollama(modelID: "m"),
        ]
        for model in models {
            let session = try #require(Mirror(reflecting: model).descendant("urlSession") as? URLSession)
            #expect(session.configuration.urlCache == nil, "\(type(of: model))")
        }
    }

    // This uses Apple's `URLCache` initializer and the Network framework.
    #if canImport(Network)
        /// A URL cache with files in a temporary directory.
        private final class TemporaryCache {
            let directory = FileManager.default.temporaryDirectory
                .appendingPathComponent("URLCacheTests-\(UUID().uuidString)")
            let cache: URLCache

            init() throws {
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
                cache = URLCache(memoryCapacity: 1_000_000, diskCapacity: 10_000_000, directory: directory)
            }

            deinit { try? FileManager.default.removeItem(at: directory) }

            func makeSession(
                delegate: (any URLSessionDelegate)? = nil,
                protocolClasses: [AnyClass] = []
            ) -> URLSession {
                let configuration = URLSessionConfiguration.default
                configuration.urlCache = cache
                configuration.httpAdditionalHeaders = ["cache-control": "max-age=60"]
                configuration.protocolClasses = protocolClasses + (configuration.protocolClasses ?? [])
                return URLSession(configuration: configuration, delegate: delegate, delegateQueue: nil)
            }

            /// Returns every byte in the cache's files,
            /// once a plain request that was sent last is in them.
            func contents() async throws -> Data {
                #expect(cache.currentMemoryUsage == 0, "The cache has a response in memory.")
                let server = try LoopbackServer()
                let url = try await server.start()
                defer { server.stop() }
                let marker = "control-\(UUID().uuidString)"
                var request = URLRequest(url: url)
                request.setValue(marker, forHTTPHeaderField: "Authorization")
                _ = try await makeSession().data(for: request)
                var contents = Data()
                let isStored = try await poll {
                    contents = files()
                    return contents.range(of: Data(marker.utf8)) != nil
                }
                try #require(isStored, "The cache stored nothing, so the test can't show a fault.")
                // The database can move an entry from one file to another during a read,
                // so a second read has what the first one missed.
                return contents + files()
            }

            private func files() -> Data {
                let files = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: nil)
                var contents = Data()
                while let file = files?.nextObject() as? URL {
                    // A directory has no contents, and the cache can remove a file at any time.
                    if let data = try? Data(contentsOf: file) { contents.append(data) }
                }
                return contents
            }
        }

        /// A remote backend.
        enum Backend: CaseIterable {
            case openAI, gemini, systemOne, jev, ollama

            func model(baseURL: URL, session: URLSession) throws -> any DecisionModel {
                switch self {
                case .openAI:
                    OpenAIDecisionModel(baseURL: baseURL, apiKey: "secret", session: session, retryPolicy: .never)
                case .gemini:
                    GeminiDecisionModel(baseURL: baseURL, apiKey: "secret", session: session, retryPolicy: .never)
                case .systemOne:
                    try SystemOneDecisionModel(
                        baseURL: baseURL,
                        modelID: "m",
                        apiKey: "secret",
                        headers: ["Cache-Control": "max-age=60"],
                        session: session,
                        retryPolicy: .never
                    )
                case .jev:
                    SystemOneDecisionModel.jev(
                        baseURL: baseURL,
                        apiKey: "secret",
                        session: session,
                        retryPolicy: .never
                    )
                case .ollama:
                    SystemOneDecisionModel.ollama(modelID: "m", baseURL: baseURL, apiKey: "secret", session: session)
                }
            }
        }

        /// What a server answers a request with, in the end.
        enum Reply: CaseIterable {
            case reply, error, stream

            var answer: LoopbackServer.Answer {
                let body = #"{"a":"reply"}"#
                return switch self {
                case .reply: .init(body: body)
                case .error: .init(status: 404, body: body)
                case .stream: .init(body: body, isStream: true)
                }
            }
        }

        /// A redirect that a URL cache stores together with its request.
        struct PermanentRedirect: CustomTestStringConvertible {
            let status: Int
            let toAnotherOrigin: Bool

            var testDescription: String { "\(status) to \(toAnotherOrigin ? "another" : "the same") origin" }

            static let all = [301, 308].flatMap { status in
                [false, true].map { PermanentRedirect(status: status, toAnotherOrigin: $0) }
            }
        }

        @Test(arguments: Backend.allCases, [nil] + PermanentRedirect.all)
        func aRequestIsntStored(backend: Backend, redirect: PermanentRedirect?) async throws {
            // The path that each backend sends its request to isn't known here,
            // so the server learns it from a first request, without a cache.
            let probe = try LoopbackServer()
            let probeURL = try await probe.start()
            defer { probe.stop() }
            try await decide(with: backend.model(baseURL: probeURL, session: .makeWithoutCache()))
            let path = try #require(probe.requests.first?.split(separator: " ").dropFirst().first.map(String.init))

            for reply in Reply.allCases {
                let other = try LoopbackServer(["/moved": reply.answer])
                let otherURL = try await other.start()
                defer { other.stop() }
                var answers = ["/moved": reply.answer, path: reply.answer]
                if let redirect {
                    let location =
                        redirect.toAnotherOrigin ? otherURL.appending(path: "moved").absoluteString : "/moved"
                    answers[path] = .init(status: redirect.status, headers: ["Location": location], body: "")
                }
                let server = try LoopbackServer(answers)
                let url = try await server.start()
                defer { server.stop() }
                let cache = try TemporaryCache()
                try await decide(with: backend.model(baseURL: url, session: cache.makeSession()))

                // The session follows a redirect to another origin too.
                #expect(server.requests.count + other.requests.count == (redirect == nil ? 1 : 2))
                #expect(server.requests.first?.contains("secret") == true)
                #expect(server.requests.first?.contains("prompt") == true)
                let contents = try await cache.contents()
                for secret in ["secret", "prompt", "reply"] {
                    #expect(contents.range(of: Data(secret.utf8)) == nil, "\(reply): the cache has the \(secret).")
                }
            }
        }

        /// Asks a question that every answer of the server makes throw.
        private func decide(with model: any DecisionModel) async throws {
            await #expect(throws: (any Error).self) {
                _ = try await DecisionSession(model: model, state: .text("prompt")).probability(of: "Is it urgent?")
            }
        }

        /// A caller's delegate that records its messages,
        /// and that replaces a redirected request or refuses it.
        private final class CallersDelegate: NSObject, URLSessionDataDelegate {
            let messages = LockedState<[String]>([])
            let follows: Bool

            init(follows: Bool) { self.follows = follows }

            func urlSession(
                _ session: URLSession,
                task: URLSessionTask,
                willPerformHTTPRedirection response: HTTPURLResponse,
                newRequest request: URLRequest,
                completionHandler: @escaping @Sendable (URLRequest?) -> Void
            ) {
                messages.withLock { $0.append("redirect") }
                var replacement = URLRequest(url: request.url!)
                replacement.setValue("secret", forHTTPHeaderField: "Authorization")
                completionHandler(follows ? replacement : nil)
            }

            // `URLSession.data(for:)` doesn't send these to a delegate, so `send` mustn't either.
            func urlSession(
                _ session: URLSession,
                dataTask: URLSessionDataTask,
                didReceive response: URLResponse,
                completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void
            ) {
                messages.withLock { $0.append("response") }
                completionHandler(.cancel)
            }

            func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
                messages.withLock { $0.append("data") }
            }

            func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
                messages.withLock { $0.append("completion") }
            }

            func urlSession(
                _ session: URLSession,
                task: URLSessionTask,
                didFinishCollecting metrics: URLSessionTaskMetrics
            ) {
                messages.withLock { $0.append("metrics") }
            }
        }

        @Test(arguments: [301, 307, 308], [true, false])
        func theCallersDelegateDecidesAboutARedirect(status: Int, follows: Bool) async throws {
            let server = try LoopbackServer([
                "/": .init(status: status, headers: ["Location": "/moved"]),
                "/moved": .init(body: #"{"a":"reply"}"#),
            ])
            let url = try await server.start()
            defer { server.stop() }
            let cache = try TemporaryCache()
            let delegate = CallersDelegate(follows: follows)
            let session = cache.makeSession(delegate: delegate)

            let body = Data(#"{"a":"prompt"}"#.utf8)
            let answer = try? await session.send(.post, url: url.appending(path: "/"), body: body)

            #expect((answer != nil) == follows)
            #expect(server.requests.count == (follows ? 2 : 1))
            #expect(server.requests.allSatisfy { $0.lowercased().contains("cache-control: max-age=60, no-store\r\n") })
            #expect(try await poll { delegate.messages.withLock { $0 } == ["redirect", "metrics"] })
            let contents = try await cache.contents()
            for secret in ["secret", "prompt", "reply"] {
                #expect(contents.range(of: Data(secret.utf8)) == nil, "The cache has the \(secret).")
            }
        }

        /// Answers every request to `stored.invalid` with `{"a":"reply"}`, and lets the session store it.
        private final class StoringURLProtocol: URLProtocol {
            override class func canInit(with request: URLRequest) -> Bool { request.url?.host == "stored.invalid" }
            override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

            override func startLoading() {
                let response = HTTPURLResponse(
                    url: request.url!,
                    statusCode: 200,
                    httpVersion: "HTTP/1.1",
                    headerFields: ["Content-Type": "application/json"]
                )!
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .allowed)
                client?.urlProtocol(self, didLoad: Data(#"{"a":"reply"}"#.utf8))
                client?.urlProtocolDidFinishLoading(self)
            }

            override func stopLoading() {}
        }

        @Test func aURLProtocolCantStoreAResponse() async throws {
            let cache = try TemporaryCache()
            let session = cache.makeSession(protocolClasses: [StoringURLProtocol.self])

            let (body, _) = try await session.send(
                .post,
                url: URL(string: "https://stored.invalid/")!,
                headers: ["Authorization": "secret"],
                body: Data("prompt".utf8)
            )

            #expect(body == Data(#"{"a":"reply"}"#.utf8))
            let contents = try await cache.contents()
            for secret in ["secret", "prompt", "reply"] {
                #expect(contents.range(of: Data(secret.utf8)) == nil, "The cache has the \(secret).")
            }
        }

        /// A delegate that refuses redirects, but whose class doesn't declare `URLSessionTaskDelegate`.
        private final class UndeclaredDelegate: NSObject, URLSessionDelegate {
            @objc(URLSession:task:willPerformHTTPRedirection:newRequest:completionHandler:)
            func urlSession(
                _ session: URLSession,
                task: URLSessionTask,
                willPerformHTTPRedirection response: HTTPURLResponse,
                newRequest request: URLRequest,
                completionHandler: @escaping @Sendable (URLRequest?) -> Void
            ) {
                completionHandler(nil)
            }
        }

        /// A delegate that forwards the messages it doesn't implement to another one.
        private final class ForwardingDelegate: NSObject, URLSessionDelegate {
            private let target = UndeclaredDelegate()

            override func responds(to selector: Selector!) -> Bool {
                super.responds(to: selector) || target.responds(to: selector)
            }

            override func forwardingTarget(for selector: Selector!) -> Any? { target }
        }

        @Test(arguments: [true, false])
        func aDelegateIsAskedWhateverItsClassDeclares(isForwarded: Bool) async throws {
            let server = try LoopbackServer(["/": .init(status: 308, headers: ["Location": "/moved"])])
            let url = try await server.start()
            defer { server.stop() }
            let delegate: any URLSessionDelegate = isForwarded ? ForwardingDelegate() : UndeclaredDelegate()
            let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)

            let error = await #expect(throws: DecisionError.self) {
                _ = try await session.send(.post, url: url.appending(path: "/"), body: Data("{}".utf8))
            }

            #expect(error?.response?.status.code == 308)
            #expect(server.requests.count == 1)
        }

        /// A delegate that sets one on each task, which refuses redirects and records the messages it gets.
        private final class DelegatingDelegate: NSObject, URLSessionTaskDelegate {
            final class TasksDelegate: NSObject, URLSessionTaskDelegate {
                let messages = LockedState<[String]>([])

                func urlSession(
                    _ session: URLSession,
                    task: URLSessionTask,
                    willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest,
                    completionHandler: @escaping @Sendable (URLRequest?) -> Void
                ) {
                    messages.withLock { $0.append("redirect") }
                    completionHandler(nil)
                }

                func urlSession(
                    _ session: URLSession,
                    task: URLSessionTask,
                    didReceive challenge: URLAuthenticationChallenge,
                    completionHandler:
                        @escaping @Sendable (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
                ) {
                    messages.withLock { $0.append("challenge") }
                    completionHandler(.performDefaultHandling, nil)
                }
            }

            let tasksDelegate = TasksDelegate()

            func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
                task.delegate = tasksDelegate
            }
        }

        @Test(arguments: [308, 401])
        func aDelegateThatTheCallerSetsOnTheTaskIsAsked(status: Int) async throws {
            let headers = ["Location": "/moved", "WWW-Authenticate": #"Basic realm="test""#]
            let server = try LoopbackServer(["/": .init(status: status, headers: headers)])
            let url = try await server.start()
            defer { server.stop() }
            let delegate = DelegatingDelegate()
            let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)

            let error = await #expect(throws: DecisionError.self) {
                _ = try await session.send(.post, url: url.appending(path: "/"), body: Data("{}".utf8))
            }

            #expect(error?.response?.status.code == status)
            #expect(delegate.tasksDelegate.messages.withLock { $0 } == [status == 308 ? "redirect" : "challenge"])
        }

        @Test(arguments: [true, false])
        func aCancelledRequestThrows(beforeItStarts: Bool) async throws {
            // Nothing accepts a connection to this address, so the request waits.
            let url = URL(string: "http://192.0.2.1/")!
            let started = LockedState(false)
            let task = Task {
                if beforeItStarts { try? await Task.sleep(for: .seconds(60)) }
                started.withLock { $0 = true }
                _ = try await URLSession.makeWithoutCache().send(.post, url: url, body: Data("{}".utf8))
            }
            if !beforeItStarts {
                #expect(try await poll { started.withLock { $0 } })
                try await Task.sleep(for: .milliseconds(100))
            }
            task.cancel()

            let error = await #expect(throws: URLError.self) { try await task.value }
            #expect(error?.code == .cancelled)
        }

        /// A delegate that cancels each task when the session creates it, and then waits.
        private final class CancellingDelegate: NSObject, URLSessionTaskDelegate {
            private let pause: TimeInterval

            init(pause: TimeInterval) { self.pause = pause }

            func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) {
                task.cancel()
                Thread.sleep(forTimeInterval: pause)
            }
        }

        /// With a pause, the message that the task has ended goes out before `send` waits for it.
        @Test(arguments: [0, 0.001, 0.02])
        func aTaskCancelledWhenItsCreatedThrows(pause: TimeInterval) async throws {
            let delegate = CancellingDelegate(pause: pause)
            let session = URLSession(configuration: .ephemeral, delegate: delegate, delegateQueue: nil)
            defer { session.invalidateAndCancel() }
            let url = URL(string: "http://192.0.2.1/")!
            let errors = LockedState<[any Error]>([])

            // The tasks aren't awaited, so a request that never ends fails the test and doesn't stop it.
            for _ in 0 ..< 20 {
                Task {
                    do { _ = try await session.send(.post, url: url, body: Data("{}".utf8)) } catch {
                        errors.withLock { $0.append(error) }
                    }
                }
            }

            #expect(try await poll { errors.withLock { $0.count } == 20 })
            for error in errors.withLock({ $0 }) {
                #expect((error as? URLError)?.code == .cancelled)
                #expect((error as? URLError)?.failingURL == url)
            }
        }

        /// A delegate that starts each task when the session creates it.
        private final class StartingDelegate: NSObject, URLSessionTaskDelegate {
            func urlSession(_ session: URLSession, didCreateTask task: URLSessionTask) { task.resume() }
        }

        @Test func aTaskStartedWhenItsCreatedThrows() async throws {
            let server = try LoopbackServer()
            let url = try await server.start()
            defer { server.stop() }
            let session = URLSession(configuration: .ephemeral, delegate: StartingDelegate(), delegateQueue: nil)
            defer { session.invalidateAndCancel() }

            let error = await #expect(throws: DecisionError.self) {
                _ = try await session.send(.post, url: url, body: Data("{}".utf8))
            }

            #expect(error?.kind == .invalidRequest)
        }

        @Test func eachRequestCancelledAtARandomMomentEnds() async throws {
            let server = try LoopbackServer()
            let url = try await server.start()
            defer { server.stop() }
            let session = URLSession(configuration: .ephemeral)
            defer { session.invalidateAndCancel() }
            let ended = LockedState(0)
            let unexpected = LockedState<[any Error]>([])

            for round in 1 ... 60 {
                for _ in 0 ..< 50 {
                    let task = Task {
                        do { _ = try await session.send(.post, url: url, body: Data("{}".utf8)) } catch {
                            if (error as? URLError)?.code != .cancelled { unexpected.withLock { $0.append(error) } }
                        }
                        ended.withLock { $0 += 1 }
                    }
                    let delay = Double.random(in: 0 ... 0.03) * Double.random(in: 0 ... 1)
                    Task {
                        try? await Task.sleep(for: .seconds(delay))
                        task.cancel()
                    }
                }
                try #require(try await poll { ended.withLock { $0 } == round * 50 })
            }

            #expect(unexpected.withLock { $0 }.isEmpty)
        }

        /// A URL session adds `no-cache` for this policy only to a request without a `Cache-Control` field.
        @Test(arguments: [(nil, "no-cache, no-store"), ("max-age=60", "max-age=60, no-store")], [true, false])
        func aRequestKeepsTheSessionsCachePolicy(field: (value: String?, sent: String), inSession: Bool) async throws {
            let server = try LoopbackServer()
            let url = try await server.start()
            defer { server.stop() }
            let configuration = URLSessionConfiguration.ephemeral
            configuration.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
            if inSession { configuration.httpAdditionalHeaders = field.value.map { ["Cache-Control": $0] } }
            let headers = inSession ? nil : field.value.map { ["Cache-Control": $0] }

            _ = try await URLSession(configuration: configuration)
                .send(.post, url: url, headers: headers ?? [:], body: Data("{}".utf8))

            let lines = try #require(server.requests.first).lowercased().components(separatedBy: "\r\n")
            #expect(lines.filter { $0.hasPrefix("cache-control:") } == ["cache-control: \(field.sent)"])
        }

        /// A gateway can read directives that the caller's session adds to each request.
        @Test(arguments: ["Cache-Control", "cache-control", "CACHE-CONTROL"], [nil, "no-cache"])
        func aRequestKeepsTheSessionsCacheControl(name: String, value: String?) async throws {
            let server = try LoopbackServer()
            let url = try await server.start()
            defer { server.stop() }
            let configuration = URLSessionConfiguration.ephemeral
            configuration.httpAdditionalHeaders = [name: "max-age=60, x-gateway=1"]

            _ = try await URLSession(configuration: configuration)
                .send(.post, url: url, headers: value.map { ["Cache-Control": $0] } ?? [:], body: Data("{}".utf8))

            // As in any URL session, the request's own value replaces the session's.
            let expected = "cache-control: \(value ?? "max-age=60, x-gateway=1"), no-store"
            let lines = try #require(server.requests.first).lowercased().components(separatedBy: "\r\n")
            #expect(lines.filter { $0.hasPrefix("cache-control:") } == [expected])
        }

        @Test(arguments: [nil, "no-cache", "No-Store"])
        func aRequestKeepsItsOwnCacheControl(value: String?) async throws {
            let server = try LoopbackServer()
            let url = try await server.start()
            defer { server.stop() }

            _ = try await URLSession(configuration: .ephemeral)
                .send(.post, url: url, headers: value.map { ["Cache-Control": $0] } ?? [:], body: Data("{}".utf8))

            let lines = try #require(server.requests.first).lowercased().components(separatedBy: "\r\n")
            let field = try #require(lines.first { $0.hasPrefix("cache-control:") })
            let directives = field.dropFirst("cache-control:".count).split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespaces) }
            #expect(directives.filter { $0 == "no-store" }.count == 1)
            if let value { #expect(directives.contains(value.lowercased())) }
        }
    #endif
}
