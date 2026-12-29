// Adapted from AnyLanguageModel (https://github.com/huggingface/AnyLanguageModel).
// Copyright AnyLanguageModel contributors. Licensed under the Apache License, Version 2.0.

import Foundation
import HTTPTypes
import HTTPTypesFoundation
import Synchronization

#if canImport(FoundationNetworking)
    import FoundationNetworking
#endif

enum HTTP {
    enum Method: String {
        case get = "GET"
        case post = "POST"
    }

    /// Returns data with the credentials in request headers replaced.
    ///
    /// The credentials are the values of the headers in
    /// ``DecisionError/credentialHeaders``,
    /// and the token after the scheme in a value such as `Bearer token`.
    static func redactingCredentials(in data: Data, requestHeaders: [String: String]) -> Data {
        let names = Set(DecisionError.credentialHeaders.map(\.canonicalName))
        var secrets: Set<String> = []
        for (name, value) in requestHeaders where names.contains(name.lowercased()) {
            secrets.insert(value)
            if let space = value.firstIndex(of: " ") {
                secrets.insert(String(value[value.index(after: space)...]).trimmingCharacters(in: .whitespaces))
            }
        }
        // Replace longer values first, so a token inside a full header value doesn't split it.
        let replacement = Data(DecisionError.redactedValue.utf8)
        var data = data
        for secret in secrets.sorted(by: { $0.utf8.count > $1.utf8.count }) where !secret.isEmpty {
            let bytes = Data(secret.utf8)
            var start = data.startIndex
            while let range = data.range(of: bytes, in: start ..< data.endIndex) {
                data.replaceSubrange(range, with: replacement)
                start = range.lowerBound + replacement.count
            }
        }
        return data
    }
}

#if canImport(FoundationNetworking)
    /// Serializes Linux URLSession operations to mitigate a FoundationNetworking race.
    ///
    /// On Linux, `FoundationNetworking` routes `URLSession` through a shared
    /// `_MultiHandle`, which can crash under concurrent access
    /// (`URLSession._MultiHandle.endOperation(for:)`).
    /// Requests hold this gate for the full request and response cycle,
    /// which serializes them on Linux.
    ///
    /// See: https://github.com/swiftlang/swift-corelibs-foundation/issues/4791
    actor LinuxURLSessionRequestGate {
        private struct Waiter {
            let id: UUID
            let continuation: CheckedContinuation<Void, Error>
        }

        static let shared = LinuxURLSessionRequestGate()

        private var isLocked = false
        private var waiters: [Waiter] = []

        func acquire() async throws {
            if Task.isCancelled {
                throw CancellationError()
            }

            if !isLocked {
                isLocked = true
                return
            }

            let waiterID = UUID()
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    waiters.append(Waiter(id: waiterID, continuation: continuation))
                }
            } onCancel: {
                Task {
                    await self.cancelWaiter(id: waiterID)
                }
            }
        }

        func release() {
            if waiters.isEmpty {
                isLocked = false
                return
            }

            let waiter = waiters.removeFirst()
            waiter.continuation.resume()
        }

        private func cancelWaiter(id: UUID) {
            guard let index = waiters.firstIndex(where: { $0.id == id }) else {
                return
            }

            let waiter = waiters.remove(at: index)
            waiter.continuation.resume(throwing: CancellationError())
        }
    }

    func withLinuxRequestLock<T>(
        _ operation: () async throws -> T
    ) async throws -> T {
        let gate = LinuxURLSessionRequestGate.shared
        try await gate.acquire()
        do {
            let result = try await operation()
            await gate.release()
            return result
        } catch {
            await gate.release()
            throw error
        }
    }
#endif

extension URLSession {
    /// Returns a session with the default configuration, but without a URL cache.
    ///
    /// `URLSessionConfiguration.default` has `URLCache.shared`,
    /// which can keep requests and responses in files, without encryption.
    ///
    /// The default arguments of the remote backends use this method,
    /// so it is `@usableFromInline`.
    @usableFromInline
    static func makeWithoutCache() -> URLSession {
        let configuration = URLSessionConfiguration.default
        configuration.urlCache = nil
        return URLSession(configuration: configuration)
    }

    /// Sends a request and returns the body and response.
    ///
    /// No URL cache stores the request or its response, whatever the session's configuration says:
    /// the request has the `no-store` directive in its `Cache-Control` header,
    /// and the task's delegate refuses to have the response stored.
    ///
    /// The session follows a redirect only to the same scheme, host, and port,
    /// and keeps the `Authorization` header when it does.
    /// A redirect to another origin throws a ``DecisionError`` with the redirect response,
    /// and nothing is sent to that origin,
    /// whatever the session's own delegate would decide.
    ///
    /// On Linux, each request is sent by a session of its own, made with this session's configuration.
    /// This session's delegate is asked about redirects and credentials there, on its own queue,
    /// but it receives no other message, and invalidating this session doesn't cancel the request.
    ///
    /// For a status code outside 200 to 299,
    /// the values of credential headers in `headers`, such as `Authorization`,
    /// are replaced in the error's body,
    /// and the values of credential headers in the error's response are replaced.
    /// Other response headers are kept as they are.
    ///
    /// A request that fails on the way, or that is cancelled,
    /// throws the URL session's own `URLError`.
    ///
    /// - Throws: A ``DecisionError`` with the response and body
    ///   for a status code outside 200 to 299,
    ///   as ``DecisionError/init(response:body:)`` describes,
    ///   ``DecisionError/invalidResponse(_:)`` for a non-HTTP response
    ///   or a status code outside 0 to 999,
    ///   or `URLError` if the request fails on the way or is cancelled.
    func send(
        _ method: HTTP.Method,
        url: URL,
        headers: [String: String] = [:],
        body: Data? = nil
    ) async throws -> (Data, HTTPURLResponse) {
        var request = URLRequest(url: url)
        request.httpMethod = method.rawValue
        request.addValue("application/json", forHTTPHeaderField: "Accept")

        for (key, value) in headers {
            request.addValue(value, forHTTPHeaderField: key)
        }

        if let body {
            request.httpBody = body
            request.addValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        request.forbidStoring(in: self)

        #if canImport(FoundationNetworking)
            // FoundationNetworking doesn't ask a task's own delegate about a redirect,
            // so each request has a session of its own, with the delegate that refuses one.
            let configuration = self.configuration.copy() as! URLSessionConfiguration
            configuration.urlCache = nil
            let delegate = TaskDelegate(callersDelegate: self.delegate)
            let session = URLSession(
                configuration: configuration,
                delegate: delegate,
                delegateQueue: self.delegateQueue
            )
            defer { session.finishTasksAndInvalidate() }
            let (data, response) = try await withLinuxRequestLock {
                do {
                    return try await session.data(for: request)
                } catch {
                    guard let response = delegate.unansweredChallenge.withLock({ $0 }) else { throw error }
                    return (Data(), response)
                }
            }
        #else
            let (data, response) = try await dataWithoutStoring(for: request)
        #endif

        guard let httpResponse = response as? HTTPURLResponse else {
            throw DecisionError.invalidResponse("The response is not an HTTP response.")
        }

        guard (200 ..< 300).contains(httpResponse.statusCode) else {
            // A server can echo a credential, for example in an "invalid API key" message.
            let body = HTTP.redactingCredentials(in: data, requestHeaders: headers)
            // `HTTPResponse` can't hold a status code outside 0 to 999.
            guard let response = httpResponse.httpResponse else {
                throw DecisionError(
                    kind: .invalidResponse,
                    message: "Invalid response: The status code \(httpResponse.statusCode) is outside 0 to 999.",
                    body: body
                )
            }
            throw DecisionError(response: response, body: body)
        }

        return (data, httpResponse)
    }
}

extension URLRequest {
    /// Tells every cache, the session's own included, to store neither this request nor its response.
    ///
    /// The task's delegate can't do this alone:
    /// a URL session doesn't ask it about a 301 or 308 redirect before it stores one.
    ///
    /// A request's own field replaces the one that `session` adds to every request,
    /// so the session's directives are copied to a request that has none.
    /// A session also adds `no-cache` for one of its cache policies, only to a request without the field.
    fileprivate mutating func forbidStoring(in session: URLSession) {
        let name = "Cache-Control"
        let added = session.configuration.httpAdditionalHeaders?.first {
            ($0.key as? String)?.caseInsensitiveCompare(name) == .orderedSame
        }
        let policy = session.configuration.requestCachePolicy
        let implied = policy == .reloadIgnoringLocalAndRemoteCacheData ? "no-cache" : ""
        let present = (value(forHTTPHeaderField: name) ?? added?.value as? String ?? implied)
            .split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        let directives = present.filter { $0.lowercased() != "no-store" } + ["no-store"]
        setValue(directives.joined(separator: ", "), forHTTPHeaderField: name)
    }
}

/// Whether two URLs have the same scheme, host, and port,
/// so that a request for one can be sent to the other.
func haveSameOrigin(_ first: URL, _ second: URL) -> Bool {
    func origin(_ url: URL) -> (scheme: String?, host: String?, port: Int?) {
        let scheme = url.scheme?.lowercased()
        let defaultPort: Int? =
            switch scheme {
            case "http": 80
            case "https": 443
            default: nil
            }
        return (scheme, url.host?.lowercased(), url.port ?? defaultPort)
    }
    let a = origin(first)
    let b = origin(second)
    return a.scheme != nil && a.host != nil && a.scheme == b.scheme && a.host == b.host && a.port == b.port
}

#if !canImport(FoundationNetworking)
    extension URLError {
        /// Returns the error that a URL session gives for a cancelled request.
        fileprivate static func cancelled(_ url: URL?) -> URLError {
            var userInfo: [String: Any] = [:]
            userInfo[NSURLErrorFailingURLErrorKey] = url
            userInfo[NSURLErrorFailingURLStringErrorKey] = url?.absoluteString
            return URLError(.cancelled, userInfo: userInfo)
        }
    }

    extension DecisionError {
        /// The error for a task that the session's delegate started too early.
        fileprivate static let startedTask = DecisionError(
            kind: .invalidRequest,
            message: "Invalid request: The session's delegate must not start a task in `urlSession(_:didCreateTask:)`."
        )
    }

    extension URLSession {
        /// Sends a request as `data(for:)` does, but stores no response in a URL cache.
        ///
        /// `data(for:delegate:)` doesn't ask a delegate before it stores a response,
        /// and a request's `no-store` directive isn't enough:
        /// a `URLProtocol` of the session can answer with the policy `.allowed`,
        /// and then the session stores the response whatever the request says.
        fileprivate func dataWithoutStoring(for request: URLRequest) async throws -> (Data, URLResponse) {
            let task = dataTask(with: request)
            // The session's delegate can start or cancel a task when the session creates it.
            // A URL session raises an exception when a task that has started gets a delegate.
            let state = task.state
            guard state == .suspended else {
                let error = task.error
                task.cancel()
                throw error ?? (state == .canceling ? URLError.cancelled(request.url) : DecisionError.startedTask)
            }
            let delegate = TaskDelegate(callersDelegate: self.delegate, tasksDelegate: task.delegate)
            task.delegate = delegate
            return try await withTaskCancellationHandler {
                try await delegate.answer(to: task)
            } onCancel: {
                task.cancel()
            }
        }
    }
#endif

/// Follows a redirect only to the origin of the request that the task started with.
///
/// The caller's delegate decides about such a redirect if it implements the method,
/// as this delegate receives the message in its place,
/// but it can't send the request to another origin either.
/// A URL session asks a delegate that responds to that message, whatever protocol its class declares,
/// so this one does the same on Apple platforms.
/// It asks a delegate that the session's delegate set on the task first.
///
/// On Apple platforms, it also collects the task's response, and keeps it out of URL caches.
/// The session's delegate still receives the messages that this one doesn't implement there,
/// such as a request for credentials.
private final class TaskDelegate: NSObject, URLSessionDataDelegate {
    /// The delegate of the session that the caller passed.
    private let callersDelegate: (any URLSessionDelegate)?

    #if canImport(FoundationNetworking)
        /// The error response of a challenge that this delegate cancelled because nothing could answer it.
        let unansweredChallenge = Mutex<URLResponse?>(nil)

        init(callersDelegate: (any URLSessionDelegate)?) { self.callersDelegate = callersDelegate }
    #else
        /// The delegate that the session's delegate set on the task when the task was created, if any.
        ///
        /// This delegate takes its place, so it passes on the messages that it doesn't implement.
        private let tasksDelegate: (any URLSessionTaskDelegate)?

        init(callersDelegate: (any URLSessionDelegate)?, tasksDelegate: (any URLSessionTaskDelegate)?) {
            self.callersDelegate = callersDelegate
            self.tasksDelegate = tasksDelegate
        }

        /// Starts a task that has this delegate, and waits for its answer.
        func answer(to task: URLSessionDataTask) async throws -> (Data, URLResponse) {
            try await withCheckedThrowingContinuation { continuation in
                let answer = state.withLock { state in
                    if state.answer == nil { state.continuation = continuation }
                    return state.answer
                }
                if let answer {
                    continuation.resume(with: answer)
                } else if task.state == .canceling || task.state == .completed {
                    // The session's delegate can cancel a task when the session creates it,
                    // and the message that the task has ended can then go out
                    // before the task has this delegate.
                    finish(with: .failure(task.error ?? URLError.cancelled(task.originalRequest?.url)))
                } else {
                    task.resume()
                }
            }
        }

        /// Keeps the first answer, and gives it to the caller if the caller waits already.
        private func finish(with answer: Answer) {
            let continuation = state.withLock { state -> Continuation? in
                guard state.answer == nil else { return nil }
                state.answer = answer
                defer { state.continuation = nil }
                return state.continuation
            }
            continuation?.resume(with: answer)
        }

        override func responds(to selector: Selector!) -> Bool {
            super.responds(to: selector) || tasksDelegate?.responds(to: selector) == true
        }

        override func forwardingTarget(for selector: Selector!) -> Any? { tasksDelegate }

        private typealias Answer = Result<(Data, URLResponse), any Error>
        private typealias Continuation = CheckedContinuation<(Data, URLResponse), any Error>

        private struct State {
            var data = Data()
            /// The task's answer, which can arrive before the caller waits for it.
            var answer: Answer?
            var continuation: Continuation?
        }

        private let state = Mutex(State())

        func urlSession(
            _ session: URLSession,
            dataTask: URLSessionDataTask,
            didReceive response: URLResponse,
            completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void
        ) {
            completionHandler(.allow)
        }

        func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
            state.withLock { $0.data.append(data) }
        }

        func urlSession(
            _ session: URLSession,
            dataTask: URLSessionDataTask,
            willCacheResponse proposedResponse: CachedURLResponse,
            completionHandler: @escaping @Sendable (CachedURLResponse?) -> Void
        ) {
            completionHandler(nil)
        }

        func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
            if let response = task.response, error == nil {
                finish(with: .success((state.withLock { $0.data }, response)))
            } else {
                finish(with: .failure(error ?? URLError(.badServerResponse)))
            }
        }
    #endif

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        guard let original = task.originalRequest?.url, let target = request.url,
            haveSameOrigin(original, target)
        else {
            // The redirect response becomes the task's response.
            completionHandler(nil)
            return
        }
        // On Apple platforms, a URL session removes this header from a redirected request.
        var request = request
        if request.value(forHTTPHeaderField: "Authorization") == nil {
            request.setValue(
                task.originalRequest?.value(forHTTPHeaderField: "Authorization"),
                forHTTPHeaderField: "Authorization"
            )
        }
        let finish: @Sendable (URLRequest?) -> Void = { request in
            guard var request, let target = request.url, haveSameOrigin(original, target) else {
                completionHandler(nil)
                return
            }
            // The caller's delegate can return a request of its own, without this one's headers.
            request.forbidStoring(in: session)
            completionHandler(request)
        }
        #if canImport(FoundationNetworking)
            guard let callersDelegate = callersDelegate as? any URLSessionTaskDelegate else {
                return finish(request)
            }
            callersDelegate.urlSession(
                session,
                task: task,
                willPerformHTTPRedirection: response,
                newRequest: request,
                completionHandler: finish
            )
        #else
            let delegates: [(any URLSessionDelegate)?] = [tasksDelegate, callersDelegate]
            let decisions = delegates.lazy.compactMap { delegate in
                (delegate as AnyObject?)?.urlSession(
                    _:
                    task:
                    willPerformHTTPRedirection:
                    newRequest:
                    completionHandler:
                )
            }
            guard let decide = decisions.first else { return finish(request) }
            decide(session, task, response, request, finish)
        #endif
    }

    #if canImport(FoundationNetworking)
        /// Passes a request for credentials to the caller's delegate,
        /// which isn't the delegate of the session that sends the request on Linux.
        func urlSession(
            _ session: URLSession,
            task: URLSessionTask,
            didReceive challenge: URLAuthenticationChallenge,
            completionHandler:
                @escaping @Sendable (URLSession.AuthChallengeDisposition, URLCredential?) -> Void
        ) {
            let answer: @Sendable (URLSession.AuthChallengeDisposition, URLCredential?) -> Void = {
                #if compiler(<6.3)
                    // Before Swift 6.3, the default handling of a challenge without a proposed credential
                    // does nothing, so the request never ends.
                    if $0 == .performDefaultHandling, challenge.proposedCredential == nil {
                        self.unansweredChallenge.withLock { $0 = challenge.failureResponse }
                        return completionHandler(.cancelAuthenticationChallenge, nil)
                    }
                #endif
                completionHandler($0, $1)
            }
            guard let callersDelegate = callersDelegate as? any URLSessionTaskDelegate else {
                return answer(.performDefaultHandling, nil)
            }
            callersDelegate.urlSession(session, task: task, didReceive: challenge, completionHandler: answer)
        }
    #endif
}
