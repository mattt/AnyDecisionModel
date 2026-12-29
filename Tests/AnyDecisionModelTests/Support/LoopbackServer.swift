#if canImport(Network)
    import Foundation
    import Network

    /// A local HTTP server for tests that need the URL loading system's own HTTP code.
    ///
    /// The server listens on a free port of the loopback interface,
    /// reads one request on each connection, answers it, and closes the connection.
    final class LoopbackServer: Sendable {
        /// What the server sends back.
        struct Answer: Sendable {
            var status = 200
            var headers: [String: String] = [:]
            var body = "{}"
            /// Whether the answer is an event stream, sent in chunks.
            var isStream = false
        }

        private let listener: NWListener
        private let queue = DispatchQueue(label: "LoopbackServer")
        private let answers: [String: Answer]
        private let received = LockedState<[String]>([])

        /// Creates a server that answers a request for a path in `answers` with its value,
        /// and a request for any other path with `{}`.
        init(_ answers: [String: Answer] = [:]) throws {
            self.answers = answers
            let parameters = NWParameters.tcp
            parameters.requiredLocalEndpoint = NWEndpoint.hostPort(host: .ipv4(.loopback), port: .any)
            listener = try NWListener(using: parameters)
        }

        /// The text of each request that the server read, in order.
        var requests: [String] { received.withLock { $0 } }

        /// Starts the server and returns its base URL, such as `http://127.0.0.1:52011`.
        func start() async throws -> URL {
            listener.newConnectionHandler = { [weak self] connection in
                guard let self else { return }
                connection.start(queue: self.queue)
                self.read(connection, buffer: Data())
            }
            let (states, continuation) = AsyncStream.makeStream(of: NWListener.State.self)
            listener.stateUpdateHandler = { continuation.yield($0) }
            listener.start(queue: queue)
            for await state in states {
                switch state {
                case .ready:
                    return URL(string: "http://127.0.0.1:\(listener.port!.rawValue)")!
                case .failed(let error), .waiting(let error):
                    throw error
                default:
                    continue
                }
            }
            throw CancellationError()
        }

        func stop() {
            listener.cancel()
        }

        /// Reads until the buffer has the headers and the whole body, then answers.
        private func read(_ connection: NWConnection, buffer: Data) {
            connection.receive(minimumIncompleteLength: 1, maximumLength: 65_536) {
                [weak self] data, _, isComplete, error in
                guard let self else { return }
                let buffer = buffer + (data ?? Data())
                if let request = Self.wholeRequest(in: buffer) {
                    self.received.withLock { $0.append(request) }
                    self.respond(to: request, on: connection)
                } else if isComplete || error != nil {
                    connection.cancel()
                } else {
                    self.read(connection, buffer: buffer)
                }
            }
        }

        /// Returns the request in `buffer`, or `nil` if the buffer doesn't have all of it yet.
        private static func wholeRequest(in buffer: Data) -> String? {
            guard let end = buffer.range(of: Data("\r\n\r\n".utf8)) else { return nil }
            let head = String(decoding: buffer[..<end.lowerBound], as: UTF8.self)
            let length = head.lowercased().components(separatedBy: "\r\n")
                .first { $0.hasPrefix("content-length:") }
                .flatMap { Int($0.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)) }
            guard buffer.count - end.upperBound >= length ?? 0 else { return nil }
            return String(decoding: buffer, as: UTF8.self)
        }

        private func respond(to request: String, on connection: NWConnection) {
            let requestLine = request.prefix { $0 != "\r\n" }.split(separator: " ")
            let path = requestLine.count > 1 ? String(requestLine[1]) : ""
            let answer = answers[path] ?? Answer()
            var body = answer.body
            var head = "HTTP/1.1 \(answer.status) Status\r\nConnection: close\r\n"
            if answer.isStream {
                head += "Content-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n"
                let chunks = ["data: \(body)\n\n", "data: [DONE]\n\n", ""]
                body = chunks.map { "\(String($0.utf8.count, radix: 16))\r\n\($0)\r\n" }.joined()
            } else {
                head += "Content-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\n"
            }
            for (name, value) in answer.headers { head += "\(name): \(value)\r\n" }
            connection.send(
                content: Data((head + "\r\n" + body).utf8),
                completion: .contentProcessed { _ in connection.cancel() }
            )
        }
    }
#endif
