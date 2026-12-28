import Foundation

#if canImport(Glibc)
    import Glibc
#elseif canImport(Darwin)
    import Darwin
#endif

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

    private let listener: Int32
    private let port: UInt16
    private let answer: @Sendable (_ path: String) -> Answer
    private let received = LockedState<[String]>([])
    private let isStopped = LockedState(false)

    /// Starts a server that answers a request with the result of `answer` for its path.
    init(_ answer: @escaping @Sendable (_ path: String) -> Answer = { _ in Answer() }) throws {
        self.answer = answer
        let listener = Self.makeSocket()
        let isBound = Self.withAddress(port: 0) { bind(listener, $0, $1) } == 0
        guard isBound, listen(listener, 16) == 0 else {
            close(listener)
            throw POSIXError(.EADDRNOTAVAIL)
        }
        var address = sockaddr_in()
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let isNamed = withUnsafeMutablePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(listener, $0, &length) }
        }
        guard isNamed == 0 else {
            close(listener)
            throw POSIXError(.EADDRNOTAVAIL)
        }
        port = UInt16(bigEndian: address.sin_port)
        self.listener = listener
        Thread { [self] in serve() }.start()
    }

    /// The server's base URL, such as `http://127.0.0.1:52011`.
    var url: URL { URL(string: "http://127.0.0.1:\(port)")! }

    /// The text of each request that the server read, in order.
    var requests: [String] { received.withLock { $0 } }

    func stop() {
        isStopped.withLock { $0 = true }
        // A connection ends the `accept` that the server's thread waits in.
        let connection = Self.makeSocket()
        _ = Self.withAddress(port: port) { connect(connection, $0, $1) }
        close(connection)
    }

    private static func makeSocket() -> Int32 {
        #if canImport(Glibc)
            socket(AF_INET, Int32(SOCK_STREAM.rawValue), 0)
        #else
            socket(AF_INET, SOCK_STREAM, 0)
        #endif
    }

    /// Calls `body` with the address of `port` on the loopback interface.
    private static func withAddress(
        port: UInt16,
        _ body: (UnsafePointer<sockaddr>, socklen_t) -> Int32
    ) -> Int32 {
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        address.sin_port = port.bigEndian
        return withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                body($0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
    }

    private func serve() {
        // Only this thread closes the socket: once it's closed, another server can get its number.
        defer { close(listener) }
        while true {
            let connection = accept(listener, nil, nil)
            guard connection >= 0 else { return }
            defer { close(connection) }
            if isStopped.withLock({ $0 }) { return }
            guard let request = Self.readRequest(from: connection) else { continue }
            received.withLock { $0.append(request) }
            respond(to: request, on: connection)
        }
    }

    /// Reads the headers and the whole body,
    /// or returns `nil` if the connection ends before the request does.
    private static func readRequest(from connection: Int32) -> String? {
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 65_536)
        while true {
            if let end = data.range(of: Data("\r\n\r\n".utf8)) {
                let head = String(decoding: data[..<end.lowerBound], as: UTF8.self)
                let length = head.lowercased().components(separatedBy: "\r\n")
                    .first { $0.hasPrefix("content-length:") }
                    .flatMap { Int($0.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)) }
                if data.count - end.upperBound >= length ?? 0 { return String(decoding: data, as: UTF8.self) }
            }
            let count = recv(connection, &buffer, buffer.count, 0)
            guard count > 0 else { return nil }
            data.append(contentsOf: buffer[..<count])
        }
    }

    private func respond(to request: String, on connection: Int32) {
        let requestLine = request.prefix { $0 != "\r\n" }.split(separator: " ")
        let answer = answer(requestLine.count > 1 ? String(requestLine[1]) : "")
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
        let bytes = Array((head + "\r\n" + body).utf8)
        // Without a signal that ends the process if the client has closed the connection.
        #if canImport(Glibc)
            _ = send(connection, bytes, bytes.count, Int32(MSG_NOSIGNAL))
        #else
            var isOn: Int32 = 1
            setsockopt(connection, SOL_SOCKET, SO_NOSIGPIPE, &isOn, socklen_t(MemoryLayout<Int32>.size))
            _ = send(connection, bytes, bytes.count, 0)
        #endif
    }
}
