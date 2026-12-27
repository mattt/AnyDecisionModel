/// The number of times that ``poll(until:)`` checks its condition before it stops waiting.
///
/// The limit is a number of checks and not a time.
/// When other tests block every thread of the concurrency thread pool,
/// a test that waits is stopped together with the work that it waits for,
/// so a time limit can pass before that work has a chance to run.
/// With 5 milliseconds between checks, the wait is at least 10 seconds.
let maximumPollChecks = 2_000

/// Waits until a condition is true, and returns whether it became true.
func poll(until condition: () async -> Bool) async throws -> Bool {
    for _ in 0 ..< maximumPollChecks {
        if await condition() { return true }
        try await Task.sleep(for: .milliseconds(5))
    }
    return await condition()
}

/// An error that stops a test when a canceled task does not end.
struct CanceledTaskStillRunning: Error {}

extension Task where Failure == any Error {
    /// Cancels this task and returns its value or throws its error.
    ///
    /// If the task ignores the cancellation,
    /// this method throws ``CanceledTaskStillRunning`` and does not wait for the task to end.
    func valueAfterCancellation() async throws -> Success {
        let ended = LockedState(false)
        Task<Void, Never> {
            _ = await result
            ended.withLock { $0 = true }
        }
        cancel()
        guard try await poll(until: { ended.withLock { $0 } }) else {
            throw CanceledTaskStillRunning()
        }
        return try await value
    }
}
