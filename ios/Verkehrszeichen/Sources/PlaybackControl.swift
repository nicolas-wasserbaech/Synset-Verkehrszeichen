import CoreMedia
import os

/// Thread-safe remote control between the UI and a running `VideoSource`.
nonisolated final class PlaybackControl: Sendable {
    struct Progress: Sendable {
        /// Seconds into the video
        let position: Double
        let duration: Double
    }

    private struct State {
        var pendingSeek: Double?
        var isPaused = false
    }

    private let state = OSAllocatedUnfairLock(initialState: State())
    /// Playback position, reported by the source for every frame.
    let progress: AsyncStream<Progress>
    private let progressContinuation: AsyncStream<Progress>.Continuation

    init() {
        (progress, progressContinuation) = AsyncStream.makeStream(bufferingPolicy: .bufferingNewest(1))
    }

    deinit {
        progressContinuation.finish()
    }

    // MARK: Called by the UI

    /// Jumps to `seconds`; only the latest request counts.
    func seek(to seconds: Double) {
        state.withLock { $0.pendingSeek = max(0, seconds) }
    }

    func setPaused(_ paused: Bool) {
        state.withLock { $0.isPaused = paused }
    }

    // MARK: Called by the source

    var isPaused: Bool { state.withLock { $0.isPaused } }
    var hasPendingSeek: Bool { state.withLock { $0.pendingSeek != nil } }

    func takeSeek() -> Double? {
        state.withLock { s in
            defer { s.pendingSeek = nil }
            return s.pendingSeek
        }
    }

    func report(position: Double, duration: Double) {
        progressContinuation.yield(Progress(position: position, duration: duration))
    }
}
