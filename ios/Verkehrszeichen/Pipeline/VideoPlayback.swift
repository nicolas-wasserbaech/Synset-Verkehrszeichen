import Foundation
import Observation

/// UI state of a playing video: position, pause, seeking. Forwards commands to `PlaybackControl`.
@Observable
final class VideoPlayback {
    static let jumpSeconds = 5.0

    private(set) var position = 0.0
    private(set) var duration = 0.0
    private(set) var isPaused = false
    /// While dragging the slider, progress reports must not move it.
    var isScrubbing = false

    let control = PlaybackControl()
    @ObservationIgnored private var progressTask: Task<Void, Never>?

    init() {
        let progress = control.progress
        progressTask = Task { [weak self] in
            for await p in progress {
                guard let self else { return }
                duration = p.duration
                if !isScrubbing { position = p.position }
            }
        }
    }

    deinit {
        progressTask?.cancel()
    }

    func togglePause() {
        isPaused.toggle()
        control.setPaused(isPaused)
    }

    func jump(by seconds: Double) {
        seek(to: min(max(0, position + seconds), duration))
    }

    func seek(to seconds: Double) {
        position = seconds
        control.seek(to: seconds)
    }
}
