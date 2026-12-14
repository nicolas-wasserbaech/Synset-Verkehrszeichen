import CoreGraphics
import CoreMedia
import Foundation
import Observation

/// Recognition result for one frame.
nonisolated struct RecognitionResult: Sendable {
    let frameSize: CGSize
    /// `Frame.time` in seconds
    let time: Double
    let signs: [RecognizedSign]
}

/// Runs the models off the main actor. One frame at a time.
actor RecognitionWorker {
    private let recognizer: SignRecognizer

    init() throws {
        recognizer = try SignRecognizer(computeUnits: .cpuAndNeuralEngine)
    }

    func recognize(_ frame: Frame) throws -> RecognitionResult {
        RecognitionResult(frameSize: CGSize(width: frame.width, height: frame.height),
                          time: frame.time.seconds,
                          signs: try recognizer.recognize(in: frame.pixelBuffer))
    }
}

/// Counts events per second over a sliding one-second window.
struct RateCounter {
    private var times: [ContinuousClock.Instant] = []

    mutating func tick(at now: ContinuousClock.Instant = .now) -> Double {
        times.append(now)
        times.removeAll { now - $0 > .seconds(1) }
        return Double(times.count)
    }
}

/// Feeds frames from a source to the display, the recognizer and the tracker.
///
/// Every frame is displayed. A frame is only recognized if the recognizer is idle; otherwise it is
/// skipped so the display never lags behind.
@Observable
final class RecognitionPipeline {
    /// Tracks whose averaged class confidence is lower are not drawn. On the test images every real
    /// sign scored >= 73 %, the only box below 50 % was a false detection. Signs outside the
    /// 43 classes are mostly caught by „Sonstiges“ (`SignClass.otherID`), which is never drawn.
    static let minClassConfidence: Float = 0.5

    /// Size of the latest recognized frame, for mapping boxes
    private(set) var frameSize: CGSize?
    /// Tracks seen in the latest recognized frame, confident enough to draw
    private(set) var visibleTracks: [Track] = []
    /// Recently confirmed signs of the running source, newest first (at most 4)
    private(set) var recent: [ConfirmedSign] = []
    /// All confirmed signs of this app session, newest first; survives stopping
    private(set) var history: [ConfirmedSign] = []
    private(set) var framesPerSecond: Double = 0
    private(set) var recognitionsPerSecond: Double = 0
    private(set) var isRunning = false
    private(set) var errorMessage: String?
    private(set) var classes: [SignClass] = []

    let display = FrameDisplay()
    let recording = RecordingController()
    /// Where the sign panel sits on screen; the recording uses the same place
    @ObservationIgnored var panelAnchor = PanelAnchor.bottomLeading

    /// Latest displayed frame, for photos
    @ObservationIgnored private(set) var lastFrame: Frame?
    @ObservationIgnored private var worker: RecognitionWorker?
    @ObservationIgnored private var runTask: Task<Void, Never>?
    @ObservationIgnored private var isRecognizing = false
    @ObservationIgnored private var frameRate = RateCounter()
    @ObservationIgnored private var recognitionRate = RateCounter()
    @ObservationIgnored private var tracker = SignTracker()
    @ObservationIgnored private var recentSigns = SignHistory()
    @ObservationIgnored private var allSigns = SignHistory(capacity: 1000)

    init() {
        classes = (try? SignClass.loadAll()) ?? []
    }

    func className(for id: Int) -> String {
        classes.indices.contains(id) ? classes[id].name : "Klasse \(id)"
    }

    /// Asset catalog image of the sign.
    func imageName(for id: Int) -> String {
        classes.indices.contains(id) ? classes[id].image : ""
    }

    func clearHistory() {
        allSigns.reset()
        history = []
    }

    func start(_ source: some FrameSource) {
        stop()
        errorMessage = nil
        isRunning = true
        runTask = Task {
            do {
                if worker == nil {
                    // Loading the models takes a moment; keep it off the main actor
                    worker = try await Task.detached(priority: .userInitiated) { try RecognitionWorker() }.value
                }
                for try await frame in source.frames() {
                    handle(frame)
                }
            } catch is CancellationError {
            } catch {
                errorMessage = error.localizedDescription
            }
            isRunning = false
        }
    }

    func stop() {
        // A new source may have another frame size; finish the current recording first
        recording.stop()
        runTask?.cancel()
        runTask = nil
        isRunning = false
        frameSize = nil
        lastFrame = nil
        visibleTracks = []
        tracker.reset()
        recentSigns.reset()
        recent = []
        display.clear()
    }

    private func handle(_ frame: Frame) {
        display.show(frame)
        lastFrame = frame
        framesPerSecond = frameRate.tick()
        // Every frame is recorded, with the latest boxes, even if recognition skips it
        recording.append(frame, overlay: overlay)

        guard !isRecognizing, let worker else { return }
        isRecognizing = true
        Task {
            defer { isRecognizing = false }
            do {
                let result = try await worker.recognize(frame)
                guard isRunning else { return }
                apply(result)
                recognitionsPerSecond = recognitionRate.tick()
            } catch {
                errorMessage = error.localizedDescription
            }
        }
    }

    func takePhoto() {
        guard let lastFrame else { return }
        recording.takePhoto(of: lastFrame, overlay: overlay)
    }

    /// Current overlay, as drawn on screen.
    var overlay: OverlaySnapshot {
        OverlaySnapshot(frameSize: frameSize, tracks: visibleTracks, recent: recent, anchor: panelAnchor)
    }

    private func apply(_ result: RecognitionResult) {
        let confirmed = tracker.update(with: result.signs, at: result.time)
        if !confirmed.isEmpty {
            for sign in confirmed {
                recentSigns.add(sign)
                allSigns.add(sign)
            }
            recent = recentSigns.signs
            history = allSigns.signs
        }
        frameSize = result.frameSize
        visibleTracks = tracker.current(at: result.time).filter {
            let averaged = $0.averaged
            return averaged.confidence >= Self.minClassConfidence && averaged.classID != SignClass.otherID
        }
    }
}
