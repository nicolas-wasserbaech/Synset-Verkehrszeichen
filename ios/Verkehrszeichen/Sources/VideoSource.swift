import AVFoundation
import CoreVideo

enum VideoSourceError: LocalizedError {
    case noVideoTrack
    case readFailed(Error?)

    var errorDescription: String? {
        switch self {
        case .noVideoTrack: "Die Datei enthält kein Video."
        case .readFailed(let error): "Das Video ließ sich nicht lesen. \(error?.localizedDescription ?? "")"
        }
    }
}

/// Plays a video file in real time as BGRA frames, upright according to its orientation.
/// Supports pause and seeking through `control`. Lets the app be tested and demonstrated without driving.
nonisolated struct VideoSource: FrameSource {
    let url: URL
    var loops = true
    var control = PlaybackControl()

    func frames() -> AsyncThrowingStream<Frame, Error> {
        // Keep only the newest frames if the consumer is slow; real time matters more than completeness
        AsyncThrowingStream(bufferingPolicy: .bufferingNewest(2)) { continuation in
            let task = Task.detached(priority: .userInitiated) {
                do {
                    try await run { continuation.yield($0) }
                    continuation.finish()
                } catch is CancellationError {
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func run(deliver: (Frame) -> Void) async throws {
        let asset = AVURLAsset(url: url)
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw VideoSourceError.noVideoTrack
        }
        let duration = try await asset.load(.duration).seconds
        // The composition applies the track's preferred transform, so frames come out upright
        let composition = try await Self.composition(for: asset)

        let clock = ContinuousClock()
        let streamStart = clock.now
        var startPosition = 0.0

        while !Task.isCancelled {
            let reader = try AVAssetReader(asset: asset)
            reader.timeRange = CMTimeRange(start: CMTime(seconds: startPosition, preferredTimescale: 600),
                                           end: .positiveInfinity)
            let output = AVAssetReaderVideoCompositionOutput(videoTracks: [track], videoSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
            ])
            output.videoComposition = composition
            output.alwaysCopiesSampleData = false
            reader.add(output)
            guard reader.startReading() else { throw VideoSourceError.readFailed(reader.error) }

            // Pacing reference: wall-clock instant at which `referencePosition` is due
            var referenceInstant = clock.now
            var referencePosition: Double?
            var seekTarget: Double?

            while let sample = output.copyNextSampleBuffer() {
                try Task.checkCancellation()
                if let target = control.takeSeek() {
                    seekTarget = target
                    break
                }
                guard let pixelBuffer = sample.imageBuffer else { continue }
                let position = sample.presentationTimeStamp.seconds

                if let reference = referencePosition {
                    // While paused, hold the current frame
                    if control.isPaused {
                        while control.isPaused && !control.hasPendingSeek {
                            try await Task.sleep(for: .milliseconds(30))
                        }
                        if let target = control.takeSeek() {
                            seekTarget = target
                            break
                        }
                        referenceInstant = clock.now
                        referencePosition = position
                    } else {
                        // Late frames are delivered immediately
                        try await Task.sleep(until: referenceInstant + .seconds(position - reference), clock: clock)
                    }
                } else {
                    // First frame after start or seek: show at once, even when paused
                    referenceInstant = clock.now
                    referencePosition = position
                }

                deliver(Frame(pixelBuffer: pixelBuffer, time: .init(seconds: (clock.now - streamStart).seconds,
                                                                    preferredTimescale: 600)))
                control.report(position: position, duration: duration)
            }
            reader.cancelReading()
            if reader.status == .failed { throw VideoSourceError.readFailed(reader.error) }

            if let target = seekTarget {
                startPosition = min(target, max(0, duration - 0.1))
            } else if loops {
                startPosition = 0
            } else {
                return
            }
        }
    }

    private static func composition(for asset: AVAsset) async throws -> AVVideoComposition {
        if #available(iOS 26.0, *) {
            return AVVideoComposition(configuration: try await AVVideoComposition.Configuration(for: asset))
        } else {
            return try await AVVideoComposition.videoComposition(withPropertiesOf: asset)
        }
    }
}

nonisolated private extension Duration {
    var seconds: Double {
        let (s, attoseconds) = components
        return Double(s) + Double(attoseconds) / 1e18
    }
}
