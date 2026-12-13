import AVFoundation
import CoreVideo

enum RecordingError: LocalizedError {
    case writerFailed(Error?)
    case lowStorage
    case photosDenied

    var errorDescription: String? {
        switch self {
        case .writerFailed(let error): "Die Aufnahme ist fehlgeschlagen. \(error?.localizedDescription ?? "")"
        case .lowStorage: "Zu wenig freier Speicher für eine Aufnahme."
        case .photosDenied: "Kein Zugriff auf Fotos. Die Aufnahme liegt noch in der App und wird beim nächsten Start erneut gesichert."
        }
    }
}

/// Writes frames with overlay to a HEVC movie (PLAN.md, step 8).
///
/// Size follows the first frame; later frames of another size are fitted in with black bars.
/// The file is written in fragments so a crash loses at most the last two seconds.
actor DriveRecorder {
    static let bitRate = 10_000_000
    static let fragmentInterval = CMTime(seconds: 2, preferredTimescale: 600)

    let url: URL
    private let renderer: OverlayRenderer
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var lastTime: CMTime?
    private(set) var frameCount = 0
    private(set) var droppedCount = 0

    init(url: URL) throws {
        self.url = url
        renderer = try OverlayRenderer()
    }

    func append(_ frame: Frame, overlay: OverlaySnapshot) throws {
        if writer == nil { try setUp(width: frame.width, height: frame.height, start: frame.time) }
        guard let writer, let input, let adaptor else { return }
        if writer.status == .failed { throw RecordingError.writerFailed(writer.error) }
        if let lastTime, frame.time <= lastTime { return }
        guard input.isReadyForMoreMediaData, let pool = adaptor.pixelBufferPool else {
            droppedCount += 1
            return
        }
        var output: CVPixelBuffer?
        CVPixelBufferPoolCreatePixelBuffer(kCFAllocatorDefault, pool, &output)
        guard let output else { throw ImageError.bufferCreationFailed }
        try renderer.render(frame.pixelBuffer, into: output, overlay: overlay)
        if adaptor.append(output, withPresentationTime: frame.time) {
            frameCount += 1
            lastTime = frame.time
        } else if writer.status == .failed {
            throw RecordingError.writerFailed(writer.error)
        }
    }

    /// Finishes the file. `nil` if no frame was written.
    func finish() async throws -> URL? {
        guard let writer, let input, frameCount > 0 else {
            writer?.cancelWriting()
            try? FileManager.default.removeItem(at: url)
            return nil
        }
        input.markAsFinished()
        await writer.finishWriting()
        guard writer.status == .completed else { throw RecordingError.writerFailed(writer.error) }
        return url
    }

    private func setUp(width: Int, height: Int, start: CMTime) throws {
        // HEVC needs even dimensions
        let w = width & ~1, h = height & ~1
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        writer.movieFragmentInterval = Self.fragmentInterval
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: w,
            AVVideoHeightKey: h,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: Self.bitRate,
                AVVideoExpectedSourceFrameRateKey: 30,
            ],
        ])
        input.expectsMediaDataInRealTime = true
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            kCVPixelBufferWidthKey as String: w,
            kCVPixelBufferHeightKey as String: h,
            kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
        ])
        guard writer.canAdd(input) else { throw RecordingError.writerFailed(writer.error) }
        writer.add(input)
        guard writer.startWriting() else { throw RecordingError.writerFailed(writer.error) }
        writer.startSession(atSourceTime: start)
        self.writer = writer
        self.input = input
        self.adaptor = adaptor
    }
}
