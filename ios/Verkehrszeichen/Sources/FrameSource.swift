import CoreMedia
import CoreVideo

/// One video frame. Pixel buffers are immutable once delivered, hence `@unchecked Sendable`.
nonisolated struct Frame: @unchecked Sendable {
    /// 32BGRA
    let pixelBuffer: CVPixelBuffer
    /// Real-time clock of the stream, strictly increasing (also across loops and seeks)
    let time: CMTime

    var width: Int { CVPixelBufferGetWidth(pixelBuffer) }
    var height: Int { CVPixelBufferGetHeight(pixelBuffer) }
}

/// Common interface of camera and video, so recognition, display and recording exist only once.
nonisolated protocol FrameSource: Sendable {
    /// Frames in real time. Ends when the source is exhausted; stopping iteration stops the source.
    func frames() -> AsyncThrowingStream<Frame, Error>
}
