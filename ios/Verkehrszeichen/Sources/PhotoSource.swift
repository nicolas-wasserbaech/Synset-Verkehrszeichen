import CoreGraphics
import CoreMedia
import Foundation
import ImageIO

enum PhotoSourceError: LocalizedError {
    case unreadable

    var errorDescription: String? { "Das Foto ließ sich nicht lesen." }
}

/// A single photo as a frame source: delivers the image once and stays open until stopped.
nonisolated struct PhotoSource: FrameSource {
    /// Long side limit; larger photos are scaled down like a 1080p video frame.
    static let maxPixelSize = 1920

    let data: Data

    func frames() -> AsyncThrowingStream<Frame, Error> {
        AsyncThrowingStream { continuation in
            let task = Task.detached(priority: .userInitiated) {
                do {
                    let buffer = try PixelBuffers.make(from: try Self.uprightImage(from: data),
                                                       colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
                    continuation.yield(Frame(pixelBuffer: buffer, time: .zero))
                    // Keep the stream open so the photo stays on screen
                    while !Task.isCancelled { try await Task.sleep(for: .seconds(3600)) }
                } catch is CancellationError {
                } catch {
                    continuation.finish(throwing: error)
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    /// Decodes with EXIF orientation applied and the long side limited to `maxPixelSize`.
    static func uprightImage(from data: Data) throws -> CGImage {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
        ]
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
            throw PhotoSourceError.unreadable
        }
        return image
    }
}
