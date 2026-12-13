import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// Snapshot of the current frame with boxes and sign panel, as on screen.
nonisolated enum PhotoCapture {
    static let jpegQuality = 0.92

    /// JPEG of `frame` with `overlay` drawn by `OverlayRenderer`, at the frame's resolution.
    static func annotatedJPEG(of frame: Frame, overlay: OverlaySnapshot) throws -> Data {
        let output = try PixelBuffers.make(width: frame.width, height: frame.height)
        try OverlayRenderer().render(frame.pixelBuffer, into: output, overlay: overlay)

        let image = try PixelBuffers.withRegion(output, readOnly: true) { region -> CGImage in
            let info = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue
            guard let context = CGContext(data: region.base, width: region.width, height: region.height,
                                          bitsPerComponent: 8, bytesPerRow: region.bytesPerRow,
                                          space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: info),
                  let image = context.makeImage() else { throw ImageError.unreadableImage }
            return image
        }

        let data = NSMutableData()
        guard let destination = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw ImageError.unreadableImage
        }
        CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: jpegQuality] as CFDictionary)
        guard CGImageDestinationFinalize(destination) else { throw ImageError.unreadableImage }
        return data as Data
    }
}
