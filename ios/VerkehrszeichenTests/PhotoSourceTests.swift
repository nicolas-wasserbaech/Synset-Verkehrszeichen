import CoreGraphics
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers
@testable import Verkehrszeichen

/// Photos from the library: EXIF orientation applied, one frame delivered.
struct PhotoSourceTests {

    @Test func appliesExifOrientation() throws {
        // Orientation 6: stored landscape, displayed rotated 90° clockwise
        let image = try PhotoSource.uprightImage(from: try Self.jpeg(orientation: 6))
        #expect(image.width == 800 && image.height == 1360)
    }

    @Test func deliversOneFrameAndRecognizesSign() async throws {
        var frames: [Frame] = []
        for try await frame in PhotoSource(data: try Self.jpeg(orientation: 1)).frames() {
            frames.append(frame)
            break   // the stream stays open until stopped
        }
        let frame = try #require(frames.first)
        #expect(frame.width == 1360 && frame.height == 800)
        let signs = try SignRecognizer().recognize(in: frame.pixelBuffer)
        #expect(signs.map(\.classID) == [24])
    }

    /// Test image 00607.png as JPEG with the given EXIF orientation.
    static func jpeg(orientation: Int) throws -> Data {
        let data = NSMutableData()
        let destination = try #require(CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, try TestData.image("00607.png"), [
            kCGImagePropertyOrientation: orientation,
            kCGImageDestinationLossyCompressionQuality: 0.95,
        ] as CFDictionary)
        #expect(CGImageDestinationFinalize(destination))
        return data as Data
    }
}
