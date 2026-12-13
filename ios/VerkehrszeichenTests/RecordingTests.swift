import AVFoundation
import Foundation
import ImageIO
import Testing
@testable import Verkehrszeichen

/// Step 8 and the snapping panel: overlay drawing, movie writing, anchors.
struct RecordingTests {

    // MARK: Panel anchors

    @Test func nearestAnchorInLandscape() {
        let container = CGRect(x: 0, y: 0, width: 800, height: 400)
        let panel = CGSize(width: 200, height: 100)
        #expect(PanelAnchor.nearest(to: CGPoint(x: 420, y: 60), panel: panel, in: container, portrait: false) == .topCenter)
        #expect(PanelAnchor.nearest(to: CGPoint(x: 780, y: 390), panel: panel, in: container, portrait: false) == .bottomTrailing)
        // A throw far beyond the edge still lands on the nearest slot
        #expect(PanelAnchor.nearest(to: CGPoint(x: -500, y: 900), panel: panel, in: container, portrait: false) == .bottomLeading)
    }

    @Test func portraitHasOnlyCorners() {
        let container = CGRect(x: 0, y: 0, width: 400, height: 800)
        let panel = CGSize(width: 200, height: 100)
        let center = PanelAnchor.nearest(to: CGPoint(x: 200, y: 50), panel: panel, in: container, portrait: true)
        #expect([.topLeading, .topTrailing].contains(center))
        #expect(PanelAnchor.topCenter.effective(portrait: true) == .topLeading)
        #expect(PanelAnchor.bottomCenter.effective(portrait: false) == .bottomCenter)
    }

    // MARK: Overlay

    /// Confirmed track at a known box in the 1360x800 test image.
    static func overlay() -> OverlaySnapshot {
        let sign = SignTrackerTests.sign(x: 400, classID: 24)
        var tracker = SignTracker()
        var confirmed: [ConfirmedSign] = []
        for i in 0..<3 { confirmed += tracker.update(with: [sign], at: Double(i)) }
        return OverlaySnapshot(frameSize: CGSize(width: 1360, height: 800), tracks: tracker.tracks,
                               recent: confirmed, anchor: .topTrailing)
    }

    @Test func rendererDrawsGreenBoxAndKeepsPicture() throws {
        let frame = try PixelBuffers.make(from: try TestData.image("00607.png"))
        let output = try PixelBuffers.make(width: 1360, height: 800)
        try OverlayRenderer().render(frame, into: output, overlay: Self.overlay())

        // Box x 400...440, y 100...140: the left edge is green, the picture far away is untouched
        let edge = try Self.pixel(output, x: 400, y: 120)
        #expect(edge.g > 150 && edge.r < 120 && edge.b < 120, "edge \(edge)")
        #expect(try Self.pixel(output, x: 50, y: 750) == Self.pixel(frame, x: 50, y: 750))
        // Panel at top right darkens the picture there
        let panel = try Self.pixel(output, x: 1300, y: 60), original = try Self.pixel(frame, x: 1300, y: 60)
        #expect(Int(panel.r) + Int(panel.g) + Int(panel.b) < Int(original.r) + Int(original.g) + Int(original.b))
    }

    @Test func rendererFitsOtherSizesWithBars() throws {
        let frame = try PixelBuffers.make(from: try TestData.image("00607.png"))   // 1360x800
        let output = try PixelBuffers.make(width: 800, height: 1360)               // portrait canvas
        try OverlayRenderer().render(frame, into: output, overlay: OverlaySnapshot())
        #expect(try Self.pixel(output, x: 400, y: 20) == (0, 0, 0))                 // black bar on top
    }

    // MARK: Photo

    @Test func photoIsAnnotatedJPEG() throws {
        let image = try PixelBuffers.make(from: try TestData.image("00607.png"))
        let data = try PhotoCapture.annotatedJPEG(of: Frame(pixelBuffer: image, time: .zero), overlay: Self.overlay())
        #expect(data.starts(with: [0xFF, 0xD8]))   // JPEG magic
        let source = try #require(CGImageSourceCreateWithData(data as CFData, nil))
        let decoded = try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
        #expect(decoded.width == 1360 && decoded.height == 800)
    }

    // MARK: Movie

    @Test func writesPlayableMovie() async throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).mov")
        defer { try? FileManager.default.removeItem(at: url) }
        let image = try PixelBuffers.make(from: try TestData.image("00607.png"))
        let recorder = try DriveRecorder(url: url)
        for i in 0..<30 {
            try await recorder.append(Frame(pixelBuffer: image, time: CMTime(value: CMTimeValue(i), timescale: 30)),
                                      overlay: Self.overlay())
            try await Task.sleep(for: .milliseconds(10))
        }
        let written = try #require(try await recorder.finish())
        #expect(await recorder.frameCount >= 25)

        let asset = AVURLAsset(url: written)
        let track = try #require(try await asset.loadTracks(withMediaType: .video).first)
        let size = try await track.load(.naturalSize)
        let duration = try await asset.load(.duration).seconds
        let codec = try await track.load(.formatDescriptions).first.map { CMFormatDescriptionGetMediaSubType($0) }
        #expect(size == CGSize(width: 1360, height: 800))
        #expect(abs(duration - 1.0) < 0.1, "duration \(duration)")
        #expect(codec == kCMVideoCodecType_HEVC)
    }

    @Test func emptyRecordingLeavesNoFile() async throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).mov")
        let recorder = try DriveRecorder(url: url)
        #expect(try await recorder.finish() == nil)
        #expect(!FileManager.default.fileExists(atPath: url.path))
    }

    static func pixel(_ buffer: CVPixelBuffer, x: Int, y: Int) throws -> (r: UInt8, g: UInt8, b: UInt8) {
        try PixelBuffers.withRegion(buffer, readOnly: true) { r in
            let p = r.base + y * r.bytesPerRow + x * 4
            return (p[2], p[1], p[0])
        }
    }
}
