import AVFoundation
import Foundation
import Testing
@testable import Verkehrszeichen

/// Video mode: real-time pacing, looping, and recognition on decoded frames.
struct VideoSourceTests {

    /// 15 frames at 30 fps (0.5 s) of test image 00607.png, which contains one sign (class 24).
    nonisolated static let frameCount = 15

    @Test func playsInRealTime() async throws {
        let url = try await Self.makeVideo()
        defer { try? FileManager.default.removeItem(at: url) }

        let start = ContinuousClock.now
        var frames: [Frame] = []
        for try await frame in VideoSource(url: url, loops: false).frames() {
            frames.append(frame)
        }
        let elapsed = ContinuousClock.now - start

        #expect(frames.count == Self.frameCount)
        #expect(frames.allSatisfy { $0.width == 1360 && $0.height == 800 })
        #expect(frames.allSatisfy { CVPixelBufferGetPixelFormatType($0.pixelBuffer) == kCVPixelFormatType_32BGRA })
        #expect(zip(frames, frames.dropFirst()).allSatisfy { $0.time < $1.time })
        // 14 frame intervals = 0.467 s; must not run faster than real time
        #expect(elapsed >= .milliseconds(440), "Played too fast: \(elapsed)")
        #expect(elapsed < .seconds(3), "Played too slow: \(elapsed)")
    }

    @Test func loopsWithIncreasingTimes() async throws {
        let url = try await Self.makeVideo()
        defer { try? FileManager.default.removeItem(at: url) }

        var times: [CMTime] = []
        for try await frame in VideoSource(url: url, loops: true).frames() {
            times.append(frame.time)
            if times.count == Self.frameCount + 5 { break }
        }
        #expect(times.count == Self.frameCount + 5)
        #expect(zip(times, times.dropFirst()).allSatisfy { $0 < $1 })
        #expect(times.last!.seconds > 0.5)
    }

    @Test func recognizesSignInDecodedFrame() async throws {
        let url = try await Self.makeVideo()
        defer { try? FileManager.default.removeItem(at: url) }

        var first: Frame?
        for try await frame in VideoSource(url: url, loops: false).frames() {
            first = frame
            break
        }
        let frame = try #require(first)
        let signs = try SignRecognizer().recognize(in: frame.pixelBuffer)

        // Python result for 00607.png (expected.json); video compression may shift it slightly
        let expected = Box(x1: 887.48, y1: 467.62, x2: 951.85, y2: 525.8)
        #expect(signs.count == 1)
        #expect(signs.first?.classID == 24)
        #expect((signs.first?.box.iou(expected) ?? 0) > 0.85)
    }

    @Test func seekSkipsAhead() async throws {
        let url = try await Self.makeVideo(frames: 90)   // 3 s
        defer { try? FileManager.default.removeItem(at: url) }

        let control = PlaybackControl()
        var count = 0
        for try await _ in VideoSource(url: url, loops: false, control: control).frames() {
            count += 1
            if count == 1 { control.seek(to: 2.0) }
        }
        // 1 frame before the seek, about 30 from 2.0 s to the end
        #expect((25...36).contains(count), "\(count) frames")
    }

    @Test func pauseHoldsPlayback() async throws {
        let url = try await Self.makeVideo(frames: 30)   // 1 s
        defer { try? FileManager.default.removeItem(at: url) }

        let control = PlaybackControl()
        let start = ContinuousClock.now
        var count = 0
        for try await _ in VideoSource(url: url, loops: false, control: control).frames() {
            count += 1
            if count == 1 {
                control.setPaused(true)
                Task {
                    try? await Task.sleep(for: .milliseconds(600))
                    control.setPaused(false)
                }
            }
        }
        #expect(count == 30)
        // 1 s of video plus 0.6 s pause
        #expect(ContinuousClock.now - start >= .milliseconds(1500))
    }

    /// Writes the test image as a short H.264 video.
    static func makeVideo(frames frameCount: Int = frameCount) async throws -> URL {
        let image = try PixelBuffers.make(from: try TestData.image("00607.png"))
        let url = FileManager.default.temporaryDirectory.appending(path: "\(UUID().uuidString).mov")
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: 1360,
            AVVideoHeightKey: 800,
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input, sourcePixelBufferAttributes: nil)
        writer.add(input)
        #expect(writer.startWriting())
        writer.startSession(atSourceTime: .zero)
        for i in 0..<frameCount {
            while !input.isReadyForMoreMediaData { try await Task.sleep(for: .milliseconds(5)) }
            #expect(adaptor.append(image, withPresentationTime: CMTime(value: CMTimeValue(i), timescale: 30)))
        }
        input.markAsFinished()
        await writer.finishWriting()
        #expect(writer.status == .completed, "\(String(describing: writer.error))")
        return url
    }
}
