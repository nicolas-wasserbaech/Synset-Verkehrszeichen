import CoreVideo
import Foundation
import Testing
@testable import Verkehrszeichen

/// Prints per-stage timings for a camera-sized frame. Informational, no thresholds.
struct TimingTests {

    @Test func stageTimings() throws {
        let frame = try PixelBuffers.make(width: 1920, height: 1080)
        let source = try PixelBuffers.make(from: try TestData.image("00607.png"))
        try PixelBuffers.withRegion(source, readOnly: true) { s in
            try PixelBuffers.withRegion(frame, readOnly: false) { d in Resampling.bilinear(from: s, to: d) }
        }
        let recognizer = try SignRecognizer()
        _ = try recognizer.recognize(in: frame)   // warm-up

        let runs = 10
        let clock = ContinuousClock()
        let letterbox = try PixelBuffers.make(width: 960, height: 540)
        let resize = clock.measure {
            for _ in 0..<runs {
                try? PixelBuffers.withRegion(frame, readOnly: true) { s in
                    try PixelBuffers.withRegion(letterbox, readOnly: false) { d in Resampling.bilinear(from: s, to: d) }
                }
            }
        }
        let detect = try clock.measure { for _ in 0..<runs { _ = try recognizer.detector.detect(in: frame) } }
        let full = try clock.measure { for _ in 0..<runs { _ = try recognizer.recognize(in: frame) } }
        print("Timing per 1920x1080 frame: resize \(resize / runs), detect incl. resize \(detect / runs), full \(full / runs)")
    }
}
