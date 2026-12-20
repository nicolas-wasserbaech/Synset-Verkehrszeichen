import Foundation
import Testing
@testable import Verkehrszeichen

/// Swift recognition must match Python on the 30 test images (expected.json).
/// Wrong channel order or cropping would otherwise only show up as "poor recognition".
struct RecognitionTests {

    // MARK: Geometry

    @Test func letterboxForTestImages() {
        // 1360x800 -> 925x544, 35 px padding: 17 left, 18 right
        let l = Letterbox(width: 1360, height: 800, targetWidth: 960, targetHeight: 544)
        #expect(l.scaledWidth == 925 && l.scaledHeight == 544)
        #expect(l.left == 17 && l.top == 0)
    }

    @Test func letterboxForCameraFrame() {
        // 1920x1080 -> 960x540, 2 px top and bottom
        let l = Letterbox(width: 1920, height: 1080, targetWidth: 960, targetHeight: 544)
        #expect(l.scale == 0.5)
        #expect(l.scaledWidth == 960 && l.scaledHeight == 540)
        #expect(l.left == 0 && l.top == 2)
    }

    @Test func cropMatchesPython() {
        // Margin 10 / 5 px, truncated toward zero
        let c = Crop(box: Box(x1: 100.7, y1: 50.2, x2: 140.7, y2: 70.2), margin: 0.25, imageWidth: 1360, imageHeight: 800)
        #expect(c.x1 == 90 && c.y1 == 45 && c.x2 == 150 && c.y2 == 75)
        // Clamped at the border
        let edge = Crop(box: Box(x1: 2, y1: 1, x2: 42, y2: 21), margin: 0.25, imageWidth: 40, imageHeight: 800)
        #expect(edge.x1 == 0 && edge.y1 == 0 && edge.x2 == 40)
    }

    @Test func areaAverageAtHalfSize() throws {
        // 4x2 -> 2x1: each output pixel is the mean of 2x2 source pixels
        let src = try PixelBuffers.make(width: 4, height: 2)
        let dst = try PixelBuffers.make(width: 2, height: 1)
        try PixelBuffers.withRegion(src, readOnly: false) { s in
            let values: [UInt8] = [0, 10, 100, 200, 20, 30, 50, 51]
            for i in 0..<8 {
                let p = s.base + (i / 4) * s.bytesPerRow + (i % 4) * 4
                p[0] = values[i]; p[1] = values[i]; p[2] = values[i]
            }
            try PixelBuffers.withRegion(dst, readOnly: false) { d in
                Resampling.area(from: s, to: d)
                #expect(d.base[0] == 15)      // (0 + 10 + 20 + 30) / 4
                #expect(d.base[4] == 100)     // 401 / 4 = 100.25
            }
        }
    }

    @Test func bilinearMatchesOpenCV() {
        // 4 -> 3: source position (t + 0.5) * 4/3 - 0.5
        let t = Resampling.bilinearTable(source: 4, target: 3)
        #expect(t.source[t.start[0]] == 0)                          // 0.17 -> pixels 0 and 1
        #expect(abs(t.weight[t.start[0] + 1] - 0.1667) < 1e-3)
        #expect(t.source[t.start[1]] == 1)                          // 1.5 -> pixels 1 and 2, half each
        #expect(abs(t.weight[t.start[1]] - 0.5) < 1e-6)
        #expect(t.source[t.start[2]] == 2)                          // 2.83 -> pixels 2 and 3
        #expect(abs(t.weight[t.start[2] + 1] - 0.8333) < 1e-3)

        // 2 -> 4: positions outside the image use only the border pixel
        let up = Resampling.bilinearTable(source: 2, target: 4)
        #expect(up.count[0] == 1 && up.source[up.start[0]] == 0)   // -0.25
        #expect(up.count[3] == 1 && up.source[up.start[3]] == 1)   // 1.25
    }

    // MARK: Full pipeline vs. Python

    @Test func recognitionMatchesPython() throws {
        let expected = try TestData.expected()
        let recognizer = try SignRecognizer(computeUnits: .cpuAndNeuralEngine)
        #expect(recognizer.detector.minConfidence == expected.minConfidence)
        #expect(recognizer.detector.nmsIoU == expected.nmsIoU)
        #expect(recognizer.classifier.margin == expected.margin)

        var swiftCount = 0, pythonCount = 0, matched = 0, sameClass = 0, correctClass = 0
        var minIoU: Float = 1, maxConfidenceDelta: Float = 0

        for image in expected.images {
            let signs = try recognizer.recognize(in: try PixelBuffers.make(from: try TestData.image(image.file)))
            swiftCount += signs.count
            pythonCount += image.detected.count
            #expect(signs.count == image.detected.count, "\(image.file): Swift \(signs.count), Python \(image.detected.count)")

            // Match each Python box to the best unmatched Swift box
            var free = Array(signs.indices)
            for e in image.detected {
                let box = e.boxValue
                guard let best = free.max(by: { signs[$0].box.iou(box) < signs[$1].box.iou(box) }),
                      signs[best].box.iou(box) >= 0.5 else {
                    Issue.record("\(image.file): Python box \(e.box) missing in Swift")
                    continue
                }
                free.removeAll { $0 == best }
                let s = signs[best]
                matched += 1
                minIoU = min(minIoU, s.box.iou(box))
                maxConfidenceDelta = max(maxConfidenceDelta, abs(s.confidence - e.confidence))
                #expect(s.box.iou(box) > 0.9, "\(image.file): IoU \(s.box.iou(box))")

                if s.classID == e.classID {
                    sameClass += 1
                } else if e.classConfidence < 0.5 {
                    // Python itself was undecided; tolerated as in export_coreml.py
                    print("Note \(image.file): class Swift \(s.classID), Python \(e.classID) (Python only \(e.classConfidence))")
                } else {
                    Issue.record("\(image.file): class Swift \(s.classID) (\(s.classConfidence)), Python \(e.classID)")
                }
            }

            for s in signs where image.truth.contains(where: { s.box.iou($0.boxValue) >= 0.5 && s.classID == $0.classID }) {
                correctClass += 1
            }
        }

        print("""
            === Swift vs. expected.json (\(expected.images.count) images) ===
            Signs: Swift \(swiftCount), Python \(pythonCount), matched \(matched)
            Min IoU to Python: \(minIoU)
            Max confidence delta: \(maxConfidenceDelta)
            Same class as Python: \(sameClass)/\(matched)
            Correct class (ground truth): \(correctClass)/\(swiftCount)
            """)
        #expect(pythonCount == 60)
        #expect(matched == pythonCount)
        #expect(maxConfidenceDelta < 0.05)
        // Current CNN: 58. Two boxes are "Sonstiges": a non-sign in 00755 (correct) and
        // "Rechts vorbeifahren" in 00770 (accepted miss).
        #expect(correctClass >= 58)
    }
}
