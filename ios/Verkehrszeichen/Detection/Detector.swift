import CoreML
import CoreVideo
import Foundation

/// Placement of the scaled image inside the model input, as Ultralytics `LetterBox`.
nonisolated struct Letterbox: Equatable {
    let scale: Double
    let scaledWidth: Int
    let scaledHeight: Int
    let left: Int
    let top: Int

    init(width: Int, height: Int, targetWidth: Int, targetHeight: Int) {
        scale = min(Double(targetHeight) / Double(height), Double(targetWidth) / Double(width))
        // Python's round() rounds half to even
        scaledWidth = Int((Double(width) * scale).rounded(.toNearestOrEven))
        scaledHeight = Int((Double(height) * scale).rounded(.toNearestOrEven))
        // Odd padding: the extra pixel goes right/bottom
        left = Int((Double(targetWidth - scaledWidth) / 2 - 0.1).rounded(.toNearestOrEven))
        top = Int((Double(targetHeight - scaledHeight) / 2 - 0.1).rounded(.toNearestOrEven))
    }

    /// Maps a box from model input back to the original image, clamped to its bounds.
    func toOriginal(_ box: Box, width: Int, height: Int) -> Box {
        let s = Float(scale), w = Float(width), h = Float(height)
        return Box(x1: min(max((box.x1 - Float(left)) / s, 0), w),
                   y1: min(max((box.y1 - Float(top)) / s, 0), h),
                   x2: min(max((box.x2 - Float(left)) / s, 0), w),
                   y2: min(max((box.y2 - Float(top)) / s, 0), h))
    }
}

/// A sign found by YOLO, not yet classified.
nonisolated struct Detection: Sendable {
    var box: Box
    var confidence: Float
}

/// Finds traffic signs with YOLO (`SignDetector.mlpackage`).
///
/// Letterbox to 960x544 with gray 114, confidence > 0.5, NMS at IoU 0.7, boxes mapped back.
/// Not thread-safe: reuses its input buffer.
nonisolated final class Detector {
    static let inputWidth = 960
    static let inputHeight = 544
    static let padGray: UInt8 = 114

    var minConfidence: Float = 0.5
    var nmsIoU: Float = 0.7
    /// Ultralytics `max_det`
    var maxDetections = 300

    private let model: MLModel
    private let inputName: String
    private let outputName: String
    private let input: CVPixelBuffer

    init(computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        model = try ModelLoader.load("SignDetector", computeUnits: computeUnits)
        // Read names from the model; the output name (e.g. "var_1401") changes with every export
        inputName = model.modelDescription.inputDescriptionsByName.keys.first ?? "image"
        outputName = model.modelDescription.outputDescriptionsByName.keys.first ?? ""
        input = try PixelBuffers.make(width: Self.inputWidth, height: Self.inputHeight)
    }

    /// Detections in pixels of `image` (BGRA, any size), sorted by confidence.
    func detect(in image: CVPixelBuffer) throws -> [Detection] {
        let width = CVPixelBufferGetWidth(image)
        let height = CVPixelBufferGetHeight(image)
        let letterbox = Letterbox(width: width, height: height,
                                  targetWidth: Self.inputWidth, targetHeight: Self.inputHeight)
        try prepareInput(image, letterbox: letterbox)

        let result = try model.prediction(from: MLDictionaryFeatureProvider(
            dictionary: [inputName: MLFeatureValue(pixelBuffer: input)]))
        guard let raw = result.featureValue(for: outputName)?.multiArrayValue else { return [] }

        return nms(candidates(raw)).map {
            Detection(box: letterbox.toOriginal($0.box, width: width, height: height), confidence: $0.confidence)
        }
    }

    /// Scales bilinearly (cv2.INTER_LINEAR) into the gray-padded input.
    private func prepareInput(_ image: CVPixelBuffer, letterbox: Letterbox) throws {
        try PixelBuffers.withRegion(image, readOnly: true) { src in
            try PixelBuffers.withRegion(input, readOnly: false) { dst in
                dst.fill(b: Self.padGray, g: Self.padGray, r: Self.padGray)
                let inner = dst.subregion(x: letterbox.left, y: letterbox.top,
                                          width: letterbox.scaledWidth, height: letterbox.scaledHeight)
                if letterbox.scaledWidth == src.width && letterbox.scaledHeight == src.height {
                    Resampling.copy(from: src, to: inner)
                } else {
                    Resampling.bilinear(from: src, to: inner)
                }
            }
        }
    }

    /// Output (1, 5, N): center x, center y, width, height, confidence, in input pixels.
    private func candidates(_ raw: MLMultiArray) -> [Detection] {
        let count = raw.shape[2].intValue
        let valueStride = raw.strides[1].intValue
        let candidateStride = raw.strides[2].intValue
        var result: [Detection] = []
        raw.withUnsafeBufferPointer(ofType: Float.self) { v in
            for i in 0..<count {
                let o = i * candidateStride
                let confidence = v[o + 4 * valueStride]
                guard confidence > minConfidence else { continue }
                let cx = v[o], cy = v[o + valueStride]
                let w = v[o + 2 * valueStride], h = v[o + 3 * valueStride]
                result.append(Detection(box: Box(x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2),
                                        confidence: confidence))
            }
        }
        return result
    }

    /// Greedy NMS as `torchvision.ops.nms`.
    private func nms(_ candidates: [Detection]) -> [Detection] {
        var kept: [Detection] = []
        for candidate in candidates.sorted(by: { $0.confidence > $1.confidence }) {
            if kept.allSatisfy({ $0.box.iou(candidate.box) <= nmsIoU }) {
                kept.append(candidate)
                if kept.count == maxDetections { break }
            }
        }
        return kept
    }
}
