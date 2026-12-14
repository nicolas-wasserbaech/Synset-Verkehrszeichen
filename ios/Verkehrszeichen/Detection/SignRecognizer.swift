import CoreML
import CoreVideo
import Foundation

/// A detected and classified sign in one frame.
nonisolated struct RecognizedSign: Sendable {
    /// Pixels of the original frame
    let box: Box
    /// YOLO confidence that this is a sign
    let confidence: Float
    /// Probabilities of the 43 signs and „Sonstiges“ (`SignClass.otherID`), averaged over frames in step 6
    let classification: Classification

    var classID: Int { classification.classID }
    var classConfidence: Float { classification.confidence }
}

/// YOLO finds signs, the CNN classifies them. Port of `detect_and_classify` in yolo_bb_detection.py.
/// Not thread-safe.
nonisolated final class SignRecognizer {
    let detector: Detector
    let classifier: Classifier

    init(computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        detector = try Detector(computeUnits: computeUnits)
        classifier = try Classifier(computeUnits: computeUnits)
    }

    /// `image` must be 32BGRA.
    func recognize(in image: CVPixelBuffer) throws -> [RecognizedSign] {
        try detector.detect(in: image).compactMap { detection in
            try classifier.classify(detection.box, in: image).map {
                RecognizedSign(box: detection.box, confidence: detection.confidence, classification: $0)
            }
        }
    }
}
