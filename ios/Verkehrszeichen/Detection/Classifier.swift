import CoreML
import CoreVideo
import Foundation

/// One entry of `classes.json`.
nonisolated struct SignClass: Decodable, Sendable, Identifiable {
    /// CNN class „Sonstiges“: YOLO found something that is none of the 43 signs (e.g. no-parking signs).
    /// Never shown, so not in `classes.json`.
    static let otherID = 43

    let id: Int
    /// German display name, e.g. „Tempo 30“
    let name: String
    let datasetName: String
    /// Asset catalog image name
    let image: String

    enum CodingKeys: String, CodingKey {
        case id, name
        case datasetName = "datensatz_name"
        case image = "bild"
    }

    /// The 43 classes the app can show, index = class ID.
    static func loadAll() throws -> [SignClass] {
        guard let url = Bundle(for: Classifier.self).url(forResource: "classes", withExtension: "json") else {
            throw CocoaError(.fileNoSuchFile)
        }
        return try JSONDecoder().decode([SignClass].self, from: Data(contentsOf: url)).sorted { $0.id < $1.id }
    }
}

/// Integer crop around a box, clamped to the image. Exact port of `crop_box` in yolo_bb_detection.py.
nonisolated struct Crop: Equatable {
    let x1: Int
    let y1: Int
    let x2: Int
    let y2: Int

    var width: Int { x2 - x1 }
    var height: Int { y2 - y1 }

    init(box: Box, margin: Float, imageWidth: Int, imageHeight: Int) {
        let bw = Double(box.width), bh = Double(box.height), m = Double(margin)
        // Int() truncates toward zero like Python's int()
        x1 = max(0, Int(Double(box.x1) - m * bw))
        y1 = max(0, Int(Double(box.y1) - m * bh))
        x2 = min(imageWidth, Int(Double(box.x2) + m * bw))
        y2 = min(imageHeight, Int(Double(box.y2) + m * bh))
    }
}

/// CNN output for one crop.
nonisolated struct Classification: Sendable {
    /// Index = class ID
    let probabilities: [Float]
    var classID: Int { probabilities.indices.max { probabilities[$0] < probabilities[$1] } ?? 0 }
    var confidence: Float { probabilities.max() ?? 0 }
}

/// Classifies a detected sign with the CNN (`SignClassifier.mlpackage`).
///
/// Crop with 25 % margin per side, stretch to 64x64: area averaging when shrinking (cv2.INTER_AREA),
/// otherwise bilinear. The model expects BGR; Core ML reorders channels itself.
/// Not thread-safe: reuses its input buffer.
nonisolated final class Classifier {
    static let inputSize = 64
    var margin: Float = 0.25

    private let model: MLModel
    private let inputName: String
    private let outputName: String
    private let input: CVPixelBuffer

    init(computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        model = try ModelLoader.load("SignClassifier", computeUnits: computeUnits)
        inputName = model.modelDescription.inputDescriptionsByName.keys.first ?? "bild"
        outputName = model.modelDescription.outputDescriptionsByName.keys.first ?? "wahrscheinlichkeiten"
        input = try PixelBuffers.make(width: Self.inputSize, height: Self.inputSize)
    }

    /// `nil` if the crop is empty.
    func classify(_ box: Box, in image: CVPixelBuffer) throws -> Classification? {
        guard try prepareInput(box, from: image) else { return nil }
        let result = try model.prediction(from: MLDictionaryFeatureProvider(
            dictionary: [inputName: MLFeatureValue(pixelBuffer: input)]))
        guard let raw = result.featureValue(for: outputName)?.multiArrayValue else { return nil }
        // Output is Float16; NSNumber access converts
        return Classification(probabilities: (0..<raw.count).map { raw[$0].floatValue })
    }

    private func prepareInput(_ box: Box, from image: CVPixelBuffer) throws -> Bool {
        let crop = Crop(box: box, margin: margin,
                        imageWidth: CVPixelBufferGetWidth(image), imageHeight: CVPixelBufferGetHeight(image))
        guard crop.width > 0, crop.height > 0 else { return false }
        try PixelBuffers.withRegion(image, readOnly: true) { src in
            try PixelBuffers.withRegion(input, readOnly: false) { dst in
                let region = src.subregion(x: crop.x1, y: crop.y1, width: crop.width, height: crop.height)
                // As in Python: area averaging only if both sides exceed 64
                if min(crop.width, crop.height) > Self.inputSize {
                    Resampling.area(from: region, to: dst)
                } else {
                    Resampling.bilinear(from: region, to: dst)
                }
            }
        }
        return true
    }
}
