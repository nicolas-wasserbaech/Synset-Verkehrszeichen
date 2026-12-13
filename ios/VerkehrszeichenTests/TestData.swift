import CoreGraphics
import Foundation
import ImageIO
import Testing
@testable import Verkehrszeichen

/// `TestData/expected.json`, written by model/generate_app_data.py. Keys stay German as in the file.
struct ExpectedResults: Decodable {
    struct Sign: Decodable {
        let box: [Float]
        let confidence: Float
        let classID: Int
        let classConfidence: Float
        var boxValue: Box { Box(x1: box[0], y1: box[1], x2: box[2], y2: box[3]) }

        enum CodingKeys: String, CodingKey {
            case box
            case confidence = "konfidenz"
            case classID = "klasse"
            case classConfidence = "klassen_konfidenz"
        }
    }

    struct GroundTruth: Decodable {
        let box: [Float]
        let classID: Int
        var boxValue: Box { Box(x1: box[0], y1: box[1], x2: box[2], y2: box[3]) }

        enum CodingKeys: String, CodingKey {
            case box
            case classID = "klasse"
        }
    }

    struct Image: Decodable {
        let file: String
        let detected: [Sign]
        let truth: [GroundTruth]

        enum CodingKeys: String, CodingKey {
            case file = "datei"
            case detected = "erkannt"
            case truth = "wahr"
        }
    }

    let minConfidence: Float
    let nmsIoU: Float
    let margin: Float
    let images: [Image]

    enum CodingKeys: String, CodingKey {
        case minConfidence = "konfidenz_min"
        case nmsIoU = "nms_iou"
        case margin = "rand"
        case images = "bilder"
    }
}

enum TestData {
    static var folder: URL {
        get throws { try #require(Bundle(for: BundleToken.self).url(forResource: "TestData", withExtension: nil)) }
    }

    static func expected() throws -> ExpectedResults {
        try JSONDecoder().decode(ExpectedResults.self, from: Data(contentsOf: folder.appending(path: "expected.json")))
    }

    static func image(_ file: String) throws -> CGImage {
        let url = try folder.appending(path: file)
        let source = try #require(CGImageSourceCreateWithURL(url as CFURL, nil), "\(file) missing")
        return try #require(CGImageSourceCreateImageAtIndex(source, 0, nil))
    }
}

/// Locates the test bundle.
private final class BundleToken {}
