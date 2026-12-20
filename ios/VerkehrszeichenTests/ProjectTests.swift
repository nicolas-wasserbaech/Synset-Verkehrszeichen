import CoreML
import Foundation
import Testing
import UIKit
@testable import Verkehrszeichen

/// Models, class list and test data are bundled.
struct ProjectTests {

    @Test func modelsLoad() throws {
        _ = try ModelLoader.load("SignDetector", computeUnits: .cpuAndNeuralEngine)
        _ = try ModelLoader.load("SignClassifier", computeUnits: .cpuAndNeuralEngine)
    }

    @Test func classListHas43Entries() throws {
        let classes = try SignClass.loadAll()
        #expect(classes.count == 43)
        #expect(classes.map(\.id) == Array(0..<43))
    }

    @Test func everyClassHasAnImage() throws {
        let bundle = Bundle(for: RecognitionPipeline.self)
        let missing = try SignClass.loadAll().filter { UIImage(named: $0.image, in: bundle, with: nil) == nil }
        #expect(missing.isEmpty, "No image for: \(missing.map(\.name))")
    }

    @Test func testDataIsBundled() throws {
        let files = try FileManager.default.contentsOfDirectory(atPath: TestData.folder.path)
        #expect(files.contains("expected.json"))
        #expect(files.filter { $0.hasSuffix(".png") }.count == 30, "Test images missing: the 30 GTSDB test images from expected.json go to ios/TestData/ as .png")
    }
}
