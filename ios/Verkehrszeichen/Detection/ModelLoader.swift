import CoreML
import Foundation

/// Loads compiled models from the app bundle.
///
/// Not via the Xcode-generated classes: with default MainActor isolation those are main-actor bound,
/// but recognition runs in the background.
nonisolated enum ModelLoader {
    static func load(_ name: String, computeUnits: MLComputeUnits) throws -> MLModel {
        guard let url = Bundle(for: BundleToken.self).url(forResource: name, withExtension: "mlmodelc") else {
            throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: "\(name).mlmodelc"])
        }
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        return try MLModel(contentsOf: url, configuration: configuration)
    }

    private final class BundleToken {}
}
