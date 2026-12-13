import Foundation
import Photos

/// Saves recordings and snapshots to Photos (add-only permission).
nonisolated enum PhotoLibrary {
    /// Moves the movie file into the library.
    static func saveVideo(_ url: URL) async throws {
        try await authorize()
        try await PHPhotoLibrary.shared().performChanges {
            let options = PHAssetResourceCreationOptions()
            options.shouldMoveFile = true
            PHAssetCreationRequest.forAsset().addResource(with: .video, fileURL: url, options: options)
        }
        try? FileManager.default.removeItem(at: url)
    }

    static func savePhoto(_ data: Data) async throws {
        try await authorize()
        try await PHPhotoLibrary.shared().performChanges {
            PHAssetCreationRequest.forAsset().addResource(with: .photo, data: data, options: nil)
        }
    }

    private static func authorize() async throws {
        let status = await PHPhotoLibrary.requestAuthorization(for: .addOnly)
        guard status == .authorized || status == .limited else { throw RecordingError.photosDenied }
    }
}
