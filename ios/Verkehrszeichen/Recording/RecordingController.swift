import Foundation
import Observation
import UIKit

/// One frame on its way to the recorder.
nonisolated struct RecordingItem: Sendable {
    let frame: Frame
    let overlay: OverlaySnapshot
}

/// Starts and stops drive recordings, takes annotated photos, saves both to Photos.
///
/// Safeguards: files go to Application Support/Recordings in fragments; a recording left over from a
/// crash is saved on the next launch. Low storage and memory warnings stop and save the recording;
/// leaving the app does too (triggered by `ContentView`).
@Observable
final class RecordingController {
    /// Refuse to start below this, stop while recording below half of it
    static let minFreeBytes: Int64 = 1_000_000_000

    private(set) var isRecording = false
    private(set) var startDate: Date?
    private(set) var isSaving = false
    /// Briefly true after a photo was taken, for the flash effect
    private(set) var photoFlash = false
    /// Short status for the user, e.g. "In Fotos gesichert"
    var message: String?

    @ObservationIgnored private var recorder: DriveRecorder?
    @ObservationIgnored private var continuation: AsyncStream<RecordingItem>.Continuation?
    @ObservationIgnored private var writeTask: Task<Void, Never>?
    @ObservationIgnored private var framesSinceCheck = 0
    @ObservationIgnored private var memoryTask: Task<Void, Never>?

    static var folder: URL {
        URL.applicationSupportDirectory.appending(path: "Recordings", directoryHint: .isDirectory)
    }

    init() {
        memoryTask = Task { [weak self] in
            for await _ in NotificationCenter.default.notifications(named: UIApplication.didReceiveMemoryWarningNotification) {
                self?.stop(reason: "Wenig Arbeitsspeicher: Aufnahme beendet und gesichert.")
            }
        }
    }

    deinit {
        memoryTask?.cancel()
    }

    func start() {
        guard !isRecording, !isSaving else { return }
        guard Self.freeBytes() > Self.minFreeBytes else {
            message = RecordingError.lowStorage.localizedDescription
            return
        }
        do {
            try FileManager.default.createDirectory(at: Self.folder, withIntermediateDirectories: true)
            let name = "Drive-\(Int(Date.now.timeIntervalSince1970)).mov"
            let recorder = try DriveRecorder(url: Self.folder.appending(path: name))
            let (stream, continuation) = AsyncStream<RecordingItem>.makeStream(bufferingPolicy: .bufferingNewest(5))
            writeTask = Task.detached(priority: .userInitiated) {
                for await item in stream {
                    try? await recorder.append(item.frame, overlay: item.overlay)
                }
            }
            self.recorder = recorder
            self.continuation = continuation
            framesSinceCheck = 0
            message = nil
            startDate = .now
            isRecording = true
        } catch {
            message = error.localizedDescription
        }
    }

    /// Called for every displayed frame while recording.
    func append(_ frame: Frame, overlay: OverlaySnapshot) {
        guard isRecording else { return }
        continuation?.yield(RecordingItem(frame: frame, overlay: overlay))
        framesSinceCheck += 1
        if framesSinceCheck >= 150 {
            framesSinceCheck = 0
            if Self.freeBytes() < Self.minFreeBytes / 2 {
                stop(reason: "Speicher fast voll: Aufnahme beendet und gesichert.")
            }
        }
    }

    /// Stops and saves to Photos. Keeps running briefly in the background if the app is left.
    func stop(reason: String? = nil) {
        guard isRecording, let recorder else { return }
        isRecording = false
        startDate = nil
        isSaving = true
        continuation?.finish()
        continuation = nil
        let writeTask = writeTask
        self.recorder = nil
        self.writeTask = nil

        let background = UIApplication.shared.beginBackgroundTask(withName: "Aufnahme sichern")
        Task {
            defer {
                isSaving = false
                UIApplication.shared.endBackgroundTask(background)
            }
            await writeTask?.value
            do {
                if let url = try await recorder.finish() {
                    try await PhotoLibrary.saveVideo(url)
                    message = reason ?? "Aufnahme in Fotos gesichert."
                } else {
                    message = reason ?? "Aufnahme war leer."
                }
            } catch {
                message = error.localizedDescription
            }
        }
    }

    /// Saves recordings left over from a crash or a denied Photos permission.
    func saveLeftovers() async {
        guard !isRecording,
              let files = try? FileManager.default.contentsOfDirectory(at: Self.folder, includingPropertiesForKeys: nil)
        else { return }
        var saved = 0
        for file in files where file.pathExtension == "mov" {
            if (try? await PhotoLibrary.saveVideo(file)) != nil { saved += 1 }
        }
        if saved > 0 {
            message = saved == 1 ? "Eine unterbrochene Aufnahme wurde in Fotos gesichert."
                                 : "\(saved) unterbrochene Aufnahmen wurden in Fotos gesichert."
        }
    }

    /// Saves `frame` with the overlay as a photo, as seen on screen.
    func takePhoto(of frame: Frame, overlay: OverlaySnapshot) {
        photoFlash = true
        Task {
            try? await Task.sleep(for: .milliseconds(150))
            photoFlash = false
        }
        Task {
            do {
                let data = try await Task.detached(priority: .userInitiated) {
                    try PhotoCapture.annotatedJPEG(of: frame, overlay: overlay)
                }.value
                try await PhotoLibrary.savePhoto(data)
                message = "Foto in Fotos gesichert."
            } catch {
                message = error.localizedDescription
            }
        }
    }

    private static func freeBytes() -> Int64 {
        let values = try? URL.applicationSupportDirectory.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage ?? .max
    }
}
