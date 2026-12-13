import AVFoundation
import os

enum CameraError: LocalizedError {
    case accessDenied
    case unavailable

    var errorDescription: String? {
        switch self {
        case .accessDenied: "Kein Zugriff auf die Kamera. Bitte in den Einstellungen erlauben."
        case .unavailable: "Die Rückkamera ist nicht verfügbar."
        }
    }
}

/// Live back camera (1x wide angle), 1920x1080 at 30 fps, BGRA.
/// Late frames are dropped so the display never lags behind.
nonisolated struct CameraSource: FrameSource {
    func frames() -> AsyncThrowingStream<Frame, Error> {
        AsyncThrowingStream(bufferingPolicy: .bufferingNewest(1)) { continuation in
            let capture = CameraCapture(continuation: continuation)
            let task = Task {
                do {
                    try await capture.start()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in
                task.cancel()
                capture.stop()
            }
        }
    }
}

/// Owns the capture session. Session work runs on `sessionQueue`, frames arrive on `frameQueue`.
private nonisolated final class CameraCapture: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate,
                                               @unchecked Sendable {
    private let session = AVCaptureSession()
    private let output = AVCaptureVideoDataOutput()
    private let sessionQueue = DispatchQueue(label: "camera.session")
    private let frameQueue = DispatchQueue(label: "camera.frames", qos: .userInitiated)
    private let continuation: AsyncThrowingStream<Frame, Error>.Continuation
    private let isStopped = OSAllocatedUnfairLock(initialState: false)
    /// Main actor only; kept alive for the session's lifetime.
    private var rotation: CameraRotation?

    init(continuation: AsyncThrowingStream<Frame, Error>.Continuation) {
        self.continuation = continuation
    }

    func start() async throws {
        guard await AVCaptureDevice.requestAccess(for: .video) else { throw CameraError.accessDenied }

        let angle = try await MainActor.run {
            guard let device = Self.backCamera() else { throw CameraError.unavailable }
            let rotation = CameraRotation(device: device) { [weak self] angle in self?.setRotation(angle) }
            self.rotation = rotation
            return rotation.initialAngle
        }

        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
            sessionQueue.async { [self] in
                do {
                    try configure(angle: angle)
                    if !isStopped.withLock({ $0 }) { session.startRunning() }
                    done.resume()
                } catch {
                    done.resume(throwing: error)
                }
            }
        }
    }

    private static func backCamera() -> AVCaptureDevice? {
        AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
    }

    func stop() {
        isStopped.withLock { $0 = true }
        sessionQueue.async { [self] in session.stopRunning() }
    }

    private func configure(angle: CGFloat) throws {
        guard let device = Self.backCamera() else { throw CameraError.unavailable }
        let input = try AVCaptureDeviceInput(device: device)
        session.beginConfiguration()
        defer { session.commitConfiguration() }

        if session.canSetSessionPreset(.hd1920x1080) { session.sessionPreset = .hd1920x1080 }
        guard session.canAddInput(input) else { throw CameraError.unavailable }
        session.addInput(input)

        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: frameQueue)
        guard session.canAddOutput(output) else { throw CameraError.unavailable }
        session.addOutput(output)
        applyRotation(angle)

        // Fixed 30 fps; not critical if the format refuses
        if (try? device.lockForConfiguration()) != nil {
            device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
            device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
            device.unlockForConfiguration()
        }
    }

    private func setRotation(_ angle: CGFloat) {
        sessionQueue.async { [self] in applyRotation(angle) }
    }

    /// Rotates buffers so signs reach the model upright. Changing it reconfigures the pipeline briefly.
    private func applyRotation(_ angle: CGFloat) {
        guard let connection = output.connection(with: .video),
              connection.isVideoRotationAngleSupported(angle),
              connection.videoRotationAngle != angle else { return }
        connection.videoRotationAngle = angle
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixelBuffer = sampleBuffer.imageBuffer else { return }
        continuation.yield(Frame(pixelBuffer: pixelBuffer, time: sampleBuffer.presentationTimeStamp))
    }
}

/// Tracks how the phone is held so frames stay level with the horizon in portrait and landscape.
/// Signs must reach the model upright.
private final class CameraRotation {
    private let coordinator: AVCaptureDevice.RotationCoordinator
    private var observation: NSKeyValueObservation?

    init(device: AVCaptureDevice, apply: @escaping @Sendable (CGFloat) -> Void) {
        coordinator = AVCaptureDevice.RotationCoordinator(device: device, previewLayer: nil)
        // KVO is delivered on the main queue
        observation = coordinator.observe(\.videoRotationAngleForHorizonLevelCapture, options: .new) { _, change in
            if let angle = change.newValue { apply(angle) }
        }
    }

    var initialAngle: CGFloat { coordinator.videoRotationAngleForHorizonLevelCapture }
}
