import PhotosUI
import SwiftUI
import UniformTypeIdentifiers

/// Main screen: picture with boxes, sign panel, source switch, record and photo buttons.
/// Tapping the picture hides the controls (not the panel or the capture buttons).
struct ContentView: View {
    private enum Source: Hashable {
        case camera, library
    }

    private enum LibraryItem {
        case none, photo, video
    }

    @State private var pipeline = RecognitionPipeline()
    @State private var source = Source.camera
    @State private var libraryItem = LibraryItem.none
    @State private var playback: VideoPlayback?
    @State private var selection: PhotosPickerItem?
    @State private var showPicker = false
    @State private var movie: PickedMovie?
    @State private var isLoading = false
    @State private var controlsVisible = true
    @State private var showHistory = false
    @State private var topBarHeight: CGFloat = 0
    @State private var bottomBarHeight: CGFloat = 0
    @AppStorage("showFrameRate") private var showFrameRate = false
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @Environment(\.scenePhase) private var scenePhase

    private var isPortrait: Bool { verticalSizeClass == .regular }
    private var recording: RecordingController { pipeline.recording }
    private var canRecord: Bool { pipeline.isRunning && libraryItem != .photo }

    var body: some View {
        ZStack {
            FrameView(pipeline: pipeline)
                .ignoresSafeArea()
                .contentShape(.rect)
                .onTapGesture { withAnimation { controlsVisible.toggle() } }

            if source == .library && libraryItem == .none && !isLoading {
                Text("Wähle ein Foto oder Video aus der Mediathek.")
                    .foregroundStyle(.white.opacity(0.8))
                    .padding()
                    .allowsHitTesting(false)
            }

            SnappingSignPanel(pipeline: pipeline) { showHistory = true }
                .padding(.top, controlsVisible ? topBarHeight : 16)
                .padding(.bottom, bottomInset)
                .padding(.horizontal, 16)
                .padding(.trailing, isPortrait ? 0 : 96)

            controls

            // Flash after a photo
            Color.white
                .opacity(recording.photoFlash ? 0.6 : 0)
                .animation(.easeOut(duration: 0.15), value: recording.photoFlash)
                .ignoresSafeArea()
                .allowsHitTesting(false)
        }
        .sheet(isPresented: $showHistory) {
            SignHistoryView(pipeline: pipeline)
        }
        .photosPicker(isPresented: $showPicker, selection: $selection,
                      matching: .any(of: [.images, .videos]), preferredItemEncoding: .current)
        .onChange(of: selection) { _, item in
            if let item { Task { await load(item) } }
        }
        .onChange(of: source) { _, new in
            switch new {
            case .camera: startCamera()
            case .library:
                stopSource()
                showPicker = true
            }
        }
        .onChange(of: pipeline.isRunning) { _, running in
            UIApplication.shared.isIdleTimerDisabled = running
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background {
                recording.stop(reason: "App verlassen: Aufnahme beendet und gesichert.")
            }
        }
        .task {
            await recording.saveLeftovers()
            startCamera()
        }
        .task(id: recording.message) {
            guard recording.message != nil else { return }
            try? await Task.sleep(for: .seconds(4))
            recording.message = nil
        }
    }

    private var bottomInset: CGFloat {
        var inset: CGFloat = 16
        if controlsVisible && libraryItem == .video && source == .library { inset += bottomBarHeight }
        if isPortrait { inset += 96 }   // capture buttons
        return inset
    }

    // MARK: Controls

    private var controls: some View {
        ZStack {
            VStack(spacing: 8) {
                if controlsVisible {
                    topBar
                        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { topBarHeight = $0 }
                        .transition(.move(edge: .top).combined(with: .opacity))
                }
                statusLine
                Spacer()
                if controlsVisible, source == .library, libraryItem == .video, let playback {
                    PlaybackBar(playback: playback)
                        .padding(12)
                        .background(.ultraThinMaterial, in: .rect(cornerRadius: 12))
                        .padding(.horizontal)
                        .onGeometryChange(for: CGFloat.self) { $0.size.height + 16 } action: { bottomBarHeight = $0 }
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                }
                if isPortrait {
                    // Record button centered, photo button to its right
                    HStack(spacing: 32) {
                        Color.clear.frame(width: 52, height: 52)
                        recordButton
                        photoButton
                    }
                }
            }
            .padding(.bottom, 8)

            if !isPortrait {
                VStack(spacing: 24) {
                    photoButton
                    recordButton
                }
                .frame(maxWidth: .infinity, alignment: .trailing)
                    .padding(.trailing, 16)
            }
        }
    }

    private var recordButton: some View {
        RecordButton(isRecording: recording.isRecording) {
            if recording.isRecording { recording.stop() } else { recording.start() }
        }
        .disabled(!canRecord && !recording.isRecording)
        .opacity(canRecord || recording.isRecording ? 1 : 0.4)
    }

    private var photoButton: some View {
        PhotoButton { pipeline.takePhoto() }
            .disabled(!pipeline.isRunning)
            .opacity(pipeline.isRunning ? 1 : 0.4)
    }

    private var topBar: some View {
        HStack(spacing: 12) {
            Picker("Quelle", selection: $source) {
                Label("Kamera", systemImage: "camera").tag(Source.camera)
                Label("Mediathek", systemImage: "photo.on.rectangle").tag(Source.library)
            }
            .pickerStyle(.segmented)
            .fixedSize()
            .disabled(recording.isRecording)

            if source == .library {
                Button("Auswählen", systemImage: "plus") { showPicker = true }
                    .disabled(recording.isRecording)
            }
            if isLoading {
                ProgressView()
            }
            Spacer(minLength: 0)
            if showFrameRate && !isPortrait {
                rateText
            }
            Button(showFrameRate ? "Bilder/s ausblenden" : "Bilder/s anzeigen", systemImage: "speedometer") {
                showFrameRate.toggle()
            }
            .tint(showFrameRate ? .accentColor : .secondary)
            Button("Verlauf", systemImage: "clock") { showHistory = true }
        }
        .labelStyle(TitleAndIconOrIconOnly(iconOnly: isPortrait))
        .buttonStyle(.bordered)
        .padding(12)
        .background(.ultraThinMaterial, in: .rect(cornerRadius: 12))
        .padding([.horizontal, .top])
    }

    /// Recording time, frame rate (portrait) and messages; stays visible when controls are hidden.
    private var statusLine: some View {
        VStack(spacing: 6) {
            if let start = recording.startDate {
                RecordingIndicator(startDate: start)
            }
            if showFrameRate && isPortrait && pipeline.isRunning {
                rateText
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(.ultraThinMaterial, in: .capsule)
            }
            if let message = pipeline.errorMessage ?? recording.message {
                Text(message)
                    .font(.subheadline)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .background(.ultraThinMaterial, in: .capsule)
                    .transition(.opacity)
            }
        }
        .padding(.top, controlsVisible ? 0 : 16)
        .allowsHitTesting(false)
    }

    @ViewBuilder
    private var rateText: some View {
        if libraryItem == .photo {
            Text("Foto")
        } else {
            Text("\(Int(pipeline.framesPerSecond)) Bilder/s · \(Int(pipeline.recognitionsPerSecond)) Erkennungen/s")
                .monospacedDigit()
        }
    }

    // MARK: Sources

    private func startCamera() {
        stopSource()
        guard source == .camera else { return }
        pipeline.start(CameraSource())
    }

    private func stopSource() {
        pipeline.stop()
        libraryItem = .none
        playback = nil
        movie?.delete()
        movie = nil
    }

    private func load(_ item: PhotosPickerItem) async {
        selection = nil
        stopSource()
        isLoading = true
        defer { isLoading = false }
        do {
            if item.supportedContentTypes.contains(where: { $0.conforms(to: .movie) }) {
                guard let picked = try await item.loadTransferable(type: PickedMovie.self) else { return }
                let playback = VideoPlayback()
                movie = picked
                self.playback = playback
                libraryItem = .video
                pipeline.start(VideoSource(url: picked.url, control: playback.control))
            } else {
                guard let data = try await item.loadTransferable(type: Data.self) else { return }
                libraryItem = .photo
                pipeline.start(PhotoSource(data: data))
            }
        } catch {
            libraryItem = .none
        }
    }
}

/// Icons only in portrait, where the bar is narrow.
private struct TitleAndIconOrIconOnly: LabelStyle {
    let iconOnly: Bool

    func makeBody(configuration: Configuration) -> some View {
        if iconOnly {
            Label(configuration).labelStyle(.iconOnly)
        } else {
            Label(configuration).labelStyle(.titleAndIcon)
        }
    }
}

/// A video copied out of the photo library into a temporary file.
nonisolated struct PickedMovie: Transferable {
    let url: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(contentType: .movie) { movie in
            SentTransferredFile(movie.url)
        } importing: { received in
            // The received file is only valid inside this closure
            let copy = FileManager.default.temporaryDirectory
                .appending(path: "\(UUID().uuidString).\(received.file.pathExtension)")
            try FileManager.default.copyItem(at: received.file, to: copy)
            return PickedMovie(url: copy)
        }
    }

    func delete() {
        try? FileManager.default.removeItem(at: url)
    }
}

#Preview {
    ContentView()
}
