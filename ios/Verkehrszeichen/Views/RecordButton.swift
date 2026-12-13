import SwiftUI

/// Large record button: tap starts, tap stops. Shaped like the Camera app's shutter.
struct RecordButton: View {
    let isRecording: Bool
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle()
                    .stroke(.white, lineWidth: 4)
                    .frame(width: 72, height: 72)
                RoundedRectangle(cornerRadius: isRecording ? 6 : 30)
                    .fill(.red)
                    .frame(width: isRecording ? 30 : 60, height: isRecording ? 30 : 60)
            }
            .animation(.spring(response: 0.3), value: isRecording)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(isRecording ? "Aufnahme beenden" : "Aufnahme starten")
    }
}

/// Smaller white shutter button: saves the current picture with boxes and panel as a photo.
struct PhotoButton: View {
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                Circle()
                    .stroke(.white, lineWidth: 3)
                    .frame(width: 52, height: 52)
                Circle()
                    .fill(.white)
                    .frame(width: 42, height: 42)
                Image(systemName: "camera.fill")
                    .font(.system(size: 17))
                    .foregroundStyle(.black)
            }
        }
        .buttonStyle(.plain)
        .accessibilityLabel("Foto aufnehmen")
    }
}

/// Red dot and running time while recording. Shown on screen only, not in the video.
struct RecordingIndicator: View {
    let startDate: Date

    var body: some View {
        TimelineView(.periodic(from: startDate, by: 1)) { context in
            let seconds = Int(context.date.timeIntervalSince(startDate))
            HStack(spacing: 6) {
                Circle().fill(.red).frame(width: 10, height: 10)
                Text(String(format: "%d:%02d", seconds / 60, seconds % 60))
                    .monospacedDigit()
                    .font(.subheadline.bold())
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(.black.opacity(0.5), in: .capsule)
            .foregroundStyle(.white)
        }
        .accessibilityLabel("Aufnahme läuft")
    }
}
