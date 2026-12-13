import SwiftUI

/// Video controls: jump back, pause, jump forward, timeline for scrubbing.
/// One row in landscape, two in portrait.
struct PlaybackBar: View {
    @Bindable var playback: VideoPlayback
    @Environment(\.verticalSizeClass) private var verticalSizeClass

    var body: some View {
        Group {
            if verticalSizeClass == .regular {
                VStack(spacing: 8) {
                    timeline
                    buttons
                }
            } else {
                HStack(spacing: 12) {
                    buttons
                    timeline
                }
            }
        }
        .labelStyle(.iconOnly)
        .buttonStyle(.bordered)
    }

    private var buttons: some View {
        HStack(spacing: 12) {
            Button("5 s zurück", systemImage: "gobackward.5") { playback.jump(by: -VideoPlayback.jumpSeconds) }
            Button(playback.isPaused ? "Abspielen" : "Pause",
                   systemImage: playback.isPaused ? "play.fill" : "pause.fill") { playback.togglePause() }
            Button("5 s vor", systemImage: "goforward.5") { playback.jump(by: VideoPlayback.jumpSeconds) }
        }
    }

    private var timeline: some View {
        HStack(spacing: 12) {
            Text(Self.format(playback.position))
                .monospacedDigit()
            Slider(value: Binding(get: { playback.position }, set: { playback.seek(to: $0) }),
                   in: 0...max(playback.duration, 0.1)) { editing in
                playback.isScrubbing = editing
            }
            Text(Self.format(playback.duration))
                .monospacedDigit()
        }
    }

    private static func format(_ seconds: Double) -> String {
        let s = Int(seconds.rounded(.down))
        return String(format: "%d:%02d", s / 60, s % 60)
    }
}
