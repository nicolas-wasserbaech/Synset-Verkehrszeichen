import SwiftUI

/// All signs confirmed in this app session, newest first, with image, time and confidence.
struct SignHistoryView: View {
    let pipeline: RecognitionPipeline
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Group {
                if pipeline.history.isEmpty {
                    ContentUnavailableView("Noch keine Zeichen", systemImage: "clock",
                                           description: Text("Bestätigte Verkehrszeichen erscheinen hier."))
                } else {
                    List(pipeline.history) { sign in
                        HStack(spacing: 14) {
                            SignImage(name: pipeline.imageName(for: sign.classID))
                                .frame(width: 56, height: 56)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(pipeline.className(for: sign.classID))
                                    .font(.headline)
                                Text("\(sign.date, format: .dateTime.hour().minute().second()) · Sicherheit \(sign.confidence, format: .percent.precision(.fractionLength(0)))")
                                    .font(.subheadline)
                                    .foregroundStyle(.secondary)
                                    .monospacedDigit()
                            }
                        }
                    }
                }
            }
            .navigationTitle("Verlauf")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Fertig") { dismiss() }
                }
                ToolbarItem(placement: .destructiveAction) {
                    Button("Löschen", systemImage: "trash", role: .destructive) { pipeline.clearHistory() }
                        .disabled(pipeline.history.isEmpty)
                }
            }
        }
    }
}
