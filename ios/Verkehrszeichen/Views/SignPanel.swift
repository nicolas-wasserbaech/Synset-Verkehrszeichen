import SwiftUI

/// Sign image from the asset catalog (Wikimedia renderings, see Resources/SIGN_IMAGE_CREDITS.md).
struct SignImage: View {
    let name: String

    var body: some View {
        Image(name)
            .resizable()
            .scaledToFit()
            .accessibilityHidden(true)
    }
}

/// Latest confirmed sign large, the three before it small, each with its image.
/// Sizes and colors match `OverlayRenderer`, which draws the same panel into recordings.
struct SignPanel: View {
    let signs: [ConfirmedSign]
    let className: (Int) -> String
    let imageName: (Int) -> String

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let latest = signs.first {
                HStack(spacing: 10) {
                    SignImage(name: imageName(latest.classID))
                        .frame(width: 64, height: 64)
                    Text(className(latest.classID))
                        .font(.title3.bold())
                }
                ForEach(signs.dropFirst()) { sign in
                    HStack(spacing: 8) {
                        SignImage(name: imageName(sign.classID))
                            .frame(width: 28, height: 28)
                        Text(className(sign.classID))
                            .font(.subheadline)
                            .foregroundStyle(.secondary)
                    }
                }
            } else {
                Text("Noch kein Zeichen bestätigt")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .frame(maxWidth: 240, alignment: .leading)
        .background(.black.opacity(0.45), in: .rect(cornerRadius: 14))
        .environment(\.colorScheme, .dark)
        .animation(.default, value: signs.first?.id)
    }
}

/// The panel snaps to one of six places in landscape (corners, top and bottom center), four in portrait.
/// Throwing it is enough: the release point is extrapolated with the drag velocity.
struct SnappingSignPanel: View {
    let pipeline: RecognitionPipeline
    let onTap: () -> Void

    @AppStorage("signPanelAnchor") private var anchor = PanelAnchor.bottomLeading
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @State private var dragOffset = CGSize.zero
    @State private var panelSize = CGSize.zero

    /// > 1 makes a flick travel further than the finger
    private static let throwFactor: CGFloat = 1.5

    var body: some View {
        let portrait = verticalSizeClass == .regular
        let shown = anchor.effective(portrait: portrait)
        GeometryReader { geometry in
            let container = CGRect(origin: .zero, size: geometry.size)
            SignPanel(signs: pipeline.recent, className: pipeline.className(for:), imageName: pipeline.imageName(for:))
                .onGeometryChange(for: CGSize.self) { $0.size } action: { panelSize = $0 }
                .offset(dragOffset)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: shown.alignment)
                .gesture(
                    DragGesture()
                        .onChanged { dragOffset = $0.translation }
                        .onEnded { value in
                            let start = shown.center(panel: panelSize, in: container)
                            let target = PanelAnchor.nearest(
                                to: CGPoint(x: start.x + value.predictedEndTranslation.width * Self.throwFactor,
                                            y: start.y + value.predictedEndTranslation.height * Self.throwFactor),
                                panel: panelSize, in: container, portrait: portrait)
                            withAnimation(.spring(response: 0.4, dampingFraction: 0.75)) {
                                anchor = target
                                dragOffset = .zero
                            }
                        }
                )
                .onTapGesture(perform: onTap)
                .accessibilityHint("Tippen öffnet den Verlauf, werfen verschiebt die Anzeige.")
        }
        .animation(.spring(response: 0.4, dampingFraction: 0.75), value: shown)
        .onChange(of: anchor, initial: true) { _, new in pipeline.panelAnchor = new }
    }
}
