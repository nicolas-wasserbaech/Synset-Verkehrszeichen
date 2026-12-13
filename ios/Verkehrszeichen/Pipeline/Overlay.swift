import CoreGraphics
import SwiftUI

/// The places the sign panel snaps to: six in landscape, only the four corners in portrait.
nonisolated enum PanelAnchor: String, CaseIterable, Sendable {
    case topLeading, topCenter, topTrailing, bottomLeading, bottomCenter, bottomTrailing

    static func allowed(portrait: Bool) -> [PanelAnchor] {
        portrait ? [.topLeading, .topTrailing, .bottomLeading, .bottomTrailing] : allCases
    }

    /// Where this anchor is shown: centers move to the leading corner of the same side in portrait.
    func effective(portrait: Bool) -> PanelAnchor {
        guard portrait else { return self }
        switch self {
        case .topCenter: return .topLeading
        case .bottomCenter: return .bottomLeading
        default: return self
        }
    }

    var alignment: Alignment {
        switch self {
        case .topLeading: .topLeading
        case .topCenter: .top
        case .topTrailing: .topTrailing
        case .bottomLeading: .bottomLeading
        case .bottomCenter: .bottom
        case .bottomTrailing: .bottomTrailing
        }
    }

    /// Horizontal 0, 0.5, 1 and vertical 0, 1 within the free space.
    private var unit: CGPoint {
        switch self {
        case .topLeading: CGPoint(x: 0, y: 0)
        case .topCenter: CGPoint(x: 0.5, y: 0)
        case .topTrailing: CGPoint(x: 1, y: 0)
        case .bottomLeading: CGPoint(x: 0, y: 1)
        case .bottomCenter: CGPoint(x: 0.5, y: 1)
        case .bottomTrailing: CGPoint(x: 1, y: 1)
        }
    }

    /// Center of a panel of size `panel` placed at this anchor inside `container`.
    func center(panel: CGSize, in container: CGRect) -> CGPoint {
        CGPoint(x: container.minX + panel.width / 2 + unit.x * max(0, container.width - panel.width),
                y: container.minY + panel.height / 2 + unit.y * max(0, container.height - panel.height))
    }

    /// Allowed anchor whose slot is closest to `point` (the panel center).
    static func nearest(to point: CGPoint, panel: CGSize, in container: CGRect, portrait: Bool) -> PanelAnchor {
        allowed(portrait: portrait).min { a, b in
            a.center(panel: panel, in: container).distance(to: point) < b.center(panel: panel, in: container).distance(to: point)
        } ?? .bottomLeading
    }
}

/// What is drawn on top of a frame: boxes and the sign panel. Shared by display and recording.
nonisolated struct OverlaySnapshot: Sendable {
    /// Size of the frame the tracks refer to
    var frameSize: CGSize?
    var tracks: [Track] = []
    var recent: [ConfirmedSign] = []
    var anchor: PanelAnchor = .bottomLeading
}

nonisolated extension CGPoint {
    func distance(to other: CGPoint) -> CGFloat {
        hypot(x - other.x, y - other.y)
    }
}
