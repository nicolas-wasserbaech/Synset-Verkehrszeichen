import AVFoundation
import CoreGraphics
import CoreText
import CoreVideo
import UIKit

/// Draws a frame with boxes and the sign panel into a pixel buffer, for the recording.
///
/// Mirrors the on-screen look (`FrameView`, `SignPanel`): same colors, sizes in points scaled so a
/// 393 pt tall phone screen maps to the shorter side of the video. Controls are not drawn.
nonisolated final class OverlayRenderer {
    /// Shorter side of an iPhone screen in points; defines the point-to-pixel scale
    static let referencePoints: CGFloat = 393

    private let names: [String]
    private let images: [CGImage?]

    init() throws {
        let classes = try SignClass.loadAll()
        let bundle = Bundle(for: OverlayRenderer.self)
        names = classes.map(\.name)
        images = classes.map { UIImage(named: $0.image, in: bundle, with: nil)?.cgImage }
    }

    /// Copies `frame` into `output` (aspect fit, black bars if the sizes differ) and draws the overlay.
    func render(_ frame: CVPixelBuffer, into output: CVPixelBuffer, overlay: OverlaySnapshot) throws {
        try PixelBuffers.withRegion(frame, readOnly: true) { src in
            try PixelBuffers.withRegion(output, readOnly: false) { dst in
                let canvas = CGRect(x: 0, y: 0, width: dst.width, height: dst.height)
                let fit: CGRect
                if src.width == dst.width && src.height == dst.height {
                    Resampling.copy(from: src, to: dst)
                    fit = canvas
                } else {
                    dst.fill(b: 0, g: 0, r: 0)
                    fit = AVMakeRect(aspectRatio: CGSize(width: src.width, height: src.height), insideRect: canvas).integral
                    Resampling.bilinear(from: src, to: dst.subregion(x: Int(fit.minX), y: Int(fit.minY),
                                                                     width: Int(fit.width), height: Int(fit.height)))
                }

                let info = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.premultipliedFirst.rawValue
                guard let context = CGContext(data: dst.base, width: dst.width, height: dst.height,
                                              bitsPerComponent: 8, bytesPerRow: dst.bytesPerRow,
                                              space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: info) else {
                    throw ImageError.bufferCreationFailed
                }
                // Top-left origin like UIKit
                context.translateBy(x: 0, y: canvas.height)
                context.scaleBy(x: 1, y: -1)
                context.textMatrix = CGAffineTransform(scaleX: 1, y: -1)

                let pt = min(canvas.width, canvas.height) / Self.referencePoints
                drawBoxes(overlay, in: context, fit: fit, pt: pt)
                drawPanel(overlay, in: context, canvas: canvas, pt: pt)
            }
        }
    }

    // MARK: Boxes

    private func drawBoxes(_ overlay: OverlaySnapshot, in context: CGContext, fit: CGRect, pt: CGFloat) {
        guard let frameSize = overlay.frameSize, frameSize.width > 0 else { return }
        let scale = fit.width / frameSize.width
        let font = CTFontCreateUIFontForLanguage(.emphasizedSystem, 12 * pt, nil)
            ?? CTFontCreateWithName("Helvetica-Bold" as CFString, 12 * pt, nil)

        for track in overlay.tracks {
            let averaged = track.averaged
            let color = track.isConfirmed ? UIColor.systemGreen.cgColor : UIColor.systemYellow.cgColor
            let rect = CGRect(x: fit.minX + CGFloat(track.box.x1) * scale, y: fit.minY + CGFloat(track.box.y1) * scale,
                              width: CGFloat(track.box.width) * scale, height: CGFloat(track.box.height) * scale)
            context.setStrokeColor(color)
            context.setLineWidth(2 * pt)
            context.stroke(rect)

            // Label above the box: icon + "Name 97 %"
            let text = "\(name(averaged.classID)) \(Int((averaged.confidence * 100).rounded())) %"
            let line = Self.line(text, font: font, color: UIColor.black.cgColor)
            let textSize = Self.size(of: line)
            let icon = 18 * pt
            let labelSize = CGSize(width: 4 * pt + icon + 4 * pt + textSize.width + 4 * pt, height: max(icon, textSize.height) + 2 * pt)
            let labelCenterY = max(rect.minY - 12 * pt, 10 * pt)
            let label = CGRect(x: rect.midX - labelSize.width / 2, y: labelCenterY - labelSize.height / 2,
                               width: labelSize.width, height: labelSize.height)
            context.setFillColor(color)
            context.fill(label)
            drawImage(averaged.classID, in: CGRect(x: label.minX + 4 * pt, y: label.midY - icon / 2, width: icon, height: icon), context: context)
            Self.draw(line, at: CGPoint(x: label.minX + 8 * pt + icon, y: label.midY - textSize.height / 2), in: context)
        }
    }

    // MARK: Panel

    private func drawPanel(_ overlay: OverlaySnapshot, in context: CGContext, canvas: CGRect, pt: CGFloat) {
        let titleFont = CTFontCreateUIFontForLanguage(.emphasizedSystem, 20 * pt, nil)!
        let smallFont = CTFontCreateUIFontForLanguage(.system, 15 * pt, nil)!
        let white = UIColor.white.cgColor
        let secondary = UIColor(white: 1, alpha: 0.6).cgColor
        let padding = 12 * pt, spacing = 8 * pt, maxWidth = 240 * pt

        // Rows: image class (or nil), text wrapped like SwiftUI does within the 240 pt panel
        typealias Row = (classID: Int?, lines: [CTLine], icon: CGFloat, gap: CGFloat)
        func row(_ classID: Int?, _ text: String, _ font: CTFont, _ color: CGColor, _ icon: CGFloat, _ gap: CGFloat) -> Row {
            (classID, Self.wrapped(text, font: font, color: color, width: maxWidth - 2 * padding - icon - gap), icon, gap)
        }
        var rows: [Row] = []
        if let latest = overlay.recent.first {
            rows.append(row(latest.classID, name(latest.classID), titleFont, white, 64 * pt, 10 * pt))
            for sign in overlay.recent.dropFirst() {
                rows.append(row(sign.classID, name(sign.classID), smallFont, secondary, 28 * pt, 8 * pt))
            }
        } else {
            rows.append(row(nil, "Noch kein Zeichen bestätigt", smallFont, secondary, 0, 0))
        }

        let rowSizes = rows.map { row -> CGSize in
            let text = Self.size(of: row.lines)
            return CGSize(width: row.icon + row.gap + text.width, height: max(row.icon, text.height))
        }
        let contentWidth = min(rowSizes.map(\.width).max() ?? 0, maxWidth - 2 * padding)
        let contentHeight = rowSizes.map(\.height).reduce(0, +) + spacing * CGFloat(rows.count - 1)
        let panelSize = CGSize(width: contentWidth + 2 * padding, height: contentHeight + 2 * padding)

        // Same anchor as on screen, inside a margin like the view's padding
        let portrait = canvas.height > canvas.width
        let center = overlay.anchor.effective(portrait: portrait)
            .center(panel: panelSize, in: canvas.insetBy(dx: 16 * pt, dy: 16 * pt))
        let panel = CGRect(x: center.x - panelSize.width / 2, y: center.y - panelSize.height / 2,
                           width: panelSize.width, height: panelSize.height)

        context.setFillColor(UIColor(white: 0, alpha: 0.45).cgColor)
        context.addPath(CGPath(roundedRect: panel, cornerWidth: 14 * pt, cornerHeight: 14 * pt, transform: nil))
        context.fillPath()

        var y = panel.minY + padding
        for (row, size) in zip(rows, rowSizes) {
            if let classID = row.classID {
                drawImage(classID, in: CGRect(x: panel.minX + padding, y: y + (size.height - row.icon) / 2,
                                              width: row.icon, height: row.icon), context: context)
            }
            let text = Self.size(of: row.lines)
            var lineY = y + (size.height - text.height) / 2
            for line in row.lines {
                Self.draw(line, at: CGPoint(x: panel.minX + padding + row.icon + row.gap, y: lineY), in: context)
                lineY += Self.size(of: line).height
            }
            y += size.height + spacing
        }
    }

    // MARK: Helpers

    private func name(_ classID: Int) -> String {
        names.indices.contains(classID) ? names[classID] : "Klasse \(classID)"
    }

    /// Draws upright in the flipped context.
    private func drawImage(_ classID: Int, in rect: CGRect, context: CGContext) {
        guard images.indices.contains(classID), let image = images[classID] else { return }
        context.saveGState()
        context.translateBy(x: rect.minX, y: rect.maxY)
        context.scaleBy(x: 1, y: -1)
        context.draw(image, in: CGRect(origin: .zero, size: rect.size))
        context.restoreGState()
    }

    private static func line(_ text: String, font: CTFont, color: CGColor) -> CTLine {
        CTLineCreateWithAttributedString(NSAttributedString(string: text, attributes: [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): color,
        ]))
    }

    /// Breaks `text` into lines no wider than `width`, at word boundaries.
    private static func wrapped(_ text: String, font: CTFont, color: CGColor, width: CGFloat) -> [CTLine] {
        let attributed = NSAttributedString(string: text, attributes: [
            NSAttributedString.Key(kCTFontAttributeName as String): font,
            NSAttributedString.Key(kCTForegroundColorAttributeName as String): color,
        ])
        let typesetter = CTTypesetterCreateWithAttributedString(attributed)
        var lines: [CTLine] = []
        var start = 0
        while start < attributed.length {
            let count = max(1, CTTypesetterSuggestLineBreak(typesetter, start, Double(width)))
            lines.append(CTTypesetterCreateLine(typesetter, CFRange(location: start, length: count)))
            start += count
        }
        return lines
    }

    private static func size(of lines: [CTLine]) -> CGSize {
        lines.map(size(of:)).reduce(CGSize.zero) { CGSize(width: max($0.width, $1.width), height: $0.height + $1.height) }
    }

    private static func size(of line: CTLine) -> CGSize {
        var ascent: CGFloat = 0, descent: CGFloat = 0, leading: CGFloat = 0
        let width = CTLineGetTypographicBounds(line, &ascent, &descent, &leading)
        return CGSize(width: width, height: ascent + descent)
    }

    /// `origin` is the top-left corner of the text.
    private static func draw(_ line: CTLine, at origin: CGPoint, in context: CGContext) {
        var ascent: CGFloat = 0, descent: CGFloat = 0, leading: CGFloat = 0
        CTLineGetTypographicBounds(line, &ascent, &descent, &leading)
        context.textPosition = CGPoint(x: origin.x, y: origin.y + ascent)
        CTLineDraw(line, context)
    }
}
