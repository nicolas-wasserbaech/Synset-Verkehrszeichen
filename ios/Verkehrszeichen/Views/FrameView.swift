import AVFoundation
import SwiftUI
import UIKit

/// Shows frames via `AVSampleBufferDisplayLayer`, without converting them to images.
final class FrameDisplay {
    let view = DisplayView()

    func show(_ frame: Frame) {
        guard let sample = try? Self.sampleBuffer(for: frame) else { return }
        let renderer = view.displayLayer.sampleBufferRenderer
        if renderer.status == .failed { renderer.flush() }
        renderer.enqueue(sample)
    }

    func clear() {
        view.displayLayer.sampleBufferRenderer.flush(removingDisplayedImage: true, completionHandler: nil)
    }

    private static func sampleBuffer(for frame: Frame) throws -> CMSampleBuffer {
        let format = try CMVideoFormatDescription(imageBuffer: frame.pixelBuffer)
        let timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: frame.time, decodeTimeStamp: .invalid)
        let sample = try CMSampleBuffer(imageBuffer: frame.pixelBuffer, formatDescription: format, sampleTiming: timing)
        // No timebase: show as soon as enqueued
        sample.sampleAttachments[0][.displayImmediately] = true
        return sample
    }

    final class DisplayView: UIView {
        override class var layerClass: AnyClass { AVSampleBufferDisplayLayer.self }
        var displayLayer: AVSampleBufferDisplayLayer { layer as! AVSampleBufferDisplayLayer }

        override init(frame: CGRect) {
            super.init(frame: frame)
            displayLayer.videoGravity = .resizeAspect
            backgroundColor = .black
        }

        required init?(coder: NSCoder) { fatalError("init(coder:) is not used") }
    }
}

/// Video with the boxes of the latest recognition on top.
struct FrameView: View {
    let pipeline: RecognitionPipeline

    var body: some View {
        ZStack {
            DisplayLayerView(display: pipeline.display)
            if let frameSize = pipeline.frameSize {
                BoxOverlay(frameSize: frameSize, tracks: pipeline.visibleTracks,
                           className: pipeline.className(for:), imageName: pipeline.imageName(for:))
            }
        }
        .background(.black)
    }
}

private struct DisplayLayerView: UIViewRepresentable {
    let display: FrameDisplay

    func makeUIView(context: Context) -> FrameDisplay.DisplayView { display.view }
    func updateUIView(_ uiView: FrameDisplay.DisplayView, context: Context) {}
}

/// Draws tracked boxes with their averaged class, mapped like `.resizeAspect`.
/// Green: confirmed by the tracker, yellow: not yet.
private struct BoxOverlay: View {
    let frameSize: CGSize
    let tracks: [Track]
    let className: (Int) -> String
    let imageName: (Int) -> String

    var body: some View {
        GeometryReader { geometry in
            let fit = AVMakeRect(aspectRatio: frameSize, insideRect: CGRect(origin: .zero, size: geometry.size))
            let scale = fit.width / max(frameSize.width, 1)
            ForEach(tracks) { track in
                let averaged = track.averaged
                let color: Color = track.isConfirmed ? .green : .yellow
                let rect = CGRect(x: fit.minX + CGFloat(track.box.x1) * scale,
                                  y: fit.minY + CGFloat(track.box.y1) * scale,
                                  width: CGFloat(track.box.width) * scale,
                                  height: CGFloat(track.box.height) * scale)
                Rectangle()
                    .stroke(color, lineWidth: 2)
                    .frame(width: rect.width, height: rect.height)
                    .position(x: rect.midX, y: rect.midY)
                HStack(spacing: 4) {
                    Image(imageName(averaged.classID))
                        .resizable()
                        .scaledToFit()
                        .frame(width: 18, height: 18)
                    Text("\(className(averaged.classID)) \(averaged.confidence, format: .percent.precision(.fractionLength(0)))")
                }
                    .font(.caption.bold())
                    .padding(.horizontal, 4)
                    .padding(.vertical, 1)
                    .background(color)
                    .foregroundStyle(.black)
                    .fixedSize()
                    .position(x: rect.midX, y: max(rect.minY - 12, 10))
            }
        }
        .allowsHitTesting(false)
    }
}
