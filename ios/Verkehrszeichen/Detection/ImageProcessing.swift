import CoreGraphics
import CoreVideo
import Foundation

/// Axis-aligned box in pixels: top-left (x1, y1), bottom-right (x2, y2).
nonisolated struct Box: Equatable, Sendable {
    var x1: Float
    var y1: Float
    var x2: Float
    var y2: Float

    var width: Float { x2 - x1 }
    var height: Float { y2 - y1 }
    var area: Float { max(0, width) * max(0, height) }

    /// Intersection over union, as `iou` in yolo_bb_detection.py.
    func iou(_ other: Box) -> Float {
        let w = max(0, min(x2, other.x2) - max(x1, other.x1))
        let h = max(0, min(y2, other.y2) - max(y1, other.y1))
        let intersection = w * h
        let union = area + other.area - intersection
        return union > 0 ? intersection / union : 0
    }
}

enum ImageError: Error {
    case bufferCreationFailed
    case unsupportedPixelFormat(OSType)
    case unreadableImage
}

/// Non-owning view of a rectangle in a BGRA image (4 bytes per pixel).
nonisolated struct PixelRegion {
    let base: UnsafeMutablePointer<UInt8>
    let width: Int
    let height: Int
    let bytesPerRow: Int

    /// Sub-region at (x, y). Caller guarantees it lies inside.
    func subregion(x: Int, y: Int, width: Int, height: Int) -> PixelRegion {
        PixelRegion(base: base + y * bytesPerRow + x * 4, width: width, height: height, bytesPerRow: bytesPerRow)
    }

    func fill(b: UInt8, g: UInt8, r: UInt8, a: UInt8 = 255) {
        for y in 0..<height {
            let row = base + y * bytesPerRow
            for x in 0..<width {
                row[x * 4] = b
                row[x * 4 + 1] = g
                row[x * 4 + 2] = r
                row[x * 4 + 3] = a
            }
        }
    }
}

/// Helpers for 32BGRA pixel buffers, the format camera and video deliver.
nonisolated enum PixelBuffers {

    /// IOSurface-backed so Core ML can pass it to the Neural Engine without copying.
    static func make(width: Int, height: Int) throws -> CVPixelBuffer {
        let attributes: [CFString: Any] = [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true,
        ]
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, kCVPixelFormatType_32BGRA,
                                         attributes as CFDictionary, &buffer)
        guard status == kCVReturnSuccess, let buffer else { throw ImageError.bufferCreationFailed }
        return buffer
    }

    /// Locks the buffer for the duration of `body`.
    static func withRegion<T>(_ buffer: CVPixelBuffer, readOnly: Bool, _ body: (PixelRegion) throws -> T) throws -> T {
        let format = CVPixelBufferGetPixelFormatType(buffer)
        guard format == kCVPixelFormatType_32BGRA else { throw ImageError.unsupportedPixelFormat(format) }
        let flags: CVPixelBufferLockFlags = readOnly ? .readOnly : []
        CVPixelBufferLockBaseAddress(buffer, flags)
        defer { CVPixelBufferUnlockBaseAddress(buffer, flags) }
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { throw ImageError.bufferCreationFailed }
        return try body(PixelRegion(base: base.assumingMemoryBound(to: UInt8.self),
                                    width: CVPixelBufferGetWidth(buffer),
                                    height: CVPixelBufferGetHeight(buffer),
                                    bytesPerRow: CVPixelBufferGetBytesPerRow(buffer)))
    }

    /// Draws a CGImage into a new BGRA buffer. By default without color conversion (matches cv2.imread);
    /// pass `colorSpace` to convert, e.g. Display P3 photos to sRGB.
    static func make(from image: CGImage, colorSpace: CGColorSpace? = nil) throws -> CVPixelBuffer {
        let buffer = try make(width: image.width, height: image.height)
        try withRegion(buffer, readOnly: false) { region in
            let info = CGBitmapInfo.byteOrder32Little.rawValue | CGImageAlphaInfo.noneSkipFirst.rawValue
            guard let context = CGContext(data: region.base, width: region.width, height: region.height,
                                          bitsPerComponent: 8, bytesPerRow: region.bytesPerRow,
                                          space: colorSpace ?? image.colorSpace ?? CGColorSpaceCreateDeviceRGB(),
                                          bitmapInfo: info) else {
                throw ImageError.unreadableImage
            }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        }
        return buffer
    }
}

/// Resizing that matches `cv2.resize`, so the app feeds the models the same input as Python.
///
/// Separable: each output pixel is a weighted sum of source pixels per axis, weights precomputed in tables.
nonisolated enum Resampling {

    /// Per output index: which source indices contribute with which weight.
    struct Table {
        var start: [Int] = []
        var count: [Int] = []
        var source: [Int] = []
        var weight: [Float] = []

        mutating func beginOutput() {
            start.append(source.count)
            count.append(0)
        }

        mutating func add(_ index: Int, _ w: Float) {
            source.append(index)
            weight.append(w)
            count[count.count - 1] += 1
        }
    }

    /// `cv2.INTER_LINEAR`: pixel centers at +0.5, edges clamp to the border pixel.
    static func bilinearTable(source: Int, target: Int) -> Table {
        let scale = Double(source) / Double(target)
        var table = Table()
        for t in 0..<target {
            let f = (Double(t) + 0.5) * scale - 0.5
            var i0 = Int(f.rounded(.down))
            var a = Float(f - Double(i0))
            if i0 < 0 {
                i0 = 0
                a = 0
            }
            if i0 >= source - 1 {
                i0 = source - 1
                a = 0
            }
            table.beginOutput()
            table.add(i0, 1 - a)
            if a > 0 { table.add(i0 + 1, a) }
        }
        return table
    }

    /// `cv2.INTER_AREA` for downscaling (port of OpenCV's `computeResizeAreaTab`):
    /// mean over the covered source area, partially covered pixels weighted by overlap.
    static func areaTable(source: Int, target: Int) -> Table {
        let scale = Double(source) / Double(target)
        var table = Table()
        for t in 0..<target {
            let f1 = Double(t) * scale
            let f2 = f1 + scale
            let i1 = Int(f1.rounded(.up))
            let i2 = Int(f2.rounded(.down))
            let cell = min(scale, Double(source) - f1)
            table.beginOutput()
            if Double(i1) - f1 > 1e-3 {
                table.add(i1 - 1, Float((Double(i1) - f1) / cell))
            }
            for i in i1..<max(i1, min(i2, source)) {
                table.add(i, Float(1 / cell))
            }
            if f2 - Double(i2) > 1e-3, i2 < source {
                table.add(i2, Float(min(min(f2 - Double(i2), 1), cell) / cell))
            }
        }
        return table
    }

    /// Applies the tables (horizontal pass, then vertical). Writes B, G, R; alpha becomes 255.
    /// Raw pointers throughout: this runs per frame and must be fast.
    static func apply(from src: PixelRegion, to dst: PixelRegion, xTable: Table, yTable: Table) {
        let rowLength = dst.width * 3
        let tmp = UnsafeMutablePointer<Float>.allocate(capacity: src.height * rowLength)
        defer { tmp.deallocate() }
        var needed = [Bool](repeating: false, count: src.height)
        for i in yTable.source { needed[i] = true }

        xTable.start.withUnsafeBufferPointer { xStart in
        xTable.count.withUnsafeBufferPointer { xCount in
        xTable.source.withUnsafeBufferPointer { xSource in
        xTable.weight.withUnsafeBufferPointer { xWeight in
            for sy in 0..<src.height where needed[sy] {
                let row = src.base + sy * src.bytesPerRow
                let out = tmp + sy * rowLength
                for dx in 0..<dst.width {
                    var b: Float = 0, g: Float = 0, r: Float = 0
                    let s = xStart[dx]
                    for k in s..<(s + xCount[dx]) {
                        let p = row + xSource[k] * 4
                        let w = xWeight[k]
                        b += Float(p[0]) * w
                        g += Float(p[1]) * w
                        r += Float(p[2]) * w
                    }
                    out[dx * 3] = b
                    out[dx * 3 + 1] = g
                    out[dx * 3 + 2] = r
                }
            }
        }}}}

        yTable.start.withUnsafeBufferPointer { yStart in
        yTable.count.withUnsafeBufferPointer { yCount in
        yTable.source.withUnsafeBufferPointer { ySource in
        yTable.weight.withUnsafeBufferPointer { yWeight in
            for dy in 0..<dst.height {
                let out = dst.base + dy * dst.bytesPerRow
                let s = yStart[dy]
                let n = yCount[dy]
                for dx in 0..<rowLength {
                    var v: Float = 0
                    for k in s..<(s + n) {
                        v += tmp[ySource[k] * rowLength + dx] * yWeight[k]
                    }
                    out[dx / 3 * 4 + dx % 3] = toByte(v)
                }
                for dx in 0..<dst.width { out[dx * 4 + 3] = 255 }
            }
        }}}}
    }

    static func bilinear(from src: PixelRegion, to dst: PixelRegion) {
        apply(from: src, to: dst,
              xTable: bilinearTable(source: src.width, target: dst.width),
              yTable: bilinearTable(source: src.height, target: dst.height))
    }

    /// Downscaling only, in both directions.
    static func area(from src: PixelRegion, to dst: PixelRegion) {
        apply(from: src, to: dst,
              xTable: areaTable(source: src.width, target: dst.width),
              yTable: areaTable(source: src.height, target: dst.height))
    }

    static func copy(from src: PixelRegion, to dst: PixelRegion) {
        for y in 0..<min(src.height, dst.height) {
            (dst.base + y * dst.bytesPerRow).update(from: src.base + y * src.bytesPerRow,
                                                    count: min(src.width, dst.width) * 4)
        }
    }

    private static func toByte(_ value: Float) -> UInt8 {
        UInt8(max(0, min(255, (value + 0.5).rounded(.down))))
    }
}
