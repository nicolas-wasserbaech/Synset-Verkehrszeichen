import Foundation
import Testing
@testable import Verkehrszeichen

/// Step 6: following and confirming signs across frames.
struct SignTrackerTests {

    /// A sign at `x` with `confidence` for `classID`, the rest spread over the other classes.
    static func sign(x: Float = 100, classID: Int = 1, confidence: Float = 0.95) -> RecognizedSign {
        var p = [Float](repeating: (1 - confidence) / 43, count: 44)
        p[classID] = confidence
        return RecognizedSign(box: Box(x1: x, y1: 100, x2: x + 40, y2: 140), confidence: 0.8,
                              classification: Classification(probabilities: p))
    }

    @Test func confirmsAfterThreeHits() {
        var tracker = SignTracker()
        #expect(tracker.update(with: [Self.sign()], at: 0.00).isEmpty)
        #expect(tracker.update(with: [Self.sign()], at: 0.05).isEmpty)
        let confirmed = tracker.update(with: [Self.sign()], at: 0.10)
        #expect(confirmed.map(\.classID) == [1])
        // Reported once, not again on every further hit
        #expect(tracker.update(with: [Self.sign()], at: 0.15).isEmpty)
        #expect(tracker.tracks.count == 1 && tracker.tracks[0].isConfirmed)
    }

    @Test func lowConfidenceNeverConfirms() {
        var tracker = SignTracker()
        for i in 0..<10 {
            #expect(tracker.update(with: [Self.sign(confidence: 0.6)], at: Double(i) * 0.05).isEmpty)
        }
    }

    @Test func otherSignsNeverConfirm() {
        // e.g. a no-parking sign: the CNN is sure it is none of the 43 signs
        var tracker = SignTracker()
        for i in 0..<10 {
            #expect(tracker.update(with: [Self.sign(classID: SignClass.otherID)], at: Double(i) * 0.05).isEmpty)
        }
    }

    @Test func singleFalseDetectionExpires() {
        var tracker = SignTracker()
        _ = tracker.update(with: [Self.sign()], at: 0)
        #expect(tracker.update(with: [], at: 0.3).isEmpty)
        #expect(tracker.tracks.count == 1)
        _ = tracker.update(with: [], at: 0.6)
        #expect(tracker.tracks.isEmpty)
    }

    @Test func followsMovingSign() {
        // An approaching sign moves 8 px per frame: IoU stays above 0.3
        var tracker = SignTracker()
        for i in 0..<5 {
            _ = tracker.update(with: [Self.sign(x: 100 + Float(i) * 8)], at: Double(i) * 0.05)
        }
        #expect(tracker.tracks.count == 1)
        #expect(tracker.tracks[0].hits == 5)
    }

    @Test func separatesTwoSigns() {
        var tracker = SignTracker()
        var confirmed: [ConfirmedSign] = []
        for i in 0..<3 {
            confirmed += tracker.update(with: [Self.sign(x: 100, classID: 1), Self.sign(x: 600, classID: 14)],
                                        at: Double(i) * 0.05)
        }
        #expect(tracker.tracks.count == 2)
        #expect(Set(confirmed.map(\.classID)) == [1, 14])
    }

    @Test func averagingOutvotesFlicker() {
        // Class 1 in 3 of 4 frames, class 2 once: the average decides for class 1
        var tracker = SignTracker()
        var confirmed: [ConfirmedSign] = []
        for (i, c) in [1, 2, 1, 1].enumerated() {
            confirmed += tracker.update(with: [Self.sign(classID: c)], at: Double(i) * 0.05)
        }
        #expect(confirmed.map(\.classID) == [1])
        #expect(tracker.tracks[0].averaged.classID == 1)
    }

    @Test func currentReturnsOnlyLatestHits() {
        var tracker = SignTracker()
        _ = tracker.update(with: [Self.sign(x: 100)], at: 0)
        _ = tracker.update(with: [Self.sign(x: 600)], at: 0.05)
        #expect(tracker.current(at: 0.05).map(\.box.x1) == [600])
    }

    @Test func historySkipsRepeatsAndKeepsFour() {
        var history = SignHistory()
        history.add(ConfirmedSign(classID: 1, confidence: 0.9, time: 0))
        history.add(ConfirmedSign(classID: 1, confidence: 0.9, time: 2))     // same sign, track broke up
        #expect(history.signs.map(\.classID) == [1])
        history.add(ConfirmedSign(classID: 1, confidence: 0.9, time: 10))    // later: a new sign
        #expect(history.signs.map(\.classID) == [1, 1])
        for (i, c) in [2, 3, 4].enumerated() {
            history.add(ConfirmedSign(classID: c, confidence: 0.9, time: 20 + Double(i)))
        }
        #expect(history.signs.map(\.classID) == [4, 3, 2, 1])
    }
}
