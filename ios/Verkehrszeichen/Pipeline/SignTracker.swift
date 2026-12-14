import Foundation

/// One sign followed across frames.
nonisolated struct Track: Identifiable, Sendable {
    let id: Int
    /// Box in the latest frame it was seen in
    var box: Box
    var hits = 0
    var lastSeen: Double
    var isConfirmed = false
    /// Class last reported as confirmed, to report class changes once
    var reportedClassID: Int?
    private var probabilitySum: [Float]

    init(id: Int, sign: RecognizedSign, time: Double) {
        self.id = id
        box = sign.box
        lastSeen = time
        probabilitySum = Array(repeating: 0, count: sign.classification.probabilities.count)
        add(sign, time: time)
    }

    mutating func add(_ sign: RecognizedSign, time: Double) {
        box = sign.box
        lastSeen = time
        hits += 1
        for (i, p) in sign.classification.probabilities.enumerated() where i < probabilitySum.count {
            probabilitySum[i] += p
        }
    }

    /// CNN probabilities averaged over all hits.
    var averaged: Classification {
        Classification(probabilities: probabilitySum.map { $0 / Float(max(hits, 1)) })
    }
}

/// A sign confirmed by the tracker.
nonisolated struct ConfirmedSign: Identifiable, Sendable {
    let id = UUID()
    let classID: Int
    let confidence: Float
    /// Stream time in seconds, for matching repeats
    var time: Double
    /// Wall-clock time, for the history
    var date = Date()
}

/// Follows signs across frames and confirms them (PLAN.md, step 6).
///
/// Boxes are matched to tracks by IoU, CNN probabilities are averaged per track. A track is confirmed
/// after `minHits` hits with a mean confidence of at least `minConfidence`. This suppresses flicker and
/// single false detections. Tracks averaging to „Sonstiges“ are never confirmed.
/// Start values, to be tuned on real driving videos.
nonisolated struct SignTracker {
    var minHits = 3
    var minConfidence: Float = 0.7
    /// Lower than NMS: at 15-30 recognitions/s an approaching sign shifts and grows between frames
    var matchIoU: Float = 0.3
    /// Seconds without a hit until a track is dropped; independent of the recognition rate
    var maxAge = 0.5

    private(set) var tracks: [Track] = []
    private var nextID = 0

    /// Feeds one recognition result. `time` in seconds, increasing. Returns newly confirmed signs.
    mutating func update(with signs: [RecognizedSign], at time: Double) -> [ConfirmedSign] {
        // Greedy matching, best IoU first
        var pairs: [(track: Int, sign: Int, iou: Float)] = []
        for (t, track) in tracks.enumerated() {
            for (s, sign) in signs.enumerated() {
                let iou = track.box.iou(sign.box)
                if iou >= matchIoU { pairs.append((t, s, iou)) }
            }
        }
        var usedTracks = Set<Int>(), usedSigns = Set<Int>()
        for pair in pairs.sorted(by: { $0.iou > $1.iou })
        where !usedTracks.contains(pair.track) && !usedSigns.contains(pair.sign) {
            tracks[pair.track].add(signs[pair.sign], time: time)
            usedTracks.insert(pair.track)
            usedSigns.insert(pair.sign)
        }
        for (s, sign) in signs.enumerated() where !usedSigns.contains(s) {
            tracks.append(Track(id: nextID, sign: sign, time: time))
            nextID += 1
        }
        tracks.removeAll { time - $0.lastSeen > maxAge }

        var confirmed: [ConfirmedSign] = []
        for i in tracks.indices {
            let averaged = tracks[i].averaged
            guard tracks[i].hits >= minHits, averaged.confidence >= minConfidence,
                  averaged.classID != SignClass.otherID else { continue }
            tracks[i].isConfirmed = true
            if tracks[i].reportedClassID != averaged.classID {
                tracks[i].reportedClassID = averaged.classID
                confirmed.append(ConfirmedSign(classID: averaged.classID, confidence: averaged.confidence, time: time))
            }
        }
        return confirmed
    }

    /// Tracks hit in the latest update.
    func current(at time: Double) -> [Track] {
        tracks.filter { $0.lastSeen == time }
    }

    mutating func reset() {
        tracks.removeAll()
    }
}

/// Most recently confirmed signs, newest first, without repeats of the same sign.
nonisolated struct SignHistory {
    var capacity = 4
    /// The same class again within this time counts as the same sign (e.g. a track that broke up)
    var repeatWindow = 5.0

    private(set) var signs: [ConfirmedSign] = []

    mutating func add(_ sign: ConfirmedSign) {
        if let index = signs.firstIndex(where: { $0.classID == sign.classID }),
           sign.time - signs[index].time < repeatWindow {
            var updated = signs.remove(at: index)
            updated.time = sign.time
            updated.date = sign.date
            signs.insert(updated, at: 0)
        } else {
            signs.insert(sign, at: 0)
        }
        if signs.count > capacity { signs.removeLast(signs.count - capacity) }
    }

    mutating func reset() {
        signs.removeAll()
    }
}
