import AVFoundation
import CoreGraphics
import CoreImage
import CoreText
import Foundation
import ImageIO
import UniformTypeIdentifiers
import Vision

/// A box reported to clients. Coordinates are normalized 0...1 with a
/// TOP-left origin — Vision works bottom-left, so `init(box:)` flips y once,
/// here, rather than leaving every consumer to remember.
struct Detection: Codable {
    let label: String
    /// The detector's semantic confidence — "how sure that this is a face". Carried
    /// forward unchanged for as long as the box survives on the tracker.
    let confidence: Float
    /// The tracker's quality score for this frame; nil on a fresh detection.
    /// NOT comparable to `confidence`: it measures how well the box was followed,
    /// not how likely the thing inside it is what we say it is.
    let trackingConfidence: Float?
    let x: Double
    let y: Double
    let width: Double
    let height: Double
    let tracked: Bool

    init(box: CGRect, label: String, confidence: Float, trackingConfidence: Float? = nil) {
        self.label = label
        self.confidence = confidence
        self.trackingConfidence = trackingConfidence
        self.x = Double(box.origin.x)
        self.y = Double(1 - box.origin.y - box.height)
        self.width = Double(box.width)
        self.height = Double(box.height)
        self.tracked = trackingConfidence != nil   // derived, so the two cannot disagree
    }
}

struct Stats: Codable {
    let fps: Double
    let framesSeen: Int
    let detectFrames: Int
    let trackFrames: Int
    let detectEvery: Int
    let confidence: Float
    let uptimeSeconds: Double
    let cameraRunning: Bool
    /// Capture resolution actually in use, e.g. "1280x720".
    let resolution: String
    /// Mean wall time of the last 60 detect / track calls, in ms. Whole-process CPU
    /// cannot say which half of the pipeline is expensive; these can.
    let detectMs: Double
    let trackMs: Double
    /// Set when the most recent frame failed. The key is ABSENT from the JSON when the
    /// last frame was clean (Swift omits nil optionals), so read it as "absent = fine".
    /// Without this, an empty detection list cannot be told apart from a broken one.
    let lastError: String?
}

enum PipelineError: Error, CustomStringConvertible {
    case noCamera
    case cannotAddInput
    case cannotAddOutput

    var description: String {
        switch self {
        case .noCamera: return "no video capture device available"
        case .cannotAddInput: return "capture session rejected the camera input"
        case .cannotAddOutput: return "capture session rejected the video output"
        }
    }
}

final class Pipeline: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate, @unchecked Sendable {
    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "edge-detect.capture")
    private let ciContext = CIContext()
    /// Recreated on every reseed. Vision caps how many trackers one sequence handler
    /// may hold, and slots are only released when the handler goes away — reusing a
    /// single handler for the whole session exhausts the budget within seconds and
    /// tracking then fails permanently. Capture-queue confined; detect() and track()
    /// are serialized by that queue, so it needs no lock.
    private var sequence = VNSequenceRequestHandler()

    /// Run full detection on 1 frame in `detectEvery`; track on the rest.
    /// This is the frame-skip budget — the whole point of the pipeline.
    let detectEvery: Int

    // ponytail: one lock over all shared state. Split per-field only if profiling
    // ever shows the capture queue blocking on an MCP read.
    private let lock = NSLock()
    private var detections: [Detection] = []

    /// A rendered frame paired with the boxes computed from THAT SAME frame.
    ///
    /// These two must travel together. Keeping them in separate fields is what let
    /// snapshots draw frame t's tracker boxes onto frame t-2's pixels: the image only
    /// refreshed on detection frames while the box list was overwritten on every
    /// tracking frame in between. Pairing them makes that mismatch unrepresentable.
    private struct SnapshotFrame {
        let image: CGImage
        let detections: [Detection]
        let frameNumber: Int
        let capturedAt: CFAbsoluteTime
    }
    private var snapshotFrame: SnapshotFrame?
    private var confidenceThreshold: Float = 0.3
    private var framesSeen = 0
    private var detectFrames = 0
    private var trackFrames = 0
    private var frameIntervals: [Double] = []
    private var detectDurations: [Double] = []
    private var trackDurations: [Double] = []
    private var resolution = "not started"
    private var cameraRunning = false
    private var lastFrameAt: CFAbsoluteTime = 0
    private var trackers: [(request: VNTrackObjectRequest, label: String, confidence: Float)] = []
    private var lastError: String?
    private let startedAt = Date()

    /// Vision refuses to allocate beyond its internal tracker limit, so cap what we
    /// seed rather than letting a crowded frame fail the whole batch.
    private static let maxTrackers = 16

    /// The pixel format we ask the capture output for. BGRA, and that is MEASURED.
    ///
    /// The camera is natively `420v`, so the standard advice — request the native
    /// format, let nothing convert — says to ask for `420v`. On this hardware that is
    /// backwards. BGRA is cheaper:
    ///
    ///     420v    24.45 ms CPU/frame        bgra    20.97 ms CPU/frame
    ///
    /// Six alternating 15 s runs, release build, M5, comparable scene complexity
    /// (~1.1 boxes in view). Every `420v` run cost more than every `bgra` run.
    ///
    /// The conversion does not disappear when you ask for the native format — it moves.
    /// AVFoundation converts to BGRA on the image signal processor essentially for
    /// free, while Vision wants an RGB representation, so handing it YUV puts that
    /// conversion on the CPU instead. Requesting "native" trades a free hardware
    /// conversion for a paid software one.
    ///
    /// Kept as a knob rather than a constant because this is a property of the camera
    /// and the OS, not of this code. Re-measure before trusting either default on other
    /// hardware. `EDGE_DETECT_PIXEL_FORMAT=bgra|420f|420v`.
    static var requestedPixelFormat: OSType {
        switch ProcessInfo.processInfo.environment["EDGE_DETECT_PIXEL_FORMAT"]?.lowercased() {
        case "420v": return kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        case "420f": return kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
        default: return kCVPixelFormatType_32BGRA
        }
    }

    private static func fourCC(_ code: OSType) -> String {
        String(bytes: [UInt8(code >> 24 & 255), UInt8(code >> 16 & 255),
                       UInt8(code >> 8 & 255), UInt8(code & 255)], encoding: .ascii) ?? "????"
    }

    /// Minimum tracker quality to keep following a box. Distinct from the client's
    /// detection threshold — the two gate different things and are both applied.
    static let trackingQualityFloor: Float = 0.3

    /// Whether a tracked box survives another frame.
    ///
    /// Both gates apply and they measure different things: `trackingQuality` is how
    /// well the tracker followed the box, `detectorConfidence` is how sure the
    /// detector was about what is in it. Collapsing the two is what made
    /// `set_confidence` silently stop applying to tracked boxes.
    static func survivesTracking(trackingQuality: Float,
                                 detectorConfidence: Float,
                                 threshold: Float) -> Bool {
        trackingQuality >= trackingQualityFloor && detectorConfidence >= threshold
    }

    /// Capture resolution. 1280x720 stays the default until a lower one is measured
    /// to keep detection quality; `EDGE_DETECT_RESOLUTION=640x480|960x540|1280x720`.
    static var requestedPreset: AVCaptureSession.Preset {
        switch ProcessInfo.processInfo.environment["EDGE_DETECT_RESOLUTION"] {
        case "640x480": return .vga640x480
        case "960x540": return .qHD960x540
        default: return .hd1280x720
        }
    }

    private static func appendCapped(_ value: Double, to samples: inout [Double]) {
        samples.append(value)
        if samples.count > 60 { samples.removeFirst() }
    }

    private static func mean(_ samples: [Double]) -> Double {
        samples.isEmpty ? 0 : samples.reduce(0, +) / Double(samples.count)
    }

    init(detectEvery: Int) {
        self.detectEvery = max(1, detectEvery)
        super.init()
    }

    // MARK: - Capture

    func start() throws {
        session.beginConfiguration()
        // The env var is user input: check it before AVFoundation throws on it.
        var preset = Self.requestedPreset
        if !session.canSetSessionPreset(preset) {
            log("resolution preset \(preset.rawValue) unsupported here, using 1280x720")
            preset = .hd1280x720
        }
        session.sessionPreset = preset

        guard let device = AVCaptureDevice.default(for: .video) else { throw PipelineError.noCamera }
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw PipelineError.cannotAddInput }
        session.addInput(input)

        let output = AVCaptureVideoDataOutput()

        // The env var is user input, so check it against what this output actually
        // supports instead of handing AVFoundation a format it will reject.
        var format = Self.requestedPixelFormat
        if !output.availableVideoPixelFormatTypes.contains(format) {
            let fallback = output.availableVideoPixelFormatTypes.first ?? kCVPixelFormatType_32BGRA
            log("pixel format \(Self.fourCC(format)) unsupported here, falling back to "
                + Self.fourCC(fallback))
            format = fallback
        }
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: format]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { throw PipelineError.cannotAddOutput }
        session.addOutput(output)

        session.commitConfiguration()
        session.startRunning()
        let dims = CMVideoFormatDescriptionGetDimensions(device.activeFormat.formatDescription)
        lock.lock()
        // Recorded here, on the thread that owns the session, so stats never has to
        // touch AVCaptureSession from the MCP thread.
        cameraRunning = session.isRunning
        resolution = "\(dims.width)x\(dims.height)"
        lock.unlock()
        log("capture started on \(device.localizedName), pixel format "
            + "\(Self.fourCC(format)), detecting every \(detectEvery) frame(s)")
    }

    func captureOutput(_ output: AVCaptureOutput,
                       didOutput sampleBuffer: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let pixels = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }

        let now = CFAbsoluteTimeGetCurrent()
        lock.lock()
        framesSeen += 1
        let n = framesSeen
        let threshold = confidenceThreshold
        if lastFrameAt > 0 {
            Self.appendCapped(now - lastFrameAt, to: &frameIntervals)
        }
        lastFrameAt = now
        lock.unlock()

        let isDetectFrame = n % detectEvery == 1 || detectEvery == 1
        let started = CFAbsoluteTimeGetCurrent()
        if isDetectFrame {
            detect(pixels, threshold: threshold, frameNumber: n)
        } else {
            track(pixels)
        }
        let ms = (CFAbsoluteTimeGetCurrent() - started) * 1000
        lock.lock()
        if isDetectFrame {
            Self.appendCapped(ms, to: &detectDurations)
        } else {
            Self.appendCapped(ms, to: &trackDurations)
        }
        lock.unlock()
    }

    // MARK: - Detect / track

    private func detect(_ pixels: CVPixelBuffer, threshold: Float, frameNumber: Int) {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixels, orientation: .up)
        let humans = VNDetectHumanRectanglesRequest()
        let animals = VNRecognizeAnimalsRequest()
        let faces = VNDetectFaceRectanglesRequest()

        do {
            try handler.perform([humans, animals, faces])
        } catch {
            // Publish the failure. Returning early would leave the previous frame's
            // boxes in place with no way for a client to know they are stale.
            lock.lock()
            detectFrames += 1
            detections = []
            trackers = []
            lastError = "detection failed: \(error.localizedDescription)"
            lock.unlock()
            log("detection failed: \(error.localizedDescription)")
            return
        }

        var found: [(observation: VNDetectedObjectObservation, label: String, confidence: Float)] = []
        for o in humans.results ?? [] where o.confidence >= threshold {
            found.append((o, "person", o.confidence))
        }
        for o in animals.results ?? [] {
            guard let top = o.labels.first, top.confidence >= threshold else { continue }
            found.append((o, top.identifier, top.confidence))
        }
        for o in faces.results ?? [] where o.confidence >= threshold {
            found.append((o, "face", o.confidence))
        }

        // Highest-confidence first, so a crowded frame keeps the best boxes when capped.
        let kept = found.sorted { $0.confidence > $1.confidence }.prefix(Self.maxTrackers)
        let fresh = kept.map {
            (request: VNTrackObjectRequest(detectedObjectObservation: $0.observation),
             label: $0.label,
             confidence: $0.confidence)
        }
        let boxes = kept.map {
            Detection(box: $0.observation.boundingBox, label: $0.label, confidence: $0.confidence)
        }

        // ponytail: render the snapshot frame only on detect frames (1-in-N), not
        // every frame. Snapshots can be up to N frames stale; that is ~50ms at N=3.
        let source = CIImage(cvPixelBuffer: pixels)
        let image = ciContext.createCGImage(source, from: source.extent)

        // Drop the old handler with the old trackers; the new set gets a clean budget.
        sequence = VNSequenceRequestHandler()

        let paired = image.map {
            SnapshotFrame(image: $0, detections: Array(boxes),
                          frameNumber: frameNumber, capturedAt: CFAbsoluteTimeGetCurrent())
        }

        lock.lock()
        detectFrames += 1
        trackers = Array(fresh)
        detections = Array(boxes)
        lastError = nil
        if let paired { snapshotFrame = paired }
        lock.unlock()
    }

    private func track(_ pixels: CVPixelBuffer) {
        lock.lock()
        let current = trackers
        let threshold = confidenceThreshold
        lock.unlock()

        guard !current.isEmpty else {
            lock.lock(); trackFrames += 1; detections = []; lock.unlock()
            return
        }

        do {
            try sequence.perform(current.map(\.request), on: pixels, orientation: .up)
        } catch {
            // Drop the trackers rather than resuming from a failed sequence; the next
            // detection frame reseeds them cleanly.
            lock.lock()
            trackFrames += 1
            detections = []
            trackers = []
            lastError = "tracking failed: \(error.localizedDescription)"
            lock.unlock()
            log("tracking failed: \(error.localizedDescription)")
            return
        }

        var boxes: [Detection] = []
        var surviving: [(request: VNTrackObjectRequest, label: String, confidence: Float)] = []
        for item in current {
            guard let obs = item.request.results?.first as? VNDetectedObjectObservation else { continue }
            // Two independent gates. Tracker quality decides whether we can still
            // follow the box; the client's threshold applies to the DETECTOR's
            // confidence, which is why it has to be carried along with the tracker.
            guard Self.survivesTracking(trackingQuality: obs.confidence,
                                        detectorConfidence: item.confidence,
                                        threshold: threshold) else { continue }
            item.request.inputObservation = obs   // feed this frame's box into the next
            boxes.append(Detection(box: obs.boundingBox, label: item.label,
                                   confidence: item.confidence,
                                   trackingConfidence: obs.confidence))
            surviving.append(item)
        }

        lock.lock()
        trackFrames += 1
        trackers = surviving
        detections = boxes
        lastError = nil
        lock.unlock()
    }

    // MARK: - Reads (called from the MCP thread)

    func currentDetections() -> [Detection] {
        lock.lock(); defer { lock.unlock() }
        return detections
    }

    func setConfidence(_ value: Float) {
        lock.lock(); confidenceThreshold = value; lock.unlock()
    }

    func currentStats() -> Stats {
        lock.lock(); defer { lock.unlock() }
        let mean = Self.mean(frameIntervals)
        return Stats(fps: mean > 0 ? 1 / mean : 0,
                     framesSeen: framesSeen,
                     detectFrames: detectFrames,
                     trackFrames: trackFrames,
                     detectEvery: detectEvery,
                     confidence: confidenceThreshold,
                     uptimeSeconds: Date().timeIntervalSince(startedAt),
                     cameraRunning: cameraRunning,
                     resolution: resolution,
                     detectMs: Self.mean(detectDurations),
                     trackMs: Self.mean(trackDurations),
                     lastError: lastError)
    }

    /// The "display": latest frame with boxes burned in, as JPEG.
    /// The most recent DETECTION frame with its own boxes burned in, plus how stale it
    /// is. Deliberately not the newest frame: tracking frames are not rendered, so this
    /// lags by up to `detectEvery` frames. Callers are told the age rather than being
    /// left to assume it is live.
    func annotatedSnapshot(quality: Double = 0.8)
        -> (jpeg: Data, frameNumber: Int, ageSeconds: Double, boxes: Int)? {
        lock.lock()
        let frame = snapshotFrame
        lock.unlock()
        guard let frame else { return nil }
        let image = frame.image
        let boxes = frame.detections

        let w = image.width, h = image.height
        guard let ctx = CGContext(data: nil, width: w, height: h,
                                  bitsPerComponent: 8, bytesPerRow: 0,
                                  space: CGColorSpaceCreateDeviceRGB(),
                                  bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return nil }

        ctx.draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        ctx.setLineWidth(max(2, CGFloat(w) / 320))

        for d in boxes {
            // back to bottom-left for CoreGraphics
            let rect = CGRect(x: d.x * Double(w),
                              y: (1 - d.y - d.height) * Double(h),
                              width: d.width * Double(w),
                              height: d.height * Double(h))
            // Snapshots only ever carry detection-frame boxes today, so the amber branch
            // is unreachable from annotatedSnapshot. Kept so this stays correct if it is
            // ever handed a tracked box.
            ctx.setStrokeColor(d.tracked
                ? CGColor(red: 1, green: 0.72, blue: 0, alpha: 1)      // amber = tracked
                : CGColor(red: 0, green: 0.95, blue: 0.45, alpha: 1))  // green = fresh detection
            ctx.stroke(rect)
            draw("\(d.label) \(Int(d.confidence * 100))%",
                 at: CGPoint(x: rect.minX, y: rect.maxY + 6), in: ctx, frameWidth: w)
        }

        guard let out = ctx.makeImage() else { return nil }
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(
            data, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, out,
            [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        guard CGImageDestinationFinalize(dest) else { return nil }
        return (jpeg: data as Data,
                frameNumber: frame.frameNumber,
                ageSeconds: CFAbsoluteTimeGetCurrent() - frame.capturedAt,
                boxes: boxes.count)
    }

    private func draw(_ text: String, at point: CGPoint, in ctx: CGContext, frameWidth: Int) {
        let font = CTFontCreateWithName("Menlo" as CFString, max(12, CGFloat(frameWidth) / 45), nil)
        let line = CTLineCreateWithAttributedString(NSAttributedString(
            string: text,
            attributes: [
                NSAttributedString.Key(kCTFontAttributeName as String): font,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String):
                    CGColor(red: 1, green: 1, blue: 1, alpha: 1),
            ]))
        ctx.textPosition = point
        CTLineDraw(line, ctx)
    }
}
