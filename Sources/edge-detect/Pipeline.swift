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
    let confidence: Float
    let x: Double
    let y: Double
    let width: Double
    let height: Double
    let tracked: Bool

    init(box: CGRect, label: String, confidence: Float, tracked: Bool) {
        self.label = label
        self.confidence = confidence
        self.x = Double(box.origin.x)
        self.y = Double(1 - box.origin.y - box.height)
        self.width = Double(box.width)
        self.height = Double(box.height)
        self.tracked = tracked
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
    private let sequence = VNSequenceRequestHandler()

    /// Run full detection on 1 frame in `detectEvery`; track on the rest.
    /// This is the frame-skip budget — the whole point of the pipeline.
    let detectEvery: Int

    // ponytail: one lock over all shared state. Split per-field only if profiling
    // ever shows the capture queue blocking on an MCP read.
    private let lock = NSLock()
    private var detections: [Detection] = []
    private var latestImage: CGImage?
    private var confidenceThreshold: Float = 0.3
    private var framesSeen = 0
    private var detectFrames = 0
    private var trackFrames = 0
    private var frameIntervals: [Double] = []
    private var lastFrameAt: CFAbsoluteTime = 0
    private var trackers: [(request: VNTrackObjectRequest, label: String)] = []
    private let startedAt = Date()

    init(detectEvery: Int) {
        self.detectEvery = max(1, detectEvery)
        super.init()
    }

    // MARK: - Capture

    func start() throws {
        session.beginConfiguration()
        session.sessionPreset = .hd1280x720

        guard let device = AVCaptureDevice.default(for: .video) else { throw PipelineError.noCamera }
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else { throw PipelineError.cannotAddInput }
        session.addInput(input)

        let output = AVCaptureVideoDataOutput()
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        output.alwaysDiscardsLateVideoFrames = true
        output.setSampleBufferDelegate(self, queue: queue)
        guard session.canAddOutput(output) else { throw PipelineError.cannotAddOutput }
        session.addOutput(output)

        session.commitConfiguration()
        session.startRunning()
        log("capture started on \(device.localizedName), detecting every \(detectEvery) frame(s)")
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
            frameIntervals.append(now - lastFrameAt)
            if frameIntervals.count > 60 { frameIntervals.removeFirst() }
        }
        lastFrameAt = now
        lock.unlock()

        if n % detectEvery == 1 || detectEvery == 1 {
            detect(pixels, threshold: threshold)
        } else {
            track(pixels)
        }
    }

    // MARK: - Detect / track

    private func detect(_ pixels: CVPixelBuffer, threshold: Float) {
        let handler = VNImageRequestHandler(cvPixelBuffer: pixels, orientation: .up)
        let humans = VNDetectHumanRectanglesRequest()
        let animals = VNRecognizeAnimalsRequest()
        let faces = VNDetectFaceRectanglesRequest()

        do {
            try handler.perform([humans, animals, faces])
        } catch {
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

        let fresh = found.map {
            (request: VNTrackObjectRequest(detectedObjectObservation: $0.observation), label: $0.label)
        }
        let boxes = found.map {
            Detection(box: $0.observation.boundingBox, label: $0.label,
                      confidence: $0.confidence, tracked: false)
        }

        // ponytail: render the snapshot frame only on detect frames (1-in-N), not
        // every frame. Snapshots can be up to N frames stale; that is ~50ms at N=3.
        let image = ciContext.createCGImage(CIImage(cvPixelBuffer: pixels),
                                            from: CIImage(cvPixelBuffer: pixels).extent)

        lock.lock()
        detectFrames += 1
        trackers = fresh
        detections = boxes
        if let image { latestImage = image }
        lock.unlock()
    }

    private func track(_ pixels: CVPixelBuffer) {
        lock.lock()
        let current = trackers
        lock.unlock()

        guard !current.isEmpty else {
            lock.lock(); trackFrames += 1; detections = []; lock.unlock()
            return
        }

        do {
            try sequence.perform(current.map(\.request), on: pixels, orientation: .up)
        } catch {
            log("tracking failed: \(error.localizedDescription)")
            return
        }

        var boxes: [Detection] = []
        var surviving: [(request: VNTrackObjectRequest, label: String)] = []
        for item in current {
            guard let obs = item.request.results?.first as? VNDetectedObjectObservation,
                  obs.confidence > 0.3 else { continue }
            item.request.inputObservation = obs   // feed this frame's box into the next
            boxes.append(Detection(box: obs.boundingBox, label: item.label,
                                   confidence: obs.confidence, tracked: true))
            surviving.append(item)
        }

        lock.lock()
        trackFrames += 1
        trackers = surviving
        detections = boxes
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
        let mean = frameIntervals.isEmpty
            ? 0
            : frameIntervals.reduce(0, +) / Double(frameIntervals.count)
        return Stats(fps: mean > 0 ? 1 / mean : 0,
                     framesSeen: framesSeen,
                     detectFrames: detectFrames,
                     trackFrames: trackFrames,
                     detectEvery: detectEvery,
                     confidence: confidenceThreshold,
                     uptimeSeconds: Date().timeIntervalSince(startedAt),
                     cameraRunning: session.isRunning)
    }

    /// The "display": latest frame with boxes burned in, as JPEG.
    func annotatedJPEG(quality: Double = 0.8) -> Data? {
        lock.lock()
        let image = latestImage
        let boxes = detections
        lock.unlock()
        guard let image else { return nil }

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
        return data as Data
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
