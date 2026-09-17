import AVFoundation
import Foundation

/// Geometry and wire-format check that needs no camera: `edge-detect --selfcheck`.
/// Uses precondition, not assert, so it still fires in a release build.
func selfCheck() {
    // Vision hands back bottom-left boxes; Detection must report top-left.
    let d = Detection(box: CGRect(x: 0.25, y: 0.10, width: 0.5, height: 0.20),
                      label: "person", confidence: 0.9)
    precondition(abs(d.x - 0.25) < 1e-9, "x passes through unchanged, got \(d.x)")
    precondition(abs(d.y - 0.70) < 1e-9, "y flips to 1-0.10-0.20=0.70, got \(d.y)")
    precondition(abs(d.width - 0.5) < 1e-9, "width unchanged")
    precondition(abs(d.height - 0.20) < 1e-9, "height unchanged")

    // A full-frame box stays full-frame through the flip.
    let full = Detection(box: CGRect(x: 0, y: 0, width: 1, height: 1),
                         label: "frame", confidence: 1, trackingConfidence: 0.5)
    precondition(full.y == 0, "full-frame box maps to y=0, got \(full.y)")

    // The flip is its own inverse — the drawing code in annotatedJPEG relies on this.
    precondition(abs((1 - d.y - d.height) - 0.10) < 1e-9, "flip must round-trip")

    // Detections must survive the trip to JSON the client actually reads.
    let json = try! JSONSerialization.jsonObject(with: JSONEncoder().encode([d])) as! [[String: Any]]
    precondition(json.count == 1, "one detection encodes to one object")
    precondition(json[0]["label"] as? String == "person", "label survives encoding")
    precondition(json[0]["tracked"] as? Bool == false, "tracked flag survives encoding")

    // A tracked box reports TWO different scores. Collapsing them is what made
    // set_confidence silently stop applying to tracked boxes.
    let tracked = Detection(box: CGRect(x: 0.1, y: 0.1, width: 0.2, height: 0.2),
                            label: "face", confidence: 0.91, trackingConfidence: 0.42)
    precondition(tracked.tracked, "a box carrying tracker quality is a tracked box")
    precondition(tracked.confidence == 0.91, "detector confidence survives tracking unchanged")
    precondition(tracked.trackingConfidence == 0.42, "tracker quality is reported separately")

    // A fresh detection has no tracker quality at all, and must not claim to.
    precondition(!d.tracked, "a box with no tracker quality is a fresh detection")
    precondition(d.trackingConfidence == nil, "fresh detections carry no tracking score")

    // Whether a box is tracked is derived from the score, so the two cannot drift apart.
    let encoded = try! JSONSerialization.jsonObject(
        with: JSONEncoder().encode([tracked])) as! [[String: Any]]
    precondition(encoded[0]["tracked"] as? Bool == true, "tracked flag derives from the score")
    precondition(abs((encoded[0]["trackingConfidence"] as! Double) - 0.42) < 1e-6,
                 "tracking score survives encoding")

    // The gate that had the bug. Before the fix, tracker quality was compared against
    // a hardcoded 0.3 and the client's threshold was never consulted at all.
    let floor = Pipeline.trackingQualityFloor
    precondition(Pipeline.survivesTracking(trackingQuality: 0.9,
                                           detectorConfidence: 0.8, threshold: 0.3),
                 "good tracking + confident detection under the threshold survives")
    precondition(!Pipeline.survivesTracking(trackingQuality: 0.9,
                                            detectorConfidence: 0.4, threshold: 0.8),
                 "THE BUG: a well-tracked box must still drop when the client raises "
                 + "the threshold above the detector's confidence")
    precondition(!Pipeline.survivesTracking(trackingQuality: 0.1,
                                            detectorConfidence: 0.99, threshold: 0.3),
                 "a confidently-detected box still drops once tracking quality collapses")
    precondition(Pipeline.survivesTracking(trackingQuality: floor,
                                           detectorConfidence: 0.5, threshold: 0.5),
                 "both gates are inclusive at the boundary")
    precondition(!Pipeline.survivesTracking(trackingQuality: floor.nextDown,
                                            detectorConfidence: 0.5, threshold: 0.5),
                 "just under the tracking floor drops")

    print("selfcheck OK")
}

if CommandLine.arguments.contains("--selfcheck") {
    selfCheck()
    exit(0)
}

let detectEvery = Int(ProcessInfo.processInfo.environment["EDGE_DETECT_EVERY"] ?? "") ?? 3
let pipeline = Pipeline(detectEvery: detectEvery)

func startCapture() {
    do {
        try pipeline.start()
    } catch {
        log("could not start capture: \(error)")
    }
}

switch AVCaptureDevice.authorizationStatus(for: .video) {
case .authorized:
    log("camera already authorized")
    startCapture()
case .notDetermined:
    log("requesting camera access...")
    AVCaptureDevice.requestAccess(for: .video) { granted in
        if granted {
            startCapture()
        } else {
            log("camera access denied by the user")
        }
    }
case .denied, .restricted:
    log("camera access denied — grant it in System Settings > Privacy & Security > Camera")
@unknown default:
    log("unknown camera authorization state")
}

// The stdio loop runs off the main thread on purpose: AVFoundation delivers the
// TCC authorization callback via the main run loop, so blocking main in readLine()
// silently prevents the camera from ever starting.
let server = MCPServer(pipeline: pipeline)
Thread.detachNewThread {
    server.run()
    exit(0)
}
dispatchMain()
