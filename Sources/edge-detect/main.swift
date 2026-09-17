import AVFoundation
import Foundation

/// Geometry and wire-format check that needs no camera: `edge-detect --selfcheck`.
/// Uses precondition, not assert, so it still fires in a release build.
func selfCheck() {
    // Vision hands back bottom-left boxes; Detection must report top-left.
    let d = Detection(box: CGRect(x: 0.25, y: 0.10, width: 0.5, height: 0.20),
                      label: "person", confidence: 0.9, tracked: false)
    precondition(abs(d.x - 0.25) < 1e-9, "x passes through unchanged, got \(d.x)")
    precondition(abs(d.y - 0.70) < 1e-9, "y flips to 1-0.10-0.20=0.70, got \(d.y)")
    precondition(abs(d.width - 0.5) < 1e-9, "width unchanged")
    precondition(abs(d.height - 0.20) < 1e-9, "height unchanged")

    // A full-frame box stays full-frame through the flip.
    let full = Detection(box: CGRect(x: 0, y: 0, width: 1, height: 1),
                         label: "frame", confidence: 1, tracked: true)
    precondition(full.y == 0, "full-frame box maps to y=0, got \(full.y)")

    // The flip is its own inverse — the drawing code in annotatedJPEG relies on this.
    precondition(abs((1 - d.y - d.height) - 0.10) < 1e-9, "flip must round-trip")

    // Detections must survive the trip to JSON the client actually reads.
    let json = try! JSONSerialization.jsonObject(with: JSONEncoder().encode([d])) as! [[String: Any]]
    precondition(json.count == 1, "one detection encodes to one object")
    precondition(json[0]["label"] as? String == "person", "label survives encoding")
    precondition(json[0]["tracked"] as? Bool == false, "tracked flag survives encoding")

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
