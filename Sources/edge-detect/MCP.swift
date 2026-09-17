import Foundation

/// stdout carries the JSON-RPC stream and nothing else — all logging goes to stderr.
func log(_ message: String) {
    FileHandle.standardError.write(Data("[edge-detect] \(message)\n".utf8))
}

/// Minimal MCP server over stdio: initialize, tools/list, tools/call, ping.
// ponytail: hand-rolled rather than pulling the Swift MCP SDK. The surface is four
// methods of line-delimited JSON-RPC; a dependency here buys a version fight with
// the Swift 6 toolchain and little else. Swap it in if we need sampling or resources.
final class MCPServer {
    private let pipeline: Pipeline
    private let stdout = FileHandle.standardOutput

    init(pipeline: Pipeline) { self.pipeline = pipeline }

    func run() {
        log("MCP server ready on stdio")
        while let line = readLine(strippingNewline: true) {
            guard !line.isEmpty,
                  let data = line.data(using: .utf8),
                  let message = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
            else { continue }
            handle(message)
        }
        log("stdin closed, exiting")
    }

    private func handle(_ message: [String: Any]) {
        let method = message["method"] as? String ?? ""
        let id = message["id"]

        switch method {
        case "initialize":
            reply(id, [
                "protocolVersion": "2024-11-05",
                "capabilities": ["tools": ["listChanged": false]],
                "serverInfo": ["name": "edge-detect", "version": "0.1.0"],
            ])
        case "tools/list":
            reply(id, ["tools": Self.tools])
        case "tools/call":
            call(message["params"] as? [String: Any] ?? [:], id: id)
        case "ping":
            reply(id, [:])
        case let m where m.hasPrefix("notifications/"):
            break  // notifications take no response
        default:
            fail(id, code: -32601, message: "unknown method: \(method)")
        }
    }

    private func call(_ params: [String: Any], id: Any?) {
        let name = params["name"] as? String ?? ""
        let arguments = params["arguments"] as? [String: Any] ?? [:]

        switch name {
        case "get_detections":
            reply(id, text(encode(pipeline.currentDetections())))

        case "stats":
            reply(id, text(encode(pipeline.currentStats())))

        case "set_confidence":
            // Trust boundary: this arrives from a client, so it gets validated.
            guard let threshold = arguments["threshold"] as? Double else {
                reply(id, text("error: 'threshold' must be a number", isError: true)); return
            }
            guard threshold >= 0, threshold <= 1 else {
                reply(id, text("error: 'threshold' must be between 0 and 1, got \(threshold)",
                               isError: true)); return
            }
            pipeline.setConfidence(Float(threshold))
            reply(id, text("confidence threshold set to \(threshold)"))

        case "snapshot":
            guard let snap = pipeline.annotatedSnapshot() else {
                reply(id, text("no frame captured yet — is the camera running?", isError: true)); return
            }
            // Ship the age alongside the pixels. The boxes drawn here always come from
            // this exact frame, but this frame is not the newest one.
            reply(id, ["content": [
                ["type": "image",
                 "data": snap.jpeg.base64EncodedString(),
                 "mimeType": "image/jpeg"],
                ["type": "text", "text": String(
                    format: "Frame %d, %.0f ms old, %d box(es). Boxes and pixels are from "
                          + "this same frame. Only detection frames are rendered (1 in %d), "
                          + "so this trails the live feed by design — call get_detections "
                          + "for the current boxes.",
                    snap.frameNumber, snap.ageSeconds * 1000, snap.boxes, pipeline.detectEvery)],
            ]])

        default:
            fail(id, code: -32602, message: "unknown tool: \(name)")
        }
    }

    // MARK: - Wire format

    private static let tools: [[String: Any]] = [
        [
            "name": "get_detections",
            "description": "Current objects in view: label, confidence, normalized top-left box, and whether the box came from a fresh detection or the tracker.",
            "inputSchema": ["type": "object", "properties": [:] as [String: Any]],
        ],
        [
            "name": "snapshot",
            "description": "The most recent DETECTION frame as a JPEG with its own bounding boxes drawn on it, in green. Only detection frames are rendered, so snapshot boxes are always fresh detections, never tracked ones. Trails the live feed by up to a few frames; the reply states the exact age. For current boxes, including tracked ones, use get_detections.",
            "inputSchema": ["type": "object", "properties": [:] as [String: Any]],
        ],
        [
            "name": "set_confidence",
            "description": "Set the minimum confidence (0-1) a detection needs to be reported.",
            "inputSchema": [
                "type": "object",
                "properties": ["threshold": [
                    "type": "number",
                    "description": "Minimum confidence, 0 to 1.",
                    "minimum": 0, "maximum": 1,
                ]],
                "required": ["threshold"],
            ],
        ],
        [
            "name": "stats",
            "description": "Throughput: measured FPS, frames seen, detect-vs-track split, uptime.",
            "inputSchema": ["type": "object", "properties": [:] as [String: Any]],
        ],
    ]

    private func encode<T: Encodable>(_ value: T) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(value), let string = String(data: data, encoding: .utf8)
        else { return "{}" }
        return string
    }

    private func text(_ body: String, isError: Bool = false) -> [String: Any] {
        ["content": [["type": "text", "text": body]], "isError": isError]
    }

    private func reply(_ id: Any?, _ result: [String: Any]) {
        guard let id else { return }
        send(["jsonrpc": "2.0", "id": id, "result": result])
    }

    private func fail(_ id: Any?, code: Int, message: String) {
        guard let id else { return }
        send(["jsonrpc": "2.0", "id": id, "error": ["code": code, "message": message]])
    }

    private func send(_ object: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: object,
                                                     options: [.withoutEscapingSlashes]) else { return }
        stdout.write(data)
        stdout.write(Data([0x0a]))
    }
}
