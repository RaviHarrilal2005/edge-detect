# edge-detect

Real-time object detection on macOS, served over [MCP](https://modelcontextprotocol.io).

A headless Swift binary that reads the camera, detects people, faces and animals with
Apple's Vision framework, follows them between detections with `VNTrackObjectRequest`,
and exposes the results to any MCP client (Claude Code, Codex, ...) over stdio.

```
camera (AVFoundation, BGRA)
  └─ serial capture queue ── 1 frame in N: Vision detect (humans, animals, faces) ─┐
                         └── other frames: VNTrackObjectRequest (reseeded per detect)┤
                                                                                     ▼
                                                     shared state (one NSLock)
                                                                                     ▲
MCP client ⇄ stdio JSON-RPC (own thread) ── get_detections / snapshot / stats / set_confidence
```

## Build and run

Requires macOS 14+ and Xcode (Swift 6 toolchain).

```sh
swift build -c release
.build/release/edge-detect --selfcheck   # geometry + gating checks, no camera needed
```

The first real run asks for camera access. Grant it to the app that launches the
binary (your terminal, or the MCP client).

Register it with Claude Code:

```sh
claude mcp add edge-detect -- "$PWD/.build/release/edge-detect"
```

## MCP tools

| Tool | Returns |
| --- | --- |
| `get_detections` | Current boxes: label, detector confidence, normalized top-left `x/y/width/height`, and whether the box is a fresh detection or tracked (with the tracker's own quality score). |
| `snapshot` | JPEG of the latest detection frame with its own boxes drawn on it, plus its age. |
| `set_confidence` | Minimum detector confidence (0-1) a box needs to be reported. Applies to tracked boxes too. |
| `stats` | FPS, frame counts, detect/track split, mean detect and track time (ms), resolution, last error. |

## Configuration

| Env var | Default | Notes |
| --- | --- | --- |
| `EDGE_DETECT_EVERY` | `3` | Run full detection on 1 frame in N, track on the rest. |
| `EDGE_DETECT_PIXEL_FORMAT` | `bgra` | `bgra`, `420v` or `420f`. BGRA was measured cheaper (21.0 vs 24.5 ms CPU/frame on an M5) because AVFoundation converts YUV on the image signal processor, while Vision would otherwise do it on the CPU. |
| `EDGE_DETECT_RESOLUTION` | `1280x720` | `640x480`, `960x540` or `1280x720`. Compare `detectMs` in `stats` against detection quality before lowering it. |

## Design notes

- **Serial capture queue on purpose.** The Vision tracker is stateful across frames,
  so frames must be processed in order. Late frames are dropped
  (`alwaysDiscardsLateVideoFrames`) instead of queued, so output never lags behind.
- **Two separate confidence gates.** Tracker quality decides whether a box can still
  be followed. The client's threshold applies to the detector's confidence, which is
  carried along with each tracker.
- **Snapshots are honest about staleness.** Each snapshot image is stored together
  with the boxes from that same frame, and the reply states its age.
- **Throughput is capped by the camera.** The built-in MacBook camera tops out at
  30 fps on every format; the pipeline keeps up with it.

## Roadmap

- Windows port (the original C++/OpenCV/ONNX Runtime/CUDA design fits there).
