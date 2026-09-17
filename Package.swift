// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "edge-detect",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(
            name: "edge-detect",
            exclude: ["Info.plist"],
            swiftSettings: [.swiftLanguageMode(.v5)],
            // Camera access needs NSCameraUsageDescription inside the binary itself;
            // a bare SwiftPM executable has no bundle to carry one.
            linkerSettings: [.unsafeFlags([
                "-Xlinker", "-sectcreate",
                "-Xlinker", "__TEXT",
                "-Xlinker", "__info_plist",
                "-Xlinker", "Sources/edge-detect/Info.plist",
            ])]
        )
    ]
)
