// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "PFControlPlane",
    platforms: [.macOS(.v14)],
    products: [
        .library(name: "PFControlPlane", targets: ["PFControlPlane"]),
        .executable(name: "pfcontrol", targets: ["PFControlCLI"]),
    ],
    dependencies: [
        // Pinned source snapshot with macOS 14 availability corrections; see Vendor/README.md.
        .package(path: "Vendor/SwiftCryptEngine"),
        .package(url: "https://github.com/ChiefVenzox/SwiftState.git", revision: "54de81b6d75037e333958fca98a508298bc9c37b"),
    ],
    targets: [
        .target(name: "PFControlPlane", dependencies: [
            .product(name: "SwiftCryptEngine", package: "SwiftCryptEngine"),
            .product(name: "SwiftState", package: "SwiftState"),
        ]),
        .executableTarget(name: "PFControlCLI", dependencies: ["PFControlPlane"]),
        .testTarget(name: "PFControlPlaneTests", dependencies: ["PFControlPlane"]),
    ]
)
