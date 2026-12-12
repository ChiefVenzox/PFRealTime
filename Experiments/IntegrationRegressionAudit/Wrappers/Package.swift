// swift-tools-version: 6.4
import PackageDescription

let package = Package(
    name: "PFRegressionWrappers",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "pfregressionneutral", targets: ["Neutral"]),
        .executable(name: "pfregressionstate", targets: ["StateOnly"]),
        .executable(name: "pfregressioncrypto", targets: ["CryptoOnly"]),
    ],
    dependencies: [
        .package(path: "../../../Integrations/PFControlPlane/.build/checkouts/SwiftState"),
        .package(path: "../../../Integrations/PFControlPlane/Vendor/SwiftCryptEngine"),
    ],
    targets: [
        .target(name: "WrapperCore"),
        .executableTarget(name: "Neutral", dependencies: ["WrapperCore"]),
        .executableTarget(name: "StateOnly", dependencies: ["WrapperCore", .product(name: "SwiftState", package: "SwiftState")]),
        .executableTarget(name: "CryptoOnly", dependencies: ["WrapperCore", .product(name: "SwiftCryptEngine", package: "SwiftCryptEngine")]),
    ]
)
