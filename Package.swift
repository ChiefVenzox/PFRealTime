// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "PFRealTime",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "PFCore", targets: ["PFCore"]),
        .library(name: "PFByteEngine", targets: ["PFByteEngine"]),
        .library(name: "PFNeural", targets: ["PFNeural"]),
        .library(name: "PFTraining", targets: ["PFTraining"]),
        .library(name: "PFRuntime", targets: ["PFRuntime"]),
        .library(name: "PFGrowth", targets: ["PFGrowth"]),
        .library(name: "PFBenchmark", targets: ["PFBenchmark"]),
        .executable(name: "pfcli", targets: ["PFCLI"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.31.1"..."0.31.6"),
    ],
    targets: [
        // Core binary protocol, ring buffers, runtime config
        .target(
            name: "PFCore",
            dependencies: [],
            path: "Sources/PFCore"
        ),

        // Byte-level lossless encoder, incremental UTF-8 FSM, byte embeddings
        .target(
            name: "PFByteEngine",
            dependencies: [
                "PFCore",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/PFByteEngine"
        ),

        // Custom stateful neural architecture, temporal gate, memory cell, output projection
        .target(
            name: "PFNeural",
            dependencies: [
                "PFCore",
                "PFByteEngine",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/PFNeural",
            exclude: ["PFMetalAssociativeScan.metal"]
        ),

        // Native dataset engine, cross-entropy loss, AdamW, TBPTT training loop
        .target(
            name: "PFTraining",
            dependencies: [
                "PFCore",
                "PFByteEngine",
                "PFNeural",
                "PFRuntime",
                "PFGrowth",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/PFTraining"
        ),

        // Real-time runtime, persistent state manager, sampling engine, rollback
        .target(
            name: "PFRuntime",
            dependencies: [
                "PFCore",
                "PFByteEngine",
                "PFNeural",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/PFRuntime"
        ),

        // Model expansion and weight migration
        .target(
            name: "PFGrowth",
            dependencies: [
                "PFCore",
                "PFByteEngine",
                "PFNeural",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Sources/PFGrowth"
        ),

        // Benchmark harness
        .target(
            name: "PFBenchmark",
            dependencies: [
                "PFCore",
                "PFByteEngine",
                "PFNeural",
                "PFRuntime",
                "PFTraining",
                .product(name: "MLX", package: "mlx-swift"),
            ],
            path: "Sources/PFBenchmark"
        ),

        // Interactive CLI and verification tooling
        .executableTarget(
            name: "PFCLI",
            dependencies: [
                "PFCore",
                "PFByteEngine",
                "PFNeural",
                "PFTraining",
                "PFRuntime",
                "PFGrowth",
                "PFBenchmark",
            ],
            path: "Sources/PFCLI"
        ),

        // Unit & Integration Tests
        .testTarget(
            name: "PFCoreTests",
            dependencies: ["PFCore"],
            path: "Tests/PFCoreTests"
        ),
        .testTarget(
            name: "PFByteEngineTests",
            dependencies: ["PFCore", "PFByteEngine"],
            path: "Tests/PFByteEngineTests"
        ),
        .testTarget(
            name: "PFNeuralTests",
            dependencies: ["PFCore", "PFByteEngine", "PFNeural", "PFTraining", "PFBenchmark", "PFRuntime"],
            path: "Tests/PFNeuralTests"
        ),
        .testTarget(
            name: "PFTrainingTests",
            dependencies: ["PFCore", "PFByteEngine", "PFNeural", "PFTraining", "PFRuntime", "PFGrowth", "PFBenchmark"],
            path: "Tests/PFTrainingTests"
        ),
        .testTarget(
            name: "PFRuntimeTests",
            dependencies: ["PFCore", "PFByteEngine", "PFNeural", "PFRuntime"],
            path: "Tests/PFRuntimeTests"
        ),
    ]
)
