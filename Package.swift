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
        .executable(name: "pfphase27audit", targets: ["PFPhase27AuditCLI"]),
        .executable(name: "pfphase28math", targets: ["PFPhase28MathCLI"]),
        .executable(name: "pfphase28ar1", targets: ["PFPhase28AR1CLI"]),
        .executable(name: "pfphase29", targets: ["PFPhase29CLI"]),
        .executable(name: "pfphase29ar1", targets: ["PFPhase29AR1CLI"]),
        .executable(name: "pfphase29ar2", targets: ["PFPhase29AR2CLI"]),
        .executable(name: "pfphase29ar3", targets: ["PFPhase29AR3CLI"]),
        .executable(name: "pfphase29ar4", targets: ["PFPhase29AR4CLI"]),
        .executable(name: "pfregressionaudit", targets: ["PFRegressionAuditCLI"]),
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.31.1"..."0.31.6"),
        .package(url: "https://github.com/apple/swift-argument-parser", from: "1.8.2"),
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
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "Sources/PFCLI"
        ),

        .executableTarget(
            name: "PFPhase27AuditCLI",
            dependencies: [
                "PFCore", "PFByteEngine", "PFNeural", "PFTraining",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Experiments/Phase27/Sources"
        ),

        .executableTarget(
            name: "PFPhase28MathCLI",
            dependencies: [
                "PFCore", "PFByteEngine", "PFNeural", "PFTraining",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Experiments/Phase28/Sources"
        ),

        .executableTarget(
            name: "PFPhase28AR1CLI",
            dependencies: [
                "PFCore", "PFByteEngine", "PFNeural", "PFTraining",
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "Experiments/Phase28AR1/Sources"
        ),

        .executableTarget(
            name: "PFPhase29CLI",
            dependencies: ["PFCore", "PFByteEngine", "PFNeural", "PFTraining",
                           .product(name: "MLX", package: "mlx-swift"),
                           .product(name: "MLXRandom", package: "mlx-swift")],
            path: "Experiments/Phase29/Sources"
        ),
        .executableTarget(
            name: "PFPhase29AR1CLI",
            dependencies: ["PFCore", "PFByteEngine", "PFNeural", "PFTraining",
                           .product(name: "MLX", package: "mlx-swift"),
                           .product(name: "MLXRandom", package: "mlx-swift")],
            path: "Experiments/Phase29AR1/Sources"
        ),
        .executableTarget(
            name: "PFPhase29AR2CLI",
            dependencies: ["PFCore", "PFByteEngine", "PFNeural", "PFTraining",
                           .product(name: "MLX", package: "mlx-swift"),
                           .product(name: "MLXRandom", package: "mlx-swift")],
            path: "Experiments/Phase29AR2/Sources"
        ),
        .executableTarget(
            name: "PFPhase29AR3CLI",
            dependencies: ["PFCore", "PFByteEngine", "PFNeural", "PFTraining",
                           .product(name: "MLX", package: "mlx-swift"),
                           .product(name: "MLXRandom", package: "mlx-swift")],
            path: "Experiments/Phase29AR3/Sources"
        ),
        .executableTarget(
            name: "PFPhase29AR4CLI",
            dependencies: ["PFCore", "PFByteEngine", "PFNeural", "PFTraining",
                           .product(name: "MLX", package: "mlx-swift"),
                           .product(name: "MLXRandom", package: "mlx-swift")],
            path: "Experiments/Phase29AR4/Sources"
        ),
        .executableTarget(
            name: "PFRegressionAuditCLI",
            dependencies: ["PFCore", "PFByteEngine", "PFNeural", "PFTraining",
                           .product(name: "MLX", package: "mlx-swift"),
                           .product(name: "MLXRandom", package: "mlx-swift")],
            path: "Experiments/IntegrationRegressionAudit/Sources"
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
        .testTarget(
            name: "PFCLITests",
            dependencies: [
                "PFCLI",
                "PFCore",
                "PFTraining",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ],
            path: "Tests/PFCLITests"
        ),
    ]
)
