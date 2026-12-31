// swift-tools-version: 6.0
import PackageDescription

let experimentDependencies: [Target.Dependency] = [
    .product(name: "PFCore", package: "PFRealTime"),
    .product(name: "PFByteEngine", package: "PFRealTime"),
    .product(name: "PFNeural", package: "PFRealTime"),
    .product(name: "PFTraining", package: "PFRealTime"),
    .product(name: "MLX", package: "mlx-swift"),
    .product(name: "MLXRandom", package: "mlx-swift"),
]

let package = Package(
    name: "PFExperiments",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .executable(name: "pfresearch", targets: ["PFResearchCLI"]),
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
        .package(path: ".."),
        .package(url: "https://github.com/ml-explore/mlx-swift", "0.31.1"..."0.31.6"),
    ],
    targets: [
        .executableTarget(
            name: "PFResearchCLI",
            dependencies: [
                .product(name: "PFCore", package: "PFRealTime"),
                .product(name: "PFByteEngine", package: "PFRealTime"),
                .product(name: "PFNeural", package: "PFRealTime"),
                .product(name: "PFTraining", package: "PFRealTime"),
                .product(name: "PFRuntime", package: "PFRealTime"),
                .product(name: "PFGrowth", package: "PFRealTime"),
                .product(name: "PFBenchmark", package: "PFRealTime"),
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXRandom", package: "mlx-swift"),
            ],
            path: "PFResearchCLI/Sources"
        ),
        .executableTarget(
            name: "PFPhase27AuditCLI",
            dependencies: experimentDependencies,
            path: "Phase27/Sources"
        ),
        .executableTarget(
            name: "PFPhase28MathCLI",
            dependencies: experimentDependencies,
            path: "Phase28/Sources"
        ),
        .executableTarget(
            name: "PFPhase28AR1CLI",
            dependencies: experimentDependencies,
            path: "Phase28AR1/Sources"
        ),
        .executableTarget(
            name: "PFPhase29CLI",
            dependencies: experimentDependencies,
            path: "Phase29/Sources"
        ),
        .executableTarget(
            name: "PFPhase29AR1CLI",
            dependencies: experimentDependencies,
            path: "Phase29AR1/Sources"
        ),
        .executableTarget(
            name: "PFPhase29AR2CLI",
            dependencies: experimentDependencies,
            path: "Phase29AR2/Sources"
        ),
        .executableTarget(
            name: "PFPhase29AR3CLI",
            dependencies: experimentDependencies,
            path: "Phase29AR3/Sources"
        ),
        .executableTarget(
            name: "PFPhase29AR4CLI",
            dependencies: experimentDependencies,
            path: "Phase29AR4/Sources"
        ),
        .executableTarget(
            name: "PFRegressionAuditCLI",
            dependencies: experimentDependencies,
            path: "IntegrationRegressionAudit/Sources"
        ),
    ]
)
