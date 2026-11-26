import XCTest
import MLX
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural
@testable import PFTraining

final class PFTrainingTests: XCTestCase {

    override func setUp() {
        super.setUp()
        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif
    }

    func testInitialCrossEntropyLossMagnitude() {
        let lossFn = CrossEntropyLoss()
        let B = 1
        let T = 4
        let V = ByteEncoder.vocabSize

        // Zero logits should predict uniform distribution: P = 1 / 264
        // Expected loss = -log(1 / 264) = log(264) ≈ 5.5759
        let logits = MLXArray.zeros([B, T, V])
        let targets = MLXArray([Int32(10), Int32(20), Int32(30), Int32(40)]).reshaped([B, T])

        let loss = lossFn(logits: logits, targets: targets)
        eval(loss)

        let lossVal = loss.item(Float.self)
        let expectedLoss = log(Float(V))
        XCTAssertEqual(lossVal, expectedLoss, accuracy: 1e-4, "Initial uniform loss must equal log(vocabSize)")
    }

    func testParameterUpdatesAndNorm() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false)
        let trainer = Trainer(model: model)

        var state = model.createInitialState()
        let inputs = MLXArray([Int32(65), Int32(66), Int32(67)]).reshaped([1, 3])
        let targets = MLXArray([Int32(66), Int32(67), Int32(68)]).reshaped([1, 3])

        let (loss, updateNorm) = trainer.trainStep(inputs: inputs, targets: targets, state: &state)
        XCTAssertGreaterThan(loss, 0.0, "Loss must be positive")
        XCTAssertGreaterThan(updateNorm, 0.0, "Optimizer step must produce non-zero parameter updates")
    }

    func testSingleBatchOverfitting() {
        // Micro profile with small dimensions for fast single-batch overfitting
        let config = ModelConfiguration(
            profile: .micro,
            customLayers: 1,
            customHiddenDim: 64,
            customEmbeddingDim: 32,
            temporal: .disabled
        )
        let model = PFRealTimeModel(config: config)
        let trainConfig = TrainingConfiguration(
            learningRate: 0.02,
            weightDecay: 0.0,
            gradientClipNorm: 1.0
        )
        let trainer = Trainer(model: model, config: trainConfig)

        let targetString = "PFRealTime"
        let result = trainer.overfitSingleBatch(
            text: targetString,
            maxEpochs: 150,
            targetLoss: 0.25
        )

        XCTAssertTrue(result.converged, "Model must overfit a short sequence within 150 epochs. Final loss: \(result.finalLoss), Initial loss: \(result.initialLoss)")
        XCTAssertLessThan(result.finalLoss, result.initialLoss, "Final loss must be strictly lower than initial loss")
    }

    func testCheckpointSaveAndRestore() throws {
        let model1 = PFRealTimeModel(profile: .micro, temporalEnabled: false)
        let ckptManager = CheckpointManager(directoryPath: "/tmp/pf_test_checkpoints")

        let meta = CheckpointMetadata(
            profileName: "micro",
            step: 42,
            epoch: 2,
            trainLoss: 0.123,
            valLoss: 0.456,
            timestamp: Date()
        )
        try ckptManager.saveCheckpoint(model: model1, metadata: meta, filename: "test_ckpt")

        let model2 = PFRealTimeModel(profile: .micro, temporalEnabled: false)
        let loadedMeta = try ckptManager.loadCheckpoint(into: model2, filename: "test_ckpt")

        XCTAssertEqual(loadedMeta.step, 42)
        XCTAssertEqual(loadedMeta.epoch, 2)
        XCTAssertEqual(loadedMeta.trainLoss, 0.123, accuracy: 1e-5)

        // Compare model predictions on arbitrary input
        var state1 = model1.createInitialState()
        var state2 = model2.createInitialState()

        let out1 = model1.forwardStep(token: 77, timestamp: 0, state: &state1)
        let out2 = model2.forwardStep(token: 77, timestamp: 0, state: &state2)
        eval(out1, out2)

        let arr1 = out1.asArray(Float.self)
        let arr2 = out2.asArray(Float.self)

        XCTAssertEqual(arr1.count, arr2.count)
        for i in 0..<arr1.count {
            XCTAssertEqual(arr1[i], arr2[i], accuracy: 1e-6, "Restored model must produce bitwise identical outputs")
        }
    }
}
