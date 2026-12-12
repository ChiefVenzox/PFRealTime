import XCTest
import MLX
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural

final class PFNeuralTests: XCTestCase {

    func testMicroProfileParameterCount() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: true)
        let actualParams = model.trainableParameterCount

        // Verify count is computed directly from registered tensors
        XCTAssertGreaterThan(actualParams, 50_000, "Micro model should have at least 50K parameters")
        XCTAssertLessThan(actualParams, 250_000, "Micro model should be around ~100K-150K parameters")

        let memoryFootprint = model.parameterMemoryFootprintBytes
        XCTAssertEqual(memoryFootprint, actualParams * MemoryLayout<Float>.size)
    }

    func testDeterministicStateTransitions() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false)

        let tokens = [72, 101, 108, 108, 111] // "Hello"
        var state1 = model.createInitialState()
        var state2 = model.createInitialState()

        var logits1: [Float] = []
        var logits2: [Float] = []

        for (i, t) in tokens.enumerated() {
            let out1 = model.forwardStep(token: t, timestamp: UInt64(i * 1000), state: &state1)
            eval(out1, state1.state)
            if i == tokens.count - 1 {
                logits1 = out1.asArray(Float.self)
            }
        }

        for (i, t) in tokens.enumerated() {
            let out2 = model.forwardStep(token: t, timestamp: UInt64(i * 1000), state: &state2)
            eval(out2, state2.state)
            if i == tokens.count - 1 {
                logits2 = out2.asArray(Float.self)
            }
        }

        // Verify determinism
        XCTAssertEqual(logits1.count, logits2.count)
        for i in 0..<logits1.count {
            XCTAssertEqual(logits1[i], logits2[i], accuracy: 1e-6, "Step outputs must be bitwise deterministic")
        }

        let stateArr1 = state1.state.asArray(Float.self)
        let stateArr2 = state2.state.asArray(Float.self)
        XCTAssertEqual(stateArr1.count, stateArr2.count)
        for i in 0..<stateArr1.count {
            XCTAssertEqual(stateArr1[i], stateArr2[i], accuracy: 1e-6, "State must be bitwise deterministic")
        }
    }

    func testIncrementalVsFullSequenceEquivalence() {
        // Without temporal decay to verify exact recurrence
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false)

        let tokenValues: [Int32] = [83, 119, 105, 102, 116] // "Swift"
        let T = tokenValues.count

        // 1. Incremental execution
        var incrementalState = model.createInitialState()
        var lastIncrementalLogits: [Float] = []
        for (i, token) in tokenValues.enumerated() {
            let out = model.forwardStep(token: Int(token), timestamp: UInt64(i), state: &incrementalState)
            eval(out, incrementalState.state)
            if i == T - 1 {
                lastIncrementalLogits = out.asArray(Float.self)
            }
        }

        // 2. Full-sequence batched execution
        let tokensTensor = MLXArray(tokenValues).reshaped([1, T])
        let (seqLogits, seqFinalState) = model.forwardSequence(tokens: tokensTensor)
        eval(seqLogits, seqFinalState.state)

        // Compare last step logits
        let lastSeqLogitsTensor = seqLogits[0..., T - 1, 0...] // [1, vocabSize]
        let seqLogitsArr = lastSeqLogitsTensor.asArray(Float.self)

        XCTAssertEqual(lastIncrementalLogits.count, seqLogitsArr.count)
        for i in 0..<lastIncrementalLogits.count {
            XCTAssertEqual(
                lastIncrementalLogits[i],
                seqLogitsArr[i],
                accuracy: 5e-3,
                "Incremental and batched logits must match at index \(i)"
            )
        }

        // Compare final states
        let incStateArr = incrementalState.state.asArray(Float.self)
        let seqStateArr = seqFinalState.state.asArray(Float.self)
        XCTAssertEqual(incStateArr.count, seqStateArr.count)
        for i in 0..<incStateArr.count {
            XCTAssertEqual(
                incStateArr[i],
                seqStateArr[i],
                accuracy: 5e-3,
                "Incremental and batched hidden states must match at index \(i)"
            )
        }
    }

    func testTemporalDecayMechanics() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: true)

        var stateShortPause = model.createInitialState()
        var stateLongPause = model.createInitialState()

        // Step 1: Same token, timestamp 0
        _ = model.forwardStep(token: 65, timestamp: 0, state: &stateShortPause)
        _ = model.forwardStep(token: 65, timestamp: 0, state: &stateLongPause)
        eval(stateShortPause.state, stateLongPause.state)

        // Step 2: Same token, but short pause (10ms) vs long pause (10 seconds)
        let outShort = model.forwardStep(token: 66, timestamp: 10_000, state: &stateShortPause)
        let outLong = model.forwardStep(token: 66, timestamp: 10_000_000, state: &stateLongPause)
        eval(outShort, outLong, stateShortPause.state, stateLongPause.state)

        let shortArr = stateShortPause.state.asArray(Float.self)
        let longArr = stateLongPause.state.asArray(Float.self)

        // The states should diverge due to softplus temporal decay
        var maxDiff: Float = 0
        for i in 0..<shortArr.count {
            maxDiff = max(maxDiff, abs(shortArr[i] - longArr[i]))
        }
        XCTAssertGreaterThan(maxDiff, 1e-4, "Temporal decay should differentiate pauses of different durations")
    }

    func testStateSnapshotRollback() {
        let ring = StateSnapshotRing(capacity: 8)
        let state0 = NeuralState(numLayers: 2, batchSize: 1, hiddenDim: 192, initialTimestamp: 0)

        ring.save(timestamp: 100, state: state0)

        // Mutate state
        state0.state = state0.state + MLXArray(Float(5.0))
        eval(state0.state)
        ring.save(timestamp: 200, state: state0)

        // Rollback to timestamp 100
        let restored = ring.rollback(toTimestamp: 100)
        XCTAssertNotNil(restored)

        let restoredArr = restored!.state.asArray(Float.self)
        for val in restoredArr {
            XCTAssertEqual(val, 0.0, accuracy: 1e-6, "Restored state must match original snapshot")
        }
    }

    func testTwoTimescaleForwardEquivalence() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false, memoryArchitecture: .twoTimescale)
        let tokens = [72, 101, 108, 108, 111] // "Hello"

        let tokenArray = MLXArray(tokens.map { Int32($0) }).reshaped([1, tokens.count])
        let (seqLogits, seqState) = model.forwardSequence(tokens: tokenArray)
        eval(seqLogits, seqState.state)

        var stepState = model.createInitialState()
        var lastStepLogits: MLXArray?
        for t in tokens {
            lastStepLogits = model.forwardStep(token: t, timestamp: 0, state: &stepState)
            eval(lastStepLogits!, stepState.state)
        }

        let seqLastLogits = seqLogits[0..., tokens.count - 1, 0...].asArray(Float.self)
        let stepLastLogits = lastStepLogits!.asArray(Float.self)

        XCTAssertEqual(seqLastLogits.count, stepLastLogits.count)
        for i in 0..<seqLastLogits.count {
            XCTAssertEqual(seqLastLogits[i], stepLastLogits[i], accuracy: 5e-3, "2-Scale step and sequence logits must match")
        }
    }

    func testThreeTimescaleForwardEquivalence() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false, memoryArchitecture: .threeTimescale)
        let tokens = [72, 101, 108, 108, 111]

        let tokenArray = MLXArray(tokens.map { Int32($0) }).reshaped([1, tokens.count])
        let (seqLogits, seqState) = model.forwardSequence(tokens: tokenArray)
        eval(seqLogits, seqState.state)

        var stepState = model.createInitialState()
        var lastStepLogits: MLXArray?
        for t in tokens {
            lastStepLogits = model.forwardStep(token: t, timestamp: 0, state: &stepState)
            eval(lastStepLogits!, stepState.state)
        }

        let seqLastLogits = seqLogits[0..., tokens.count - 1, 0...].asArray(Float.self)
        let stepLastLogits = lastStepLogits!.asArray(Float.self)

        XCTAssertEqual(seqLastLogits.count, stepLastLogits.count)
        for i in 0..<seqLastLogits.count {
            XCTAssertEqual(seqLastLogits[i], stepLastLogits[i], accuracy: 5e-3, "3-Scale step and sequence logits must match")
        }
    }

    func testPrecomputedInputProjectionsForwardEquivalence() {
        let layer = StateTransitionLayer(inputDim: 64, hiddenDim: 96)
        let B = 2
        let T = 16
        let xSeq = MLXRandom.normal([B, T, 64])
        let initS = MLXRandom.normal([B, 96])

        let (optOut, optState) = layer.forwardSequence(xSequence: xSeq, initialState: initS)
        let (unoptOut, unoptState) = layer.forwardSequenceUnoptimized(xSequence: xSeq, initialState: initS)

        eval(optOut, unoptOut, optState, unoptState)

        let diffOut = abs(optOut - unoptOut)
        let diffState = abs(optState - unoptState)
        eval(diffOut, diffState)

        let maxDiffOut = diffOut.max().item(Float.self)
        let maxDiffState = diffState.max().item(Float.self)

        XCTAssertLessThan(maxDiffOut, 1e-5, "Precomputed input projections must match unoptimized sequential output")
        XCTAssertLessThan(maxDiffState, 1e-5, "Final state with precomputed input projections must match unoptimized state")
    }

    func testParallelScanLinearEquivalence() {
        let (maxDiff, isEq) = ParallelScanEngine.verifyEquivalence(batchSize: 2, sequenceLength: 32, dim: 64)
        XCTAssertTrue(isEq, "Parallel linear associative scan must be numerically equivalent to sequential scan within tolerance")
        XCTAssertLessThan(maxDiff, 1e-4)
    }

    func testPFParallelStateForwardEquivalence() {
        MLXRandom.seed(291011)
        let model = PFParallelState(vocabSize: 264, embeddingDim: 32, stateDim: 48)
        let B = 2
        let T = 16
        let tokens = MLXArray([Int32](repeating: 65, count: B * T)).reshaped([B, T])

        let (maxDiff, mse, isEq) = model.verifyForwardEquivalence(tokens: tokens, tolerance: 5e-4)
        XCTAssertTrue(isEq, "PFParallelState sequential and parallel scans must be numerically equivalent")
        XCTAssertLessThan(maxDiff, 5e-4, "Max logit difference must be < 5e-4, got \(maxDiff)")
        XCTAssertLessThan(mse, 1e-5, "MSE must be < 1e-5, got \(mse)")
    }

    func testPFParallelStateGradientEquivalence() {
        let model = PFParallelState(vocabSize: 264, embeddingDim: 32, stateDim: 48)
        let B = 1
        let T = 8
        let tokens = MLXArray([Int32](repeating: 65, count: B * T)).reshaped([B, T])
        let targets = MLXArray([Int32](repeating: 66, count: B * T)).reshaped([B, T])

        let (maxGradDiff, areGradientsEquivalent) = model.verifyGradientEquivalence(tokens: tokens, targets: targets, tolerance: 1e-3)
        XCTAssertTrue(areGradientsEquivalent, "Gradients between sequential and parallel scan must match")
        XCTAssertLessThan(maxGradDiff, 1e-3, "Max gradient diff must be < 1e-3, got \(maxGradDiff)")
    }

    func testPFParallelStateSingleStepIncremental() {
        let model = PFParallelState(vocabSize: 264, embeddingDim: 32, stateDim: 48)
        let seq = [65, 66, 67, 68]
        let tokens = MLXArray(seq.map { Int32($0) }).reshaped([1, seq.count])

        let (seqLogits, seqFinalState) = model.forwardSequential(tokens: tokens)
        eval(seqLogits, seqFinalState)

        var curState = MLXArray.zeros([1, 48])
        var lastStepLogits: MLXArray?
        for tok in seq {
            let (nextS, log) = model.step(token: tok, previousState: curState)
            eval(nextS, log)
            curState = nextS
            lastStepLogits = log
        }

        let seqLastLog = seqLogits[0..., seq.count - 1, 0...].asArray(Float.self)
        let stepLog = lastStepLogits!.asArray(Float.self)
        XCTAssertEqual(seqLastLog.count, stepLog.count)
        for i in 0..<seqLastLog.count {
            XCTAssertEqual(seqLastLog[i], stepLog[i], accuracy: 5e-3, "Incremental and sequential logits must match")
        }
    }
}

