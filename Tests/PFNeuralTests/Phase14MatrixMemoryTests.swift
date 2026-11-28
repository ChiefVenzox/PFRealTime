import XCTest
import MLX
import MLXRandom
@testable import PFNeural
@testable import PFCore

final class Phase14MatrixMemoryTests: XCTestCase {

    func testMatrixMemoryShapesAndFootprint() {
        let mem = PFAdaptiveMatrixMemory(inputDim: 64, keyDim: 32, valueDim: 32)
        XCTAssertEqual(mem.memoryFootprintBytes, 32 * 32 * 4, "Footprint must be exactly 4096 bytes")

        let B = 2
        let T = 16
        let x = MLXRandom.normal([B, T, 64])
        let (outputs, finalState, writeGates, retGates) = mem.forwardSequence(xSequence: x)
        eval(outputs, finalState, writeGates, retGates)

        XCTAssertEqual(outputs.shape, [B, T, 64])
        XCTAssertEqual(finalState.shape, [B, 32, 32])
        XCTAssertEqual(writeGates.shape, [B, T, 1])
        XCTAssertEqual(retGates.shape, [B, T, 1])
    }

    func testOrthogonalAssociativeRecall() {
        // Test that associative matrix storage M = v1 (x) k1 + v2 (x) k2 perfectly retrieves v1 and v2
        let keyDim = 16
        let valueDim = 16
        let mem = PFAdaptiveMatrixMemory(inputDim: 16, keyDim: keyDim, valueDim: valueDim, useErrorCorrection: false)

        // Force projections to identity for key, value, query
        mem.wKey = MLXArray.eye(16)
        mem.bKey = MLXArray.zeros([16])
        mem.wValue = MLXArray.eye(16)
        mem.bValue = MLXArray.zeros([16])
        mem.wQuery = MLXArray.eye(16)
        mem.bQuery = MLXArray.zeros([16])

        // Force write gate = 1.0, ret gate = 1.0
        mem.wWrite = MLXArray.zeros([16, 1])
        mem.bWrite = MLXArray([Float(20.0)]) // sigmoid(20) ~ 1.0
        mem.wRet = MLXArray.zeros([16, 1])
        mem.bRet = MLXArray([Float(20.0)])   // sigmoid(20) ~ 1.0

        // Create 2 orthogonal keys (unit vectors along axis 0 and 1)
        var k1Arr = [Float](repeating: 0.0, count: 16)
        k1Arr[0] = 1.0
        let k1 = MLXArray(k1Arr).reshaped([1, 16])

        var k2Arr = [Float](repeating: 0.0, count: 16)
        k2Arr[1] = 1.0
        let k2 = MLXArray(k2Arr).reshaped([1, 16])

        var state = MLXArray.zeros([1, 16, 16])

        // Write k1
        let (s1, _, _, _, _) = mem.step(x: k1, previousState: state)
        eval(s1)
        state = s1

        // Write k2
        let (s2, _, _, _, _) = mem.step(x: k2, previousState: state)
        eval(s2)
        state = s2

        // Query with k1: should retrieve k1 (since v1 = k1)
        // mem.step does: retrieved = M_{t-1} q, so passing k1 as x will retrieve from previous state
        let (_, _, r1, _, _) = mem.step(x: k1, previousState: state)
        eval(r1)
        let r1Arr = r1.squeezed(axis: 0).asArray(Float.self)

        // Check that index 0 is ~1.0 and index 1 is ~0.0 (zero cross-talk!)
        XCTAssertEqual(r1Arr[0], 1.0, accuracy: 1e-3, "Retrieved value 1 should match stored value 1")
        XCTAssertEqual(r1Arr[1], 0.0, accuracy: 1e-3, "Cross-talk at index 1 should be zero")

        // Query with k2: should retrieve k2
        let (_, _, r2, _, _) = mem.step(x: k2, previousState: state)
        eval(r2)
        let r2Arr = r2.squeezed(axis: 0).asArray(Float.self)
        XCTAssertEqual(r2Arr[1], 1.0, accuracy: 1e-3, "Retrieved value 2 should match stored value 2")
        XCTAssertEqual(r2Arr[0], 0.0, accuracy: 1e-3, "Cross-talk at index 0 should be zero")
    }

    func testErrorCorrectiveDeltaWriteStability() {
        // In error-corrective mode:
        // If a key-value is already stored, writing it a second time should produce e = v - M k ~ 0,
        // resulting in near-zero state delta.
        let mem = PFAdaptiveMatrixMemory(inputDim: 16, keyDim: 16, valueDim: 16, useErrorCorrection: true)
        mem.wKey = MLXArray.eye(16)
        mem.bKey = MLXArray.zeros([16])
        mem.wValue = MLXArray.eye(16)
        mem.bValue = MLXArray.zeros([16])
        mem.wQuery = MLXArray.eye(16)
        mem.bQuery = MLXArray.zeros([16])
        mem.wWrite = MLXArray.zeros([16, 1])
        mem.bWrite = MLXArray([Float(20.0)])
        mem.wRet = MLXArray.zeros([16, 1])
        mem.bRet = MLXArray([Float(20.0)])

        var kArr = [Float](repeating: 0.0, count: 16)
        kArr[3] = 1.0
        let k = MLXArray(kArr).reshaped([1, 16])

        let state0 = MLXArray.zeros([1, 16, 16])
        let (state1, _, _, _, _) = mem.step(x: k, previousState: state0)
        eval(state1)

        // Write the same key a second time
        let (state2, _, _, _, _) = mem.step(x: k, previousState: state1)
        eval(state2)

        let diff = (state2 - state1).abs().max().item(Float.self)
        XCTAssertLessThan(diff, 1e-3, "Repeated write in delta-rule mode should cause minimal state disturbance")
    }
}
