import XCTest
import MLX
import PFCore
import PFByteEngine
@testable import PFNeural

final class Phase12Parallel50MTests: XCTestCase {
    func testPFParallelState50MParameterCount() {
        let model = PFParallelState50M(vocabSize: 264)
        let params = model.totalTrainableParameters
        XCTAssertEqual(params, 50_927_880, "PFParallelState50M must equal exactly 50,927,880 parameters")
        let deviation = abs(Double(params) - 50_000_000.0) / 50_000_000.0
        XCTAssertLessThan(deviation, 0.05, "Parameter count must be within 5% of 50M target")
    }

    func testPFParallelState50MForwardSequence() {
        let model = PFParallelState50M(vocabSize: 264)
        let tokens = MLXArray([Int32(65), Int32(66), Int32(67), Int32(68)]).reshaped([1, 4])
        let (logits, states) = model.forwardParallelScan(tokens: tokens)
        eval(logits)
        for s in states { eval(s) }

        XCTAssertEqual(logits.shape, [1, 4, 264])
        XCTAssertEqual(states.count, 6)
        for s in states {
            XCTAssertEqual(s.shape, [1, 2048])
        }
    }

    func testPFParallelState50MIncrementalStep() {
        let model = PFParallelState50M(vocabSize: 264)
        var states = model.createInitialState()
        XCTAssertEqual(states.count, 6)

        let logits = model.step(token: 72, states: &states)
        eval(logits)
        for s in states { eval(s) }

        XCTAssertEqual(logits.shape, [1, 264])
        XCTAssertEqual(states.count, 6)
        for s in states {
            XCTAssertEqual(s.shape, [1, 2048])
        }
    }
}
