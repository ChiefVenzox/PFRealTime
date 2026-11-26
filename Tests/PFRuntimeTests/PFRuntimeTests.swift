import XCTest
import MLX
@testable import PFCore
@testable import PFByteEngine
@testable import PFNeural
@testable import PFRuntime

final class PFRuntimeTests: XCTestCase {

    override func setUp() {
        super.setUp()
        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif
    }

    func testStateRollbackInputCorrection() {
        // Without temporal decay to verify bit-level equivalence
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false)
        let stateManager = StateManager(model: model)

        let initialText = "The cat sat on the bat"
        let encoder = ByteEncoder()
        let initialTokens = encoder.encode(text: initialText)

        for (i, t) in initialTokens.enumerated() {
            _ = stateManager.ingestToken(t, timestamp: UInt64(i * 1000))
        }

        // Rollback last 3 bytes ("bat")
        stateManager.rollback(count: 3)

        // Append "mat"
        let replacementTokens = encoder.encode(text: "mat")
        let baseTs = UInt64((initialTokens.count - 3) * 1000)
        for (i, t) in replacementTokens.enumerated() {
            _ = stateManager.ingestToken(t, timestamp: baseTs + UInt64(i * 1000))
        }

        let rollbackState = stateManager.currentState.clone()

        // Fresh direct execution of "The cat sat on the mat"
        let directModel = PFRealTimeModel(profile: .micro, temporalEnabled: false)
        // Copy exact weights
        directModel.parameters = model.parameters
        let directManager = StateManager(model: directModel)

        let correctedText = "The cat sat on the mat"
        let correctedTokens = encoder.encode(text: correctedText)
        for (i, t) in correctedTokens.enumerated() {
            _ = directManager.ingestToken(t, timestamp: UInt64(i * 1000))
        }

        let directState = directManager.currentState.clone()
        eval(rollbackState.state, directState.state)

        let rollArr = rollbackState.state.asArray(Float.self)
        let dirArr = directState.state.asArray(Float.self)

        XCTAssertEqual(rollArr.count, dirArr.count)
        for i in 0..<rollArr.count {
            XCTAssertEqual(rollArr[i], dirArr[i], accuracy: 1e-5, "Rollback state must match direct corrected state at index \(i)")
        }
    }

    func testEventProcessorRingBufferDrain() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false)
        let stateManager = StateManager(model: model)
        let ringBuffer = EventRingBuffer(capacity: 16)
        let processor = EventProcessor(stateManager: stateManager, ringBuffer: ringBuffer)

        try! ringBuffer.enqueue(InputEvent.byte(65, timestamp: 100))
        try! ringBuffer.enqueue(InputEvent.byte(66, timestamp: 200))
        try! ringBuffer.enqueue(InputEvent.boundary(timestamp: 300))

        let processed = processor.drainRingBuffer()
        XCTAssertEqual(processed, 3)
        XCTAssertEqual(processor.mode, .promptComplete)
        XCTAssertEqual(stateManager.tokenHistory.count, 3)
    }

    func testGenerationCancellation() {
        let model = PFRealTimeModel(profile: .micro, temporalEnabled: false)
        let engine = InferenceEngine(model: model)

        engine.ingest(text: "Test")

        var tokenCount = 0
        let out = engine.generate(config: InferenceConfiguration(maxOutputBytes: 100)) { _ in
            tokenCount += 1
            if tokenCount >= 5 {
                engine.cancel()
            }
            return true
        }

        XCTAssertLessThanOrEqual(tokenCount, 7, "Engine must halt generation upon cancellation")
    }
}
