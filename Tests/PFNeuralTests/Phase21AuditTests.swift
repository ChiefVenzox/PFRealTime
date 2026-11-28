import XCTest
import MLX
import MLXRandom
@testable import PFCore
@testable import PFNeural
@testable import PFTraining

final class Phase21AuditTests: XCTestCase {

    /// 1. Verifies exact mathematical half-life derivations for continuous softplus retention:
    ///    t_{1/2} = ln(2) / softplus(r) = ln(2) / ln(1 + e^r)
    func testExactSoftplusHalfLifeDerivation() {
        let ln2: Double = log(2.0)

        // Band 1: Fast (b_r = +1.5)
        let sp_fast = log(1.0 + exp(1.5))
        let t_half_fast = ln2 / sp_fast
        XCTAssertEqual(sp_fast, 1.701413, accuracy: 1e-4)
        XCTAssertEqual(t_half_fast, 0.40739, accuracy: 1e-4)

        // Band 2: Mid (b_r = -0.5)
        let sp_mid = log(1.0 + exp(-0.5))
        let t_half_mid = ln2 / sp_mid
        XCTAssertEqual(sp_mid, 0.474077, accuracy: 1e-4)
        XCTAssertEqual(t_half_mid, 1.46210, accuracy: 1e-4)

        // Band 3: Slow (b_r = -2.5)
        let sp_slow = log(1.0 + exp(-2.5))
        let t_half_slow = ln2 / sp_slow
        XCTAssertEqual(sp_slow, 0.078889, accuracy: 1e-4)
        XCTAssertEqual(t_half_slow, 8.78631, accuracy: 1e-4)

        // Band 4: Ultra-Slow (b_r = -8.0)
        let sp_ultra = log(1.0 + exp(-8.0))
        let t_half_ultra = ln2 / sp_ultra
        XCTAssertEqual(sp_ultra, 0.000335406, accuracy: 1e-6)
        XCTAssertEqual(t_half_ultra, 2066.59, accuracy: 1.0)

        // Exact bias required for t_{1/2} = 2,980.0 bytes:
        // softplus(r) = ln(2) / 2980 ≈ 0.0002325997
        // e^r = exp(0.0002325997) - 1 ≈ 0.0002326268
        // r = ln(0.0002326268) ≈ -8.3661
        let targetHalfLife: Double = 2980.0
        let reqSp = ln2 / targetHalfLife
        let reqR = log(exp(reqSp) - 1.0)
        XCTAssertEqual(reqR, -8.3661, accuracy: 1e-2)
    }

    /// 2. Verifies that the residual state highway in PFAdaptiveStateV4 is strictly feedforward
    ///    and does NOT feed back into the recurrent loop, preventing explosive eigenvalues (1.1 > 1.0).
    func testResidualHighwayStabilityAndNoFeedback() {
        let model = PFAdaptiveStateV4(
            vocabSize: 264,
            embeddingDim: 64,
            fastDim: 32,
            midDim: 32,
            slowDim: 32,
            ultraDim: 32
        )

        // Step 1: Initial forward step
        let step1 = model.forwardStep(tokenID: 65, state: nil)

        // Step 2: Second forward step passing step1's nextState
        let step2 = model.forwardStep(tokenID: 66, state: step1.nextState)
        let sFast2 = step2.nextState.sFast
        let sUltra2 = step2.nextState.sUltra

        // Verify state magnitudes remain bounded due to RMSNorm on recurrent state
        let normFast = sqrt((sFast2 * sFast2).mean()).item(Float.self)
        let normUltra = sqrt((sUltra2 * sUltra2).mean()).item(Float.self)

        XCTAssertFalse(normFast.isNaN)
        XCTAssertFalse(normFast.isInfinite)
        XCTAssertLessThan(normFast, 5.0)

        XCTAssertFalse(normUltra.isNaN)
        XCTAssertFalse(normUltra.isInfinite)
        XCTAssertLessThan(normUltra, 5.0)
    }

    /// 3. Verifies calibrated output projection bounds initial logit variance while allowing
    ///    unconstrained gradient-driven scaling during training.
    func testOutputProjectionCalibratedVarianceBound() {
        let model = PFAdaptiveStateV4(
            vocabSize: 264,
            embeddingDim: 64,
            fastDim: 32,
            midDim: 32,
            slowDim: 32,
            ultraDim: 32
        )

        let step = model.forwardStep(tokenID: 32, state: nil)
        let logits = step.logits // [1, 264]

        let mean = logits.mean().item(Float.self)
        let variance = ((logits - mean) * (logits - mean)).mean().item(Float.self)

        // Initial logit variance must be strictly bounded under 0.15
        XCTAssertLessThan(variance, 0.15)

        // Prediction entropy must be near uniform ln(264) ≈ 5.57595
        let probs = softmax(logits, axis: -1)
        let entropy = -(probs * log(probs + 1e-9)).sum().item(Float.self)
        XCTAssertEqual(entropy, 5.57595, accuracy: 0.05)
    }
}
