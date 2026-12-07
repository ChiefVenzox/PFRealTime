import XCTest
import MLX
@testable import PFNeural

final class Phase28MathRegressionTests: XCTestCase {
    func testRankOneMetalMemoryMatchesElementwiseOuterProductAcrossReset() {
        let kDim = 128, vDim = 256
        let key = MLXArray((0..<(2 * kDim)).map { Float($0 % 13 - 6) * 0.015 })
            .reshaped([1, 2, kDim])
        let val = MLXArray((0..<(2 * vDim)).map { Float($0 % 17 - 8) * 0.011 })
            .reshaped([1, 2, vDim])
        let query = MLXArray.zeros([1, 2, kDim])
        let writeGate = MLXArray([Float](repeating: 0.37, count: 2)).reshaped([1, 2, 1])
        let eraseGate = MLXArray([Float](repeating: 0.42, count: 2 * kDim)).reshaped([1, 2, kDim])
        let mask = MLXArray([Float(1), Float(0)]).reshaped([1, 2])
        let (retrieved, previousMean, final) = PFMetalAssociativeScan.scanAssociativeMatrixMemoryV6(
            keySeq: key, valSeq: val, querySeq: query, wgSeq: writeGate,
            egSeq: eraseGate, initMat: MLXArray.zeros([1, kDim, vDim]), resetMask: mask)
        let expected = key[0..., 1, 0...].reshaped([1, kDim, 1]) *
            val[0..., 1, 0...].reshaped([1, 1, vDim]) * MLXArray(Float(0.37))
        let error = abs(final - expected).max()
        eval(error, retrieved, previousMean)
        XCTAssertLessThan(error.item(Float.self), 1e-6)
        XCTAssertLessThan(abs(retrieved).max().item(Float.self), 1e-7)
        XCTAssertLessThan(abs(previousMean).max().item(Float.self), 1e-7)
    }

    func testRMSBandMetalMatchesDoublePrecisionReference() {
        let width = 256, steps = 4
        var reference = [Double](repeating: 0, count: width)
        var aValues: [Float] = [], uValues: [Float] = []
        for t in 0..<steps {
            let a = (0..<width).map { 0.42 + 0.18 * sin(Double(t * width + $0) * 0.013) }
            let u = (0..<width).map { 0.11 * cos(Double(t * width + $0) * 0.029) }
            let un = (0..<width).map { a[$0] * reference[$0] + u[$0] }
            let inv = 1 / sqrt(un.reduce(0) { $0 + $1 * $1 } / Double(width) + 1e-5)
            reference = un.map { $0 * inv }
            aValues += a.map(Float.init)
            uValues += u.map(Float.init)
        }
        let (seq, _, _) = PFMetalAssociativeScan.scanRMSBandExact(
            aSeq: MLXArray(aValues).reshaped([1, steps, width]),
            uSeq: MLXArray(uValues).reshaped([1, steps, width]),
            s0: MLXArray.zeros([1, width]), resetMask: MLXArray.ones([1, steps]))
        eval(seq)
        let got = Array(seq.asArray(Float.self).suffix(width))
        let error = zip(got, reference).map { abs(Double($0) - $1) }.max() ?? .infinity
        XCTAssertLessThan(error, 1e-5)
    }
}
