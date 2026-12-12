import Foundation
import MLX
import PFNeural

func runR4OperatorAudit() throws {
    let dk = 32, dv = 8
    var k = [Float](repeating: 0, count: 3 * dk)
    k[0] = 1; k[dk + 1] = 1; k[2 * dk] = 1
    var v = [Float](repeating: 0, count: 3 * dv)
    v[0] = 1; v[dv + 1] = 1; v[2 * dv + 2] = 1
    let kSeq = MLXArray(k).reshaped([1, 3, dk])
    let vSeq = MLXArray(v).reshaped([1, 3, dv])
    let beta = MLXArray([Float(1), 1, 0.75]).reshaped([1, 3])
    let m0 = MLXArray.zeros([1, dv, dk])
    let mask = MLXArray.ones([1, 3])
    let metal = PFDeltaRuleMetalEngine.runMetalFused(kSeq: kSeq, vSeq: vSeq,
        qSeq: kSeq, betaSeq: beta, m0: m0, resetMask: mask)
    let reference = PFDeltaRuleMetalEngine.runSequentialReference(kSeq: kSeq, vSeq: vSeq,
        qSeq: kSeq, betaSeq: beta, m0: m0, resetMask: mask)
    eval(metal.readoutSeq, metal.finalMemory, reference.readoutSeq, reference.finalMemory)
    let rawDiff = r4Norm(metal.readoutSeq - reference.readoutSeq)
    let mDiff = r4Norm(metal.finalMemory - reference.finalMemory)
    let m = metal.finalMemory.asArray(Float.self)
    let preservedUnrelated = abs(m[1 * dk + 1] - 1) < 1e-6
    let selectiveOverwrite = abs(m[0 * dk] - 0.25) < 1e-6 && abs(m[2 * dk] - 0.75) < 1e-6
    let collisionRead = 0.75 // beta 0.75 moves the first key from [1,0,0] to [0.25,0,0.75]
    let resetMask = MLXArray([Float(1), 0, 1]).reshaped([1, 3])
    let reset = PFDeltaRuleMetalEngine.runMetalFused(kSeq: kSeq, vSeq: vSeq,
        qSeq: kSeq, betaSeq: beta, m0: m0, resetMask: resetMask)
    let fresh = PFDeltaRuleMetalEngine.runMetalFused(
        kSeq: kSeq[0..., 1..<3, 0...], vSeq: vSeq[0..., 1..<3, 0...],
        qSeq: kSeq[0..., 1..<3, 0...], betaSeq: beta[0..., 1..<3],
        m0: m0, resetMask: MLXArray([Float(0), 1]).reshaped([1, 2]))
    eval(reset.finalMemory, fresh.finalMemory)
    let resetDiff = r4Norm(reset.finalMemory - fresh.finalMemory)
    let pass = rawDiff < 0.02 && mDiff < 0.02 && preservedUnrelated && selectiveOverwrite && resetDiff < 0.0001
    try r4Write(["operator": "existing PFDeltaRuleMetalEngine; corrective Delta rule, not a new mathematical invention",
                 "keyDim": dk, "valueDim": dv, "beta": [1, 1, 0.75],
                 "metalReferenceReadoutL2": rawDiff, "metalReferenceMemoryL2": mDiff,
                 "orthogonalAssociationPreserved": preservedUnrelated,
                 "sameKeySelectiveOverwrite": selectiveOverwrite,
                 "sameKeyNewValueWeight": collisionRead,
                 "resetFinalMemoryL2": resetDiff,
                 "pass": pass], "operator_correctness.json")
    guard pass else { throw R4Error("Operator correctness failed") }
}
