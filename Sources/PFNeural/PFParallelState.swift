import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// Independent experimental parallel recurrent state-space architecture.
///
/// Theoretical Mathematical Foundation:
/// 1. State Transition Equation:
///      a(t) = sigmoid(W_a * X(t) + b_a)       (strictly bounded decay factors in (0, 1))
///      b(t) = W_b * X(t) + b_b                 (input injection vector)
///      S(t) = a(t) ⊙ S(t-1) + b(t)             (linear state recurrence)
///
/// 2. Associative Composition:
///    Because a(t) and b(t) depend solely on input X(t) and are completely independent
///    of previous state S(t-1), the recurrence satisfies the linear associative operator:
///      (a2, b2) ∘ (a1, b1) = (a2 * a1, a2 * b1 + b2)
///    Associativity Proof:
///      [(a3, b3) ∘ (a2, b2)] ∘ (a1, b1) = (a3*a2, a3*b2 + b3) ∘ (a1, b1)
///                                      = (a3*a2*a1, a3*a2*b1 + a3*b2 + b3)
///      (a3, b3) ∘ [(a2, b2) ∘ (a1, b1)] = (a3, b3) ∘ (a2*a1, a2*b1 + b2)
///                                      = (a3*a2*a1, a3*(a2*b1 + b2) + b3)
///                                      = (a3*a2*a1, a3*a2*b1 + a3*b2 + b3)
///    Thus, prefix states can be evaluated in parallel across time steps in O(log T) depth.
///
/// 3. Non-Linear Representation Outside Recurrence:
///    To preserve universal non-linear approximation without violating temporal scan associativity,
///    a non-linear gated feedforward block is applied to the output of the linear recurrence:
///      Y(t) = GELU(W_proj * S(t)) ⊙ sigmoid(W_gate * X(t) + b_gate)
///    Followed by LayerNorm and final projection to vocabulary logits.
///
/// 4. Comparison to Scientific State-Space Literature:
///    - S4 (Gu et al., 2021) / S5 (Smith et al., 2022): Uses continuous-time HiPPO diagonal ODEs.
///    - LRU (Linear Recurrent Unit, Orvieto et al., 2023): Deep complex/real linear recurrence with parallel scan.
///    - Mamba (Gu & Dao, 2023): Selective input-dependent linear scan with hardware-aware SRAM tiling.
///    - QRNN (Bradbury et al., 2016) / SRU (Lei et al., 2017): Gated linear pooling with external MLP.
///    - PFParallelState implements input-dependent (a_t, b_t) scan with zero external Python/PyTorch dependencies.
public final class PFParallelState: @unchecked Sendable {
    public let vocabSize: Int
    public let embeddingDim: Int
    public let stateDim: Int
    public let outputDim: Int

    // Embedding table
    public var embedding: MLXArray            // [vocabSize, embeddingDim]

    // Linear recurrence parameters (independent of S_{t-1})
    public var wA: MLXArray                   // [embeddingDim, stateDim]
    public var bA: MLXArray                   // [stateDim]
    public var wB: MLXArray                   // [embeddingDim, stateDim]
    public var bB: MLXArray                   // [stateDim]

    // Non-linear output projection and gating (outside recurrence)
    public var wProj: MLXArray                // [stateDim, stateDim]
    public var bProj: MLXArray                // [stateDim]
    public var wGate: MLXArray                // [embeddingDim, stateDim]
    public var bGate: MLXArray                // [stateDim]

    // Normalization & Output Logits
    public var lnGamma: MLXArray              // [stateDim]
    public var lnBeta: MLXArray               // [stateDim]
    public var wOut: MLXArray                 // [stateDim, vocabSize]
    public var bOut: MLXArray                 // [vocabSize]

    private let eps: Float = 1e-5

    public init(vocabSize: Int = 264, embeddingDim: Int = 128, stateDim: Int = 256) {
        #if os(Linux)
        Device.setDefault(device: .cpu)
        #endif
        self.vocabSize = vocabSize
        self.embeddingDim = embeddingDim
        self.stateDim = stateDim
        self.outputDim = vocabSize

        let embScale = Float(1.0 / sqrt(Double(embeddingDim)))
        let stateScale = Float(1.0 / sqrt(Double(stateDim)))

        // 1. Embedding
        self.embedding = MLXRandom.normal([vocabSize, embeddingDim]) * embScale

        // 2. Recurrence weights (a_t initialized to high decay factor ~0.95 via bias ~3.0)
        self.wA = MLXRandom.normal([embeddingDim, stateDim]) * embScale
        self.bA = MLXArray([Float](repeating: 2.5, count: stateDim))
        self.wB = MLXRandom.normal([embeddingDim, stateDim]) * embScale
        self.bB = MLXArray.zeros([stateDim])

        // 3. Non-linear gated output projection
        self.wProj = MLXRandom.normal([stateDim, stateDim]) * stateScale
        self.bProj = MLXArray.zeros([stateDim])
        self.wGate = MLXRandom.normal([embeddingDim, stateDim]) * embScale
        self.bGate = MLXArray.zeros([stateDim])

        // 4. LayerNorm & Output Head
        self.lnGamma = MLXArray.ones([stateDim])
        self.lnBeta = MLXArray.zeros([stateDim])
        self.wOut = MLXRandom.normal([stateDim, vocabSize]) * stateScale
        self.bOut = MLXArray.zeros([vocabSize])
    }

    /// Convenience initializer using a predefined profile to match standard parameter counts.
    public convenience init(profile: ModelProfile) {
        switch profile {
        case .micro:
            self.init(vocabSize: 264, embeddingDim: 80, stateDim: 144) // ~115K params
        case .pfrt1M:
            self.init(vocabSize: 264, embeddingDim: 352, stateDim: 512) // ~1,034,248 params (matched to 1M)
        case .pfrt10M:
            self.init(vocabSize: 264, embeddingDim: 1024, stateDim: 1792) // ~10.3M params
        case .pfrt50M:
            self.init(vocabSize: 264, embeddingDim: 2304, stateDim: 4096) // ~50.4M params
        case .pfrt124M:
            self.init(vocabSize: 264, embeddingDim: 3584, stateDim: 6400) // ~124M params
        case .pfrt500M:
            self.init(vocabSize: 264, embeddingDim: 7168, stateDim: 12800) // ~500M params
        case .pfrt1B:
            self.init(vocabSize: 264, embeddingDim: 10240, stateDim: 18176) // ~1.005B params
        }
    }

    public var parameters: [String: MLXArray] {
        get {
            [
                "embedding": embedding,
                "wA": wA, "bA": bA, "wB": wB, "bB": bB,
                "wProj": wProj, "bProj": bProj,
                "wGate": wGate, "bGate": bGate,
                "lnGamma": lnGamma, "lnBeta": lnBeta,
                "wOut": wOut, "bOut": bOut
            ]
        }
        set {
            if let v = newValue["embedding"] { embedding = v }
            if let v = newValue["wA"]        { wA = v }
            if let v = newValue["bA"]        { bA = v }
            if let v = newValue["wB"]        { wB = v }
            if let v = newValue["bB"]        { bB = v }
            if let v = newValue["wProj"]     { wProj = v }
            if let v = newValue["bProj"]     { bProj = v }
            if let v = newValue["wGate"]     { wGate = v }
            if let v = newValue["bGate"]     { bGate = v }
            if let v = newValue["lnGamma"]   { lnGamma = v }
            if let v = newValue["lnBeta"]    { lnBeta = v }
            if let v = newValue["wOut"]      { wOut = v }
            if let v = newValue["bOut"]      { bOut = v }
        }
    }

    public var trainableParameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Single incremental step for real-time continuous processing (O(1) per byte).
    public func step(token: Int, previousState: MLXArray) -> (newState: MLXArray, logits: MLXArray) {
        let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])
        let emb = embedding[tokArr].squeezed(axis: 1) // [1, embeddingDim]

        let a = sigmoid(matmul(emb, wA) + bA)          // [1, stateDim]
        let b = matmul(emb, wB) + bB                  // [1, stateDim]

        let newState = (a * previousState) + b        // [1, stateDim]

        // Non-linear output projection outside recurrence
        let proj = matmul(newState, wProj) + bProj
        let geluProj = proj * sigmoid(MLXArray(Float(1.702)) * proj) // Fast GELU approximation
        let gate = sigmoid(matmul(emb, wGate) + bGate)
        let gatedOutput = geluProj * gate

        // LayerNorm
        let mean = gatedOutput.mean(axis: -1, keepDims: true)
        let variance = ((gatedOutput - mean) * (gatedOutput - mean)).mean(axis: -1, keepDims: true)
        let normed = (gatedOutput - mean) / sqrt(variance + MLXArray(eps))
        let h = (normed * lnGamma) + lnBeta

        let logits = matmul(h, wOut) + bOut
        return (newState, logits)
    }

    /// Sequential reference forward pass evaluating recurrence step-by-step.
    public func forwardSequential(
        tokens: MLXArray,
        initialState: MLXArray? = nil
    ) -> (logits: MLXArray, finalState: MLXArray) {
        let B = tokens.dim(0)
        let T = tokens.dim(1)

        let xSeq = embedding[tokens] // [B, T, embeddingDim]

        // Precompute batched linear projections upfront
        let aSeq = sigmoid(matmul(xSeq, wA) + bA) // [B, T, stateDim]
        let bSeq = matmul(xSeq, wB) + bB         // [B, T, stateDim]
        let gateSeq = sigmoid(matmul(xSeq, wGate) + bGate) // [B, T, stateDim]

        var currentState = initialState ?? MLXArray.zeros([B, stateDim])
        var stateSeq = [MLXArray]()
        stateSeq.reserveCapacity(T)

        for t in 0..<T {
            let a_t = aSeq[0..., t, 0...]
            let b_t = bSeq[0..., t, 0...]
            currentState = (a_t * currentState) + b_t
            stateSeq.append(expandedDimensions(currentState, axis: 1))
        }

        let fullStates = concatenated(stateSeq, axis: 1) // [B, T, stateDim]

        // Apply non-linear representation layer
        let proj = matmul(fullStates, wProj) + bProj
        let geluProj = proj * sigmoid(MLXArray(Float(1.702)) * proj)
        let gated = geluProj * gateSeq

        let mean = gated.mean(axis: -1, keepDims: true)
        let variance = ((gated - mean) * (gated - mean)).mean(axis: -1, keepDims: true)
        let normed = (gated - mean) / sqrt(variance + MLXArray(eps))
        let h = (normed * lnGamma) + lnBeta

        let logits = matmul(h, wOut) + bOut
        return (logits, currentState)
    }

    /// Fully associative parallel scan forward pass evaluating recurrence in O(log T) steps.
    public func forwardParallelScan(
        tokens: MLXArray,
        initialState: MLXArray? = nil
    ) -> (logits: MLXArray, finalState: MLXArray) {
        let xSeq = embedding[tokens] // [B, T, embeddingDim]

        let aSeq = sigmoid(matmul(xSeq, wA) + bA) // [B, T, stateDim]
        let bSeq = matmul(xSeq, wB) + bB         // [B, T, stateDim]
        let gateSeq = sigmoid(matmul(xSeq, wGate) + bGate)

        // Associative parallel scan across sequence dimension
        let fullStates = ParallelScanEngine.linearAssociativeScan(
            gates: aSeq,
            inputs: bSeq,
            initialState: initialState
        )

        let T = tokens.dim(1)
        let finalState = fullStates[0..., T - 1, 0...]

        // Non-linear output projection outside recurrence
        let proj = matmul(fullStates, wProj) + bProj
        let geluProj = proj * sigmoid(MLXArray(Float(1.702)) * proj)
        let gated = geluProj * gateSeq

        let mean = gated.mean(axis: -1, keepDims: true)
        let variance = ((gated - mean) * (gated - mean)).mean(axis: -1, keepDims: true)
        let normed = (gated - mean) / sqrt(variance + MLXArray(eps))
        let h = (normed * lnGamma) + lnBeta

        let logits = matmul(h, wOut) + bOut
        return (logits, finalState)
    }

    /// Verifies forward numerical equivalence between sequential scan and parallel scan.
    public func verifyForwardEquivalence(
        tokens: MLXArray,
        initialState: MLXArray? = nil,
        tolerance: Float = 1e-4
    ) -> (maxDiff: Float, mse: Float, isEquivalent: Bool) {
        let (seqLogits, seqFinal) = forwardSequential(tokens: tokens, initialState: initialState)
        let (parLogits, parFinal) = forwardParallelScan(tokens: tokens, initialState: initialState)
        eval(seqLogits, parLogits, seqFinal, parFinal)

        let diffLogits = abs(seqLogits - parLogits)
        let maxDiff = diffLogits.max().item(Float.self)
        let mse = (diffLogits * diffLogits).mean().item(Float.self)

        let stateDiff = abs(seqFinal - parFinal).max().item(Float.self)
        let isEq = (maxDiff <= tolerance) && (stateDiff <= tolerance)

        return (maxDiff, mse, isEq)
    }

    /// Verifies backward autograd gradient equivalence between sequential and parallel scans.
    public func verifyGradientEquivalence(
        tokens: MLXArray,
        targets: MLXArray,
        tolerance: Float = 1e-3
    ) -> (maxGradDiff: Float, areGradientsEquivalent: Bool) {
        let paramKeys = Array(self.parameters.keys).sorted()
        let paramValues = paramKeys.map { self.parameters[$0]! }

        let lossSeqFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
            for (i, k) in paramKeys.enumerated() { pDict[k] = params[i] }
            self.parameters = pDict
            let (logits, _) = self.forwardSequential(tokens: tokens)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targetsExpanded = expandedDimensions(targets, axis: -1)
            let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)
            let loss = -mean(targetLogProbs)
            return [loss]
        }, argumentNumbers: Array(0..<paramValues.count))

        let lossParFn = valueAndGrad({ (params: [MLXArray]) -> [MLXArray] in
            var pDict = [String: MLXArray]()
            for (i, k) in paramKeys.enumerated() { pDict[k] = params[i] }
            self.parameters = pDict
            let (logits, _) = self.forwardParallelScan(tokens: tokens)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let targetsExpanded = expandedDimensions(targets, axis: -1)
            let targetLogProbs = takeAlong(logProbs, targetsExpanded, axis: -1).squeezed(axis: -1)
            let loss = -mean(targetLogProbs)
            return [loss]
        }, argumentNumbers: Array(0..<paramValues.count))

        let (_, gradsSeq) = lossSeqFn(paramValues)
        let (_, gradsPar) = lossParFn(paramValues)

        var maxDiff: Float = 0.0
        for i in 0..<paramValues.count {
            let gSeq = gradsSeq[i]
            let gPar = gradsPar[i]
            eval(gSeq, gPar)
            let diff = abs(gSeq - gPar).max().item(Float.self)
            if diff > maxDiff { maxDiff = diff }
        }

        let isEq = maxDiff <= tolerance
        return (maxDiff, isEq)
    }
}
