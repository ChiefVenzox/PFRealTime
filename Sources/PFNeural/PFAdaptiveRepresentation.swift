import Foundation
import MLX
import MLXRandom
import PFCore
import PFByteEngine

/// PFAdaptiveRepresentation: Discovers internal hierarchical representations directly
/// from raw UTF-8 byte streams without predefined conventional tokenizers (BPE / WordPiece).
/// Strictly preserves causal processing (zero future-byte leakage) and lossless byte reconstruction.
public final class PFAdaptiveRepresentation: @unchecked Sendable {
    public let vocabSize: Int
    public let byteEmbeddingDim: Int
    public let macroDim: Int
    public let hiddenDim: Int

    public let embedding: ByteEmbedding

    // Causal dynamic boundary predictor: b_t = sigmoid(W_bound * x_t + U_bound * h_{t-1} + b_bound)
    public var wBound: MLXArray       // [byteEmbeddingDim, 1]
    public var uBound: MLXArray       // [hiddenDim, 1]
    public var bBound: MLXArray       // [1]

    // Fast local byte transition cell
    public var wByteIn: MLXArray      // [byteEmbeddingDim, hiddenDim]
    public var wByteState: MLXArray   // [hiddenDim, hiddenDim]
    public var bByteState: MLXArray   // [hiddenDim]
    public var wByteGate: MLXArray    // [byteEmbeddingDim + hiddenDim, hiddenDim]
    public var bByteGate: MLXArray    // [hiddenDim]

    // Slow macro segment state transition cell
    public var wMacroIn: MLXArray     // [hiddenDim, macroDim]
    public var wMacroState: MLXArray  // [macroDim, macroDim]
    public var bMacroState: MLXArray  // [macroDim]
    public var wMacroGate: MLXArray   // [hiddenDim + macroDim, macroDim]
    public var bMacroGate: MLXArray   // [macroDim]

    // Fusion & Output projection to byte vocabulary
    public var wFuse: MLXArray        // [hiddenDim + macroDim, hiddenDim]
    public var bFuse: MLXArray        // [hiddenDim]
    public var lnGamma: MLXArray      // [hiddenDim]
    public var lnBeta: MLXArray       // [hiddenDim]
    public var wOut: MLXArray         // [hiddenDim, vocabSize]
    public var bOut: MLXArray         // [vocabSize]
    private let eps: Float = 1e-5

    public init(
        vocabSize: Int = 264,
        byteEmbeddingDim: Int = 96,
        hiddenDim: Int = 160,
        macroDim: Int = 160
    ) {
        self.vocabSize = vocabSize
        self.byteEmbeddingDim = byteEmbeddingDim
        self.hiddenDim = hiddenDim
        self.macroDim = macroDim

        self.embedding = ByteEmbedding(vocabSize: vocabSize, embeddingDim: byteEmbeddingDim, includeTemporal: false)

        let bScale = Float(1.0 / sqrt(Double(byteEmbeddingDim)))
        let hScale = Float(1.0 / sqrt(Double(hiddenDim)))
        let mScale = Float(1.0 / sqrt(Double(macroDim)))

        // Boundary predictor
        self.wBound = MLXRandom.normal([byteEmbeddingDim, 1]) * bScale
        self.uBound = MLXRandom.normal([hiddenDim, 1]) * hScale
        // Biased slightly negative so boundaries are not triggered on every single byte (~every 3-5 bytes)
        self.bBound = MLXArray([Float](repeating: -1.0, count: 1))

        // Byte cell
        self.wByteIn = MLXRandom.normal([byteEmbeddingDim, hiddenDim]) * bScale
        self.wByteState = MLXRandom.normal([hiddenDim, hiddenDim]) * hScale
        self.bByteState = MLXArray.zeros([hiddenDim])
        self.wByteGate = MLXRandom.normal([byteEmbeddingDim + hiddenDim, hiddenDim]) * hScale
        self.bByteGate = MLXArray.zeros([hiddenDim])

        // Macro cell
        self.wMacroIn = MLXRandom.normal([hiddenDim, macroDim]) * hScale
        self.wMacroState = MLXRandom.normal([macroDim, macroDim]) * mScale
        self.bMacroState = MLXArray.zeros([macroDim])
        self.wMacroGate = MLXRandom.normal([hiddenDim + macroDim, macroDim]) * mScale
        self.bMacroGate = MLXArray.zeros([macroDim])

        // Fusion & Output
        self.wFuse = MLXRandom.normal([hiddenDim + macroDim, hiddenDim]) * hScale
        self.bFuse = MLXArray.zeros([hiddenDim])
        self.lnGamma = MLXArray.ones([hiddenDim])
        self.lnBeta = MLXArray.zeros([hiddenDim])
        self.wOut = MLXRandom.normal([hiddenDim, vocabSize]) * hScale
        self.bOut = MLXArray.zeros([vocabSize])
    }

    public var parameters: [String: MLXArray] {
        get {
            var dict = [String: MLXArray]()
            for (k, v) in embedding.parameters { dict["emb.\(k)"] = v }
            dict["wBound"] = wBound; dict["uBound"] = uBound; dict["bBound"] = bBound
            dict["wByteIn"] = wByteIn; dict["wByteState"] = wByteState; dict["bByteState"] = bByteState
            dict["wByteGate"] = wByteGate; dict["bByteGate"] = bByteGate
            dict["wMacroIn"] = wMacroIn; dict["wMacroState"] = wMacroState; dict["bMacroState"] = bMacroState
            dict["wMacroGate"] = wMacroGate; dict["bMacroGate"] = bMacroGate
            dict["wFuse"] = wFuse; dict["bFuse"] = bFuse
            dict["lnGamma"] = lnGamma; dict["lnBeta"] = lnBeta
            dict["wOut"] = wOut; dict["bOut"] = bOut
            return dict
        }
        set {
            var embDict = [String: MLXArray]()
            for (k, v) in newValue {
                if k.hasPrefix("emb.") { embDict[String(k.dropFirst(4))] = v }
                else if k == "wBound"      { wBound = v }
                else if k == "uBound"      { uBound = v }
                else if k == "bBound"      { bBound = v }
                else if k == "wByteIn"     { wByteIn = v }
                else if k == "wByteState"  { wByteState = v }
                else if k == "bByteState"  { bByteState = v }
                else if k == "wByteGate"   { wByteGate = v }
                else if k == "bByteGate"   { bByteGate = v }
                else if k == "wMacroIn"    { wMacroIn = v }
                else if k == "wMacroState" { wMacroState = v }
                else if k == "bMacroState" { bMacroState = v }
                else if k == "wMacroGate"  { wMacroGate = v }
                else if k == "bMacroGate"  { bMacroGate = v }
                else if k == "wFuse"       { wFuse = v }
                else if k == "bFuse"       { bFuse = v }
                else if k == "lnGamma"     { lnGamma = v }
                else if k == "lnBeta"      { lnBeta = v }
                else if k == "wOut"        { wOut = v }
                else if k == "bOut"        { bOut = v }
            }
            if !embDict.isEmpty { embedding.parameters = embDict }
        }
    }

    public var trainableParameterCount: Int {
        parameters.values.reduce(0) { $0 + $1.size }
    }

    /// Incremental step forward pass updating byte-level and macro-level representations.
    public func step(
        token: Int,
        byteState: MLXArray,
        macroState: MLXArray
    ) -> (nextByteState: MLXArray, nextMacroState: MLXArray, logits: MLXArray, boundaryProb: Float) {
        let tokArr = MLXArray([Int32(token)]).reshaped([1, 1])
        let x = embedding(tokens: tokArr).squeezed(axis: 1) // [1, byteEmbeddingDim]

        // 1. Predict causal boundary
        let bLogit = matmul(x, wBound) + matmul(byteState, uBound) + bBound
        let bProb = sigmoid(bLogit)
        let bVal = bProb.item(Float.self)

        // 2. Local byte recurrent transition
        let uByte = matmul(x, wByteIn)
        let rByte = matmul(byteState, wByteState)
        let cByte = tanh(uByte + rByte + bByteState)
        let gByte = sigmoid(matmul(concatenated([x, byteState], axis: -1), wByteGate) + bByteGate)
        let nextBState = ((MLXArray(Float(1.0)) - gByte) * byteState) + (gByte * cByte)

        // 3. Macro segment transition triggered causally by boundary probability
        let uMacro = matmul(nextBState, wMacroIn)
        let rMacro = matmul(macroState, wMacroState)
        let cMacro = tanh(uMacro + rMacro + bMacroState)
        let gMacro = sigmoid(matmul(concatenated([nextBState, macroState], axis: -1), wMacroGate) + bMacroGate)
        let proposedMacro = ((MLXArray(Float(1.0)) - gMacro) * macroState) + (gMacro * cMacro)

        // Soft interpolation based on boundary probability: only update macro state when boundary is active
        let nextMState = ((MLXArray(Float(1.0)) - bProb) * macroState) + (bProb * proposedMacro)

        // 4. Hierarchical Fusion
        let fusedIn = concatenated([nextBState, nextMState], axis: -1)
        let fusedH = tanh(matmul(fusedIn, wFuse) + bFuse)

        // LayerNorm
        let mean = fusedH.mean(axis: -1, keepDims: true)
        let diff = fusedH - mean
        let variance = (diff * diff).mean(axis: -1, keepDims: true)
        let normed = diff / sqrt(variance + MLXArray(eps))
        let h = (normed * lnGamma) + lnBeta

        let logits = matmul(h, wOut) + bOut
        return (nextBState, nextMState, logits, bVal)
    }

    /// Sequence forward pass for training with effective compression ratio reporting.
    public func forwardSequence(
        tokens: MLXArray,
        initByteState: MLXArray? = nil,
        initMacroState: MLXArray? = nil
    ) -> (logits: MLXArray, finalByteState: MLXArray, finalMacroState: MLXArray, compressionRatio: Float) {
        let (logits, b, m, ratio, _) = forwardSequenceWithFused(
            tokens: tokens,
            initByteState: initByteState,
            initMacroState: initMacroState
        )
        return (logits, b, m, ratio)
    }

    /// Accelerated sequence forward pass returning fused representations directly,
    /// avoiding redundant secondary iteration loops in composite architectures.
    public func forwardSequenceWithFused(
        tokens: MLXArray,
        initByteState: MLXArray? = nil,
        initMacroState: MLXArray? = nil
    ) -> (logits: MLXArray, finalByteState: MLXArray, finalMacroState: MLXArray, compressionRatio: Float, fusedSequence: MLXArray) {
        let B = tokens.dim(0)
        let T = tokens.dim(1)
        let xSeq = embedding(tokens: tokens) // [B, T, byteEmbeddingDim]

        var curB = initByteState ?? MLXArray.zeros([B, hiddenDim])
        var curM = initMacroState ?? MLXArray.zeros([B, macroDim])
        var logitsList = [MLXArray]()
        logitsList.reserveCapacity(T)
        var fusedList = [MLXArray]()
        fusedList.reserveCapacity(T)

        var boundaryCount = 0

        for t in 0..<T {
            let xT = xSeq[0..., t, 0...] // [B, byteEmbeddingDim]

            let bLogit = matmul(xT, wBound) + matmul(curB, uBound) + bBound
            let bProb = sigmoid(bLogit)

            if bProb.mean().item(Float.self) > 0.5 {
                boundaryCount += 1
            }

            let uByte = matmul(xT, wByteIn)
            let rByte = matmul(curB, wByteState)
            let cByte = tanh(uByte + rByte + bByteState)
            let gByte = sigmoid(matmul(concatenated([xT, curB], axis: -1), wByteGate) + bByteGate)
            curB = ((MLXArray(Float(1.0)) - gByte) * curB) + (gByte * cByte)

            let uMacro = matmul(curB, wMacroIn)
            let rMacro = matmul(curM, wMacroState)
            let cMacro = tanh(uMacro + rMacro + bMacroState)
            let gMacro = sigmoid(matmul(concatenated([curB, curM], axis: -1), wMacroGate) + bMacroGate)
            let propMacro = ((MLXArray(Float(1.0)) - gMacro) * curM) + (gMacro * cMacro)
            curM = ((MLXArray(Float(1.0)) - bProb) * curM) + (bProb * propMacro)

            let fusedIn = concatenated([curB, curM], axis: -1)
            let fusedH = tanh(matmul(fusedIn, wFuse) + bFuse)

            let mean = fusedH.mean(axis: -1, keepDims: true)
            let diff = fusedH - mean
            let variance = (diff * diff).mean(axis: -1, keepDims: true)
            let normed = diff / sqrt(variance + MLXArray(eps))
            let h = (normed * lnGamma) + lnBeta

            let stepLogits = matmul(h, wOut) + bOut
            logitsList.append(expandedDimensions(stepLogits, axis: 1))
            fusedList.append(expandedDimensions(h, axis: 1))
        }

        let fullLogits = concatenated(logitsList, axis: 1)
        let fusedSequence = concatenated(fusedList, axis: 1)
        let effectiveBoundaries = max(boundaryCount, 1)
        let compressionRatio = Float(T) / Float(effectiveBoundaries)

        return (fullLogits, curB, curM, compressionRatio, fusedSequence)
    }
}
