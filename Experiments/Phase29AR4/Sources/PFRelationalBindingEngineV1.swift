import Foundation
import MLX
import MLXRandom
import PFByteEngine
import PFNeural

/// Isolated research pathway. The Delta update itself is the existing PFNeural implementation.
/// This module tests learned byte-stream addressing, write eligibility and frozen-backbone isolation.
final class PFRelationalBindingEngineV1 {
    static let hiddenDim = 48
    static let keyDim = 24
    static let valueDim = 24
    static let vocabSize = 264

    let mode: String // "memory" or parameter-matched "recurrent"
    var parameters: [String: MLXArray]

    struct State {
        let hidden: MLXArray
        let memory: MLXArray
    }

    init(mode: String, seed: UInt64) {
        precondition(mode == "memory" || mode == "recurrent")
        self.mode = mode
        MLXRandom.seed(seed)
        let h = Self.hiddenDim, k = Self.keyDim, v = Self.valueDim
        let s = Float(1 / sqrt(Double(h)))
        parameters = [
            "embedding": MLXRandom.normal([Self.vocabSize, h]) * s,
            "wInput": MLXRandom.normal([h, h]) * s,
            "wRecurrent": MLXRandom.normal([h, h]) * s,
            "bHidden": MLXArray.zeros([h]),
            "wAddress": MLXRandom.normal([h, k]) * s,
            "bAddress": MLXArray.zeros([k]),
            "wValue": MLXRandom.normal([h, v]) * s,
            "bValue": MLXArray.zeros([v]),
            "wBridge": MLXRandom.normal([k, v]) * Float(1 / sqrt(Double(k))),
            "wWrite": MLXRandom.normal([h, 1]) * s,
            "bWrite": MLXArray([Float(-2)]),
            "wRead": MLXRandom.normal([h, 1]) * s,
            "bRead": MLXArray.zeros([1]),
            "wOutput": MLXRandom.normal([h + v, Self.vocabSize]) * Float(1 / sqrt(Double(h + v))),
            "bOutput": MLXArray.zeros([Self.vocabSize]),
        ]
    }

    var parameterCount: Int { parameters.values.reduce(0) { $0 + $1.shape.reduce(1, *) } }
    var stateElements: Int { Self.hiddenDim + Self.valueDim * Self.keyDim }
    func initialState() -> State {
        State(hidden: MLXArray.zeros([1, Self.hiddenDim]),
              memory: MLXArray.zeros([1, Self.valueDim, Self.keyDim]))
    }

    private func normalize(_ x: MLXArray) -> MLXArray {
        x / maximum(sqrt((x * x).sum(axis: -1, keepDims: true)), MLXArray(Float(1e-6)))
    }

    func forward(tokens: [Int32], initialState: State? = nil,
                 accelerated: Bool = true, disableMemory: Bool = false,
                 disableWrites: Bool = false, disableReads: Bool = false) -> (logits: MLXArray, state: State) {
        precondition(!tokens.isEmpty)
        let p = parameters
        var hidden = initialState?.hidden ?? MLXArray.zeros([1, Self.hiddenDim])
        var rows: [MLXArray] = []
        rows.reserveCapacity(tokens.count)
        for token in tokens {
            if token == Int32(ByteEncoder.resetTokenId) { hidden = MLXArray.zeros([1, Self.hiddenDim]) }
            let x = p["embedding"]![Int(token)].reshaped([1, Self.hiddenDim])
            hidden = tanh(matmul(x, p["wInput"]!) + matmul(hidden, p["wRecurrent"]!) + p["bHidden"]!)
            rows.append(hidden.reshaped([1, 1, Self.hiddenDim]))
        }
        let hSeq = concatenated(rows, axis: 1)
        let address = normalize(matmul(hSeq, p["wAddress"]!) + p["bAddress"]!)
        let value = tanh(matmul(hSeq, p["wValue"]!) + matmul(address, p["wBridge"]!) + p["bValue"]!)
        let write = sigmoid(matmul(hSeq, p["wWrite"]!) + p["bWrite"]!) * Float(0.98)
        let read = sigmoid(matmul(hSeq, p["wRead"]!) + p["bRead"]!)
        let beta = disableWrites ? write * Float(0) : write
        let resetMask = MLXArray(tokens.map { $0 == Int32(ByteEncoder.resetTokenId) ? Float(0) : Float(1) }).reshaped([1, tokens.count])
        let startMemory = initialState?.memory ?? MLXArray.zeros([1, Self.valueDim, Self.keyDim])
        let retrieved: MLXArray
        let finalMemory: MLXArray
        if mode == "memory" {
            let output = accelerated ?
                PFDeltaRuleMetalEngine.runMetalFused(
                    kSeq: address, vSeq: value, qSeq: address,
                    betaSeq: beta.squeezed(axis: -1), m0: startMemory, resetMask: resetMask) :
                PFDeltaRuleMetalEngine.runSequentialReference(
                    kSeq: address, vSeq: value, qSeq: address,
                    betaSeq: beta.squeezed(axis: -1), m0: startMemory, resetMask: resetMask)
            retrieved = output.readoutSeq * read
            finalMemory = output.finalMemory
        } else {
            // Same trainable tensors, but no matrix storage or associative lookup.
            retrieved = value * beta * read
            finalMemory = startMemory
        }
        let feature = concatenated([hSeq, (disableMemory || disableReads) ? retrieved * Float(0) : retrieved], axis: -1)
        let logits = matmul(feature, p["wOutput"]!) + p["bOutput"]!
        return (logits, State(hidden: hidden, memory: finalMemory))
    }

    func loss(_ example: R4Example, accelerated: Bool = true) -> MLXArray {
        let tokens = example.tokens
        let (logits, _) = forward(tokens: Array(tokens.dropLast()), accelerated: accelerated)
        let targets = MLXArray(Array(tokens.dropFirst())).reshaped([1, tokens.count - 1, 1])
        let logProb = logits - logSumExp(logits, axis: -1, keepDims: true)
        let tokenLoss = -takeAlong(logProb, targets, axis: -1).squeezed(axis: -1)
        let mask = MLXArray(Array(example.mask.dropFirst())).reshaped([1, tokens.count - 1])
        return (tokenLoss * mask).sum() / maximum(mask.sum(), MLXArray(Float(1)))
    }

    func generate(_ prompt: [Int32], maxBytes: Int = 12,
                  disableMemory: Bool = false, disableWrites: Bool = false,
                  disableReads: Bool = false) -> String {
        let prefix = forward(tokens: prompt, accelerated: true,
                             disableMemory: disableMemory, disableWrites: disableWrites,
                             disableReads: disableReads)
        eval(prefix.logits, prefix.state.hidden, prefix.state.memory)
        var state = prefix.state
        var last = prefix.logits[0..., (prompt.count - 1)..<prompt.count, 0...]
        var result: [UInt8] = []
        for _ in 0..<maxBytes {
            let values = last.reshaped([Self.vocabSize]).asArray(Float.self)
            let choice = values.indices.max { values[$0] < values[$1] } ?? 0
            if choice == 10 || choice >= 256 { break }
            result.append(UInt8(choice))
            let next = forward(tokens: [Int32(choice)], initialState: state, accelerated: false,
                               disableMemory: disableMemory, disableWrites: disableWrites,
                               disableReads: disableReads)
            eval(next.logits, next.state.hidden, next.state.memory)
            state = next.state
            last = next.logits
        }
        return String(decoding: result, as: UTF8.self)
    }
}
