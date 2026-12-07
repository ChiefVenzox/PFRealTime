import Foundation
import MLX
import PFNeural

private func statistics(_ actual: [Float], _ reference: [Double]) -> [String: Double] {
    let errors = zip(actual, reference).map { abs(Double($0) - $1) }
    let sorted = errors.sorted()
    let n = max(1, errors.count)
    return [
        "maxAbs": sorted.last ?? 0,
        "meanAbs": errors.reduce(0, +) / Double(n),
        "p95Abs": sorted[min(sorted.count - 1, Int(Double(n - 1) * 0.95))],
        "rms": sqrt(errors.reduce(0) { $0 + $1 * $1 } / Double(n)),
        "maxRelativeFloor1e-6": zip(errors, reference).map { $0 / max(1e-6, abs($1)) }.max() ?? 0,
    ]
}

func projectionReferenceAudit(_ model: PFUnifiedNeuralArchitectureV2_10M,
                              tokens: [Int32], label: String) -> [String: Any] {
    let mem = model.memoryV6
    let xSeq = model.embedding[MLXArray(tokens).reshaped([1, tokens.count])]
    let weights: [(String, MLXArray)] = [
        ("r_fast", mem.wR_fast), ("b_fast", mem.wB_fast), ("g_fast", mem.wG_fast),
        ("r_mid", mem.wR_mid), ("b_mid", mem.wB_mid), ("g_mid", mem.wG_mid),
        ("r_phrase", mem.wR_phrase), ("b_phrase", mem.wB_phrase), ("g_phrase", mem.wG_phrase),
        ("r_slow", mem.wR_slow), ("b_slow", mem.wB_slow), ("g_slow", mem.wG_slow),
        ("r_ultra", mem.wR_ultra), ("b_ultra", mem.wB_ultra), ("g_ultra", mem.wG_ultra),
        ("key", mem.wKey), ("val", mem.wVal), ("query", mem.wQuery),
        ("write_gate", mem.wWriteGate), ("erase_gate", mem.wEraseGate),
    ]
    let fused = matmul(xSeq, concatenated(weights.map(\.1), axis: -1))
    let xRaw = xSeq.asArray(Float.self)
    let totalWidth = weights.reduce(0) { $0 + $1.1.shape[1] }
    var offset = 0
    var rows: [[String: Any]] = []
    for (name, weight) in weights {
        let width = weight.shape[1]
        if name == "r_ultra" || name == "key" || name == "erase_gate" || name == "r_fast" {
            let wRaw = weight.asArray(Float.self)
            let full = matmul(xSeq, weight)
            let cpu = matmul(xSeq, weight, stream: .cpu)
            for pos in [0, tokens.count - 1] {
                let start = pos * mem.embeddingDim
                let x = Array(xRaw[start..<(start + mem.embeddingDim)])
                let step = matmul(MLXArray(x).reshaped([1, mem.embeddingDim]), weight)
                let ref = (0..<width).map { col in
                    (0..<mem.embeddingDim).reduce(0.0) { s, k in
                        s + Double(x[k]) * Double(wRaw[k * width + col])
                    }
                }
                let f = fused[0..., pos, offset..<(offset + width)].reshaped([1, width]).asArray(Float.self)
                let s = full[0..., pos, 0...].reshaped([1, width]).asArray(Float.self)
                let c = cpu[0..., pos, 0...].reshaped([1, width]).asArray(Float.self)
                let z = step.asArray(Float.self)
                rows.append([
                    "projection": name, "position": pos, "width": width,
                    "inputDType": String(describing: xSeq.dtype), "weightDType": String(describing: weight.dtype),
                    "outputDType": String(describing: fused.dtype),
                    "inputShape": xSeq.shape, "inputStrides": xSeq.strides,
                    "weightShape": weight.shape, "weightStrides": weight.strides,
                    "fusedShape": fused.shape, "fusedStrides": fused.strides,
                    "stepShape": step.shape, "stepStrides": step.strides,
                    "inputMaxAbs": x.map { abs(Double($0)) }.max() ?? 0,
                    "weightMaxAbs": wRaw.map { abs(Double($0)) }.max() ?? 0,
                    "referenceMaxAbs": ref.map(abs).max() ?? 0,
                    "fusedVsDouble": statistics(f, ref),
                    "separateSequenceVsDouble": statistics(s, ref),
                    "separateTokenVsDouble": statistics(z, ref),
                    "cpuMatmulVsDouble": statistics(c, ref),
                    "fusedVsSeparateToken": statistics(f, z.map(Double.init)),
                ])
            }
        }
        offset += width
    }
    return ["label": label, "tokens": tokens.map(Int.init), "totalProjectionWidth": totalWidth,
            "reference": "Native Swift Double serial dot using stored Float32 inputs and weights",
            "rows": rows]
}
