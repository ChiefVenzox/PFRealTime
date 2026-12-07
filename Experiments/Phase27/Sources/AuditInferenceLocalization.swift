import Foundation
import MLX
import MLXRandom
import PFByteEngine
import PFNeural
import PFTraining

extension Phase27AuditContext {
    func inferenceLocalization() throws -> [String: Any] {
        func forward(_ m: PFUnifiedNeuralArchitectureV2_10M, tokens: [Int32], metal: Bool) -> [Float] {
            m.memoryV6.useAcceleratedMetalKernels = metal
            let (z, _, _, _) = m.forwardSequence(tokens: MLXArray(tokens).reshaped([1, tokens.count]), isDocumentStart: true)
            eval(z)
            return z.asArray(Float.self)
        }
        func step(_ m: PFUnifiedNeuralArchitectureV2_10M, tokens: [Int32]) -> [Float] {
            var state: [String: MLXArray]? = nil
            var output: [Float] = []
            for token in tokens {
                let (z, next, _, _, _) = m.forwardStepOpaque(tokenID: token, state: state, allowEarlyExit: false)
                eval(z)
                output += z.asArray(Float.self)
                state = next
            }
            return output
        }
        func positional(_ a: [Float], _ b: [Float], vocab: Int) -> [Double] {
            guard a.count == b.count else { return [Double.infinity] }
            return (0..<(a.count / vocab)).map { pos in
                let start = pos * vocab
                return (0..<vocab).reduce(0.0) { max($0, abs(Double(a[start + $1]) - Double(b[start + $1]))) }
            }
        }
        func jsd(_ a: [Float], _ b: [Float], vocab: Int) -> [Double] {
            guard a.count == b.count else { return [Double.infinity] }
            return (0..<(a.count / vocab)).map { pos in
                let start = pos * vocab
                let aa = Array(a[start..<(start + vocab)]).map(Double.init)
                let bb = Array(b[start..<(start + vocab)]).map(Double.init)
                let ma = aa.max() ?? 0, mb = bb.max() ?? 0
                let ea = aa.map { exp($0 - ma) }, eb = bb.map { exp($0 - mb) }
                let sa = ea.reduce(0, +), sb = eb.reduce(0, +)
                var divergence = 0.0
                for i in 0..<vocab {
                    let p = max(1e-15, ea[i] / sa), q = max(1e-15, eb[i] / sb)
                    let middle = (p + q) / 2
                    divergence += (p * log(p / middle) + q * log(q / middle)) / 2
                }
                return divergence
            }
        }
        func run(_ label: String, _ m: PFUnifiedNeuralArchitectureV2_10M, _ tokens: [Int32]) -> [String: Any] {
            let metal = forward(m, tokens: tokens, metal: true)
            let sequential = forward(m, tokens: tokens, metal: false)
            let incremental = step(m, tokens: tokens)
            m.memoryV6.useAcceleratedMetalKernels = true
            let ms = positional(metal, sequential, vocab: m.vocabSize)
            let si = positional(sequential, incremental, vocab: m.vocabSize)
            let mi = positional(metal, incremental, vocab: m.vocabSize)
            let msJSD = jsd(metal, sequential, vocab: m.vocabSize)
            let siJSD = jsd(sequential, incremental, vocab: m.vocabSize)
            let miJSD = jsd(metal, incremental, vocab: m.vocabSize)
            var mismatches: [Int] = []
            for pos in 0..<tokens.count {
                let start = pos * m.vocabSize
                let a = Array(metal[start..<(start + m.vocabSize)])
                let b = Array(incremental[start..<(start + m.vocabSize)])
                if a.enumerated().max(by: { $0.element < $1.element })?.offset !=
                    b.enumerated().max(by: { $0.element < $1.element })?.offset { mismatches.append(pos) }
            }
            return ["label": label, "tokenCount": tokens.count, "tokens": tokens.map(Int.init),
                    "metalVsSequentialByPosition": ms, "sequentialVsStepByPosition": si,
                    "metalVsStepByPosition": mi, "metalVsStepArgmaxMismatchPositions": mismatches,
                    "metalVsStepJSDByPositionNats": miJSD,
                    "metalVsSequentialMax": ms.max() ?? 0,
                    "sequentialVsStepMax": si.max() ?? 0,
                    "metalVsStepMax": mi.max() ?? 0,
                    "metalVsSequentialMaxJSDNats": msJSD.max() ?? 0,
                    "sequentialVsStepMaxJSDNats": siJSD.max() ?? 0,
                    "metalVsStepMaxJSDNats": miJSD.max() ?? 0,
                    "metalMaxAbsLogit": metal.map { abs(Double($0)) }.max() ?? 0]
        }
        let plain = Array("Hello, dünya! Testing 123.".utf8).map(Int32.init)
        let leadingReset = [Int32(ByteEncoder.resetTokenId)] + PFLanguageConditioningEngine.prefixTokens(for: "en") + Array("Hello, world!".utf8).map(Int32.init)
        let middleReset = Array("hello".utf8).map(Int32.init) + [Int32(ByteEncoder.resetTokenId)] + Array("world".utf8).map(Int32.init)
        let dialogue = PFPhase27DialogueFormatter.encodeInferencePrompt(userPrompt: "What is two plus two?", language: "en", isFreshConversation: true)
        MLXRandom.seed(seed)
        let random = PFUnifiedNeuralArchitectureV2_10M()
        let entries: [[String: Any]] = [
            run("trained_plain", model, plain),
            run("trained_leading_reset", model, leadingReset),
            run("trained_middle_reset", model, middleReset),
            run("trained_dialogue", model, dialogue),
            run("random_plain", random, plain),
            run("random_leading_reset", random, leadingReset),
        ]
        let result: [String: Any] = ["seed": seed, "entries": entries,
                                     "metalScanEnabledInProduction": true,
                                     "thresholdMaxAbsLogitDifference": 0.02]
        try writeJSON(result, "experiment027_inference_localization.json")
        return result
    }
}
