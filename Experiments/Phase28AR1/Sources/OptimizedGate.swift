import Foundation
import MLX
import PFCore
import PFByteEngine
import PFNeural
import PFTraining

func optimizedGateAudit(_ model: PFUnifiedNeuralArchitectureV2_10M, mode: String) -> [String: Any] {
    let plain = Array("Hello, dünya! Testing 123.".utf8).map(Int32.init)
    let leading = [Int32(ByteEncoder.resetTokenId)] + PFLanguageConditioningEngine.prefixTokens(for: "en") + Array("Hello, world!".utf8).map(Int32.init)
    let middle = Array("hello".utf8).map(Int32.init) + [Int32(ByteEncoder.resetTokenId)] + Array("world".utf8).map(Int32.init)
    let dialogue = PFPhase27DialogueFormatter.encodeInferencePrompt(userPrompt: "What is two plus two?", language: "en", isFreshConversation: true)
    let suites = [("plain", plain), ("leading_reset", leading), ("middle_reset", middle), ("dialogue", dialogue)]
    let started = Date()
    var results: [[String: Any]] = []
    for (label, ids) in suites {
        let (full, _, _, _) = model.forwardSequence(tokens: MLXArray(ids).reshaped([1, ids.count]), isDocumentStart: true)
        eval(full)
        let fullRaw = full.asArray(Float.self)
        var state: PFAdaptiveMemoryV6.MemoryStateV6? = nil
        var differences: [Double] = []
        var centered: [Double] = []
        var divergences: [Double] = []
        var mismatches: [[String: Any]] = []
        var nonfinite = 0
        for (t, id) in ids.enumerated() {
            let (z, next, _, _, _) = model.forwardStep(tokenID: id, state: state, computeEntropy: false)
            eval(z)
            let step = z.asArray(Float.self)
            state = (stopGradient(next.sFast), stopGradient(next.sMid), stopGradient(next.sPhrase),
                     stopGradient(next.sSlow), stopGradient(next.sUltra), stopGradient(next.matrixMem))
            let fullRow = Array(fullRaw[(t * model.vocabSize)..<((t + 1) * model.vocabSize)])
            let fullMean = Double(fullRow.reduce(0, +)) / Double(fullRow.count)
            let stepMean = Double(step.reduce(0, +)) / Double(step.count)
            for (a, b) in zip(fullRow, step) {
                differences.append(abs(Double(a) - Double(b)))
                centered.append(abs((Double(a) - fullMean) - (Double(b) - stepMean)))
                if !a.isFinite || !b.isFinite { nonfinite += 1 }
            }
            divergences.append(jsd(fullRow, step))
            let fa = argmax(fullRow), sa = argmax(step)
            if fa != sa {
                mismatches.append(["position": t, "fullArgmax": fa, "stepArgmax": sa,
                                   "fullTopTwoGap": topTwoGap(fullRow), "stepTopTwoGap": topTwoGap(step)])
            }
        }
        let sorted = differences.sorted()
        let mean = differences.reduce(0, +) / Double(max(1, differences.count))
        results.append([
            "label": label, "positions": ids.count, "tokens": ids.map(Int.init),
            "maxRawAbsLogit": sorted.last ?? 0, "meanRawAbsLogit": mean,
            "p95RawAbsLogit": sorted[min(sorted.count - 1, Int(Double(sorted.count - 1) * 0.95))],
            "maxCenteredAbsLogitDiagnostic": centered.max() ?? 0,
            "maxJSDNatsDiagnostic": divergences.max() ?? 0,
            "argmaxMismatches": mismatches, "nonfiniteLogits": nonfinite,
        ])
    }
    let maxRaw = results.map { $0["maxRawAbsLogit"] as! Double }.max() ?? 0
    let allMismatches = results.flatMap { $0["argmaxMismatches"] as! [[String: Any]] }
    let unexplained = allMismatches.filter {
        ($0["fullTopTwoGap"] as! Double) > 0.02 || ($0["stepTopTwoGap"] as! Double) > 0.02
    }
    return ["projectionMode": mode, "suites": results, "maximumRawAbsLogit": maxRaw,
            "gateA1ProbePass": maxRaw <= 0.02 && unexplained.isEmpty &&
                results.allSatisfy { ($0["nonfiniteLogits"] as! Int) == 0 },
            "unexplainedArgmaxDisagreements": unexplained,
            "elapsedSeconds": Date().timeIntervalSince(started),
            "peakRSSBytes": MemoryTracker.peakResidentMemoryBytes()]
}
