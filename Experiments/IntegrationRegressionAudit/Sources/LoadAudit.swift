import Foundation
import MLX
import MLXRandom
import PFNeural
import PFTraining

func runLoadAudit(_ checkpoint: URL, label: String) throws {
    let metadata = try JSONSerialization.jsonObject(with: Data(contentsOf: checkpoint.appendingPathComponent("metadata.json"))) as! [String: Any]
    let shapes = try JSONSerialization.jsonObject(with: Data(contentsOf: checkpoint.appendingPathComponent("shapes.json"))) as! [String: [Int]]
    let weightData = try Data(contentsOf: checkpoint.appendingPathComponent("weights.bin"))
    let weightMap = (try? PropertyListSerialization.propertyList(from: weightData, format: nil)) as? [String: [Float]] ?? [:]
    MLXRandom.seed(290501)
    let model = PFUnifiedNeuralArchitectureV3_10M_Delta()
    let before = Dictionary(uniqueKeysWithValues: model.parameters.map { ($0.key, tensorSHA($0.value)) })
    let loaded = model.loadCheckpointBundle(from: checkpoint)
    let after = model.parameters
    let afterDigests = Dictionary(uniqueKeysWithValues: after.map { ($0.key, tensorSHA($0.value)) })
    var rows: [[String: Any]] = []
    for key in after.keys.sorted() {
        let actual = after[key]!.asArray(Float.self)
        let expected = weightMap[key]
        let delta = expected?.count == actual.count ? zip(actual, expected!).map { abs(Double($0)-Double($1)) } : []
        rows.append(["parameter": key, "shape": after[key]!.shape, "dtype": "float32",
                     "count": actual.count, "canonicalTensorSHA256": afterDigests[key]!,
                     "expectedTensorSHA256": expected.map { auditSHA(floatData($0)) } as Any? ?? NSNull(),
                     "shapeDeclared": shapes[key] as Any? ?? NSNull(),
                     "maxAbsoluteDifference": delta.max() as Any? ?? NSNull(),
                     "meanAbsoluteDifference": delta.isEmpty ? NSNull() : delta.reduce(0,+)/Double(delta.count) as Any,
                     "unchangedFromRandomInitialization": before[key] == afterDigests[key]])
    }
    let optimizerURL = checkpoint.appendingPathComponent("optimizer_state.bin")
    var optimizer: [String: Any] = ["present": FileManager.default.fileExists(atPath: optimizerURL.path)]
    if let data = try? Data(contentsOf: optimizerURL),
       let original = (try? PropertyListSerialization.propertyList(from: data, format: nil)) as? [String: Any] {
        let opt = PFFP32MetalAdamW(learningRate: 1e-4)
        let accepted = opt.restoreBinaryState(data)
        let exported = opt.exportBinaryState().flatMap {
            (try? PropertyListSerialization.propertyList(from: $0, format: nil)) as? [String: Any]
        }
        let om = original["m"] as? [String: Data] ?? [:]
        let ov = original["v"] as? [String: Data] ?? [:]
        let em = exported?["m"] as? [String: Data] ?? [:]
        let ev = exported?["v"] as? [String: Data] ?? [:]
        optimizer = ["present": true, "restoreReturnedTrue": accepted,
                     "metadataGlobalStep": metadata["globalStep"] as? Int ?? -1,
                     "storedOptimizerStep": original["stepCount"] as? Int ?? -1,
                     "restoredOptimizerStep": opt.stepCount,
                     "storedMomentKeyCount": om.count,
                     "restoredMomentKeyCount": em.count,
                     "storedMomentKeysMatchModel": Set(om.keys) == Set(after.keys) && Set(ov.keys) == Set(after.keys),
                     "restoredMomentKeysMatchModel": Set(em.keys) == Set(after.keys) && Set(ev.keys) == Set(after.keys),
                     "momentBytesEqual": om == em && ov == ev,
                     "storedMomentMissingKeys": Array(Set(after.keys).subtracting(om.keys)).sorted(),
                     "restoredMomentMissingKeys": Array(Set(after.keys).subtracting(em.keys)).sorted()]
    }
    let recurrentURL = checkpoint.appendingPathComponent("recurrent_state.bin")
    var recurrent: [String: Any] = ["present": FileManager.default.fileExists(atPath: recurrentURL.path),
                                    "restoredByLoadCheckpointBundle": false]
    if let bytes = try? Data(contentsOf: recurrentURL),
       let state = (try? PropertyListSerialization.propertyList(from: bytes, format: nil)) as? [String: Any],
       let tensors = state["tensors"] as? [String: [Float]] {
        recurrent["storedTensorNames"] = tensors.keys.sorted()
        recurrent["storedTensorCount"] = tensors.count
        recurrent["allStoredValuesZero"] = tensors.values.allSatisfy { $0.allSatisfy { $0 == 0 } }
        recurrent["sha256"] = auditSHA(bytes)
    }
    let currentKeys = Set(after.keys), weightKeys = Set(weightMap.keys)
    let result: [String: Any] = ["label": label, "checkpoint": checkpoint.path,
        "metadataArchitecture": metadata["architecture"] as? String ?? "missing",
        "metadataGlobalStep": metadata["globalStep"] as? Int ?? -1,
        "metadataCumulativeSupervisedBytes": metadata["cumulativeSupervisedBytes"] as? Int ?? -1,
        "metadataWeightSHA256": metadata["weightsSHA256"] as? String ?? "missing",
        "actualWeightSHA256": auditSHA(weightData),
        "loaderAccepted": loaded != nil,
        "parameterCount": model.parameterCount,
        "modelParameterKeyCount": currentKeys.count,
        "checkpointWeightKeyCount": weightKeys.count,
        "missingWeightKeys": Array(currentKeys.subtracting(weightKeys)).sorted(),
        "unexpectedWeightKeys": Array(weightKeys.subtracting(currentKeys)).sorted(),
        "anyParameterMutatedOnRejectedLoad": loaded == nil && before != afterDigests,
        "allLoadedTensorsIdentical": loaded != nil && rows.allSatisfy { ($0["maxAbsoluteDifference"] as? Double) == 0 },
        "tensorRows": rows, "optimizer": optimizer, "recurrent": recurrent,
        "schedulerStatePresent": FileManager.default.fileExists(atPath: checkpoint.appendingPathComponent("scheduler_state.json").path),
        "loadedTupleStep": loaded?.step as Any? ?? NSNull(),
        "loadedTupleCumulativeBytes": loaded?.cumulativeBytes as Any? ?? NSNull(),
        "memory": auditMemory()]
    try auditWrite(result, to: "load_\(label).json")
    print("LOAD \(label) accepted=\(loaded != nil) keys=\(weightKeys.count)/\(currentKeys.count)")
}
