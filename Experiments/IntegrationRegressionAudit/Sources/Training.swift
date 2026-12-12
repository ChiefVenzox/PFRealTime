import Foundation
import Dispatch
import Darwin
import MLX
import PFCore
import PFNeural
import PFTraining

private struct Tape: Decodable {
    struct Row: Decodable { let id: String; let tokens: [Int32]; let mask: [Float] }
    let seed: Int
    let condition: String
    let rows: [Row]
}

private final class StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var signalValue: String?
    func request(_ name: String) { lock.lock(); signalValue = name; lock.unlock() }
    var signal: String? { lock.lock(); defer { lock.unlock() }; return signalValue }
}

private func optimizerDigests(_ optimizer: PFFP32MetalAdamW) -> [String: Any] {
    guard let data = optimizer.exportBinaryState(),
          let dict = (try? PropertyListSerialization.propertyList(from: data, format: nil)) as? [String: Any] else {
        return ["available": false]
    }
    let m = dict["m"] as? [String: Data] ?? [:]
    let v = dict["v"] as? [String: Data] ?? [:]
    return ["available": true, "step": optimizer.stepCount,
            "momentCount": m.count, "serializedSHA256": auditSHA(data),
            "firstMomentTensorSHA256": m.mapValues(auditSHA),
            "secondMomentTensorSHA256": v.mapValues(auditSHA)]
}

private func parameterDigests(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta) -> [String: String] {
    model.parameters.mapValues(tensorSHA)
}

private func gradientSnapshot(_ gradients: [String: MLXArray]) -> [String: Any] {
    var digests: [String: String] = [:]
    var sums: [String: Double] = [:]
    for key in gradients.keys.sorted() {
        let values = gradients[key]!.asArray(Float.self)
        digests[key] = auditSHA(floatData(values))
        let group = key == "embedding" ? "embedding" : key.hasPrefix("mem_") ? "memory" :
            key.contains("Out") || key.contains("Exit") ? "output" : "other"
        sums[group, default: 0] += values.reduce(0.0) { $0 + Double($1)*Double($1) }
    }
    return ["tensorSHA256": digests, "groupL2": sums.mapValues(sqrt)]
}

private func validatedTape(_ path: URL, seed: UInt64) throws -> (Tape, String) {
    let bytes = try Data(contentsOf:path)
    let tape = try JSONDecoder().decode(Tape.self,from:bytes)
    guard tape.seed == Int(seed), tape.rows.count == 100,
          tape.rows.allSatisfy({ $0.tokens.count == 64 && $0.mask.count == 64 && $0.tokens[0] == 256 && $0.mask[0] == 0 && $0.mask.dropFirst().allSatisfy { $0 == 1 } }) else {
        throw AuditError("invalid or mismatched tape")
    }
    return (tape,auditSHA(bytes))
}

private func validationLoss(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta) -> Double {
    let text = "The world changes slowly as people learn. Dünya zamanla değişir."
    let raw = [Int32(256)] + Array(text.utf8.prefix(63)).map(Int32.init)
    let padded = raw + [Int32](repeating: 32,count:max(0,64-raw.count))
    let loss = model.loss(tokens:auditArray(padded),lossMask:MLXArray([Float](repeating:1,count:64)).reshaped([1,64]),isDocumentStart:true).loss
    eval(loss)
    return Double(loss.item(Float.self))
}

private func savedRecurrentDigest(_ directory: URL) -> [String: Any] {
    let path = directory.appendingPathComponent("recurrent_state.bin")
    guard let data = try? Data(contentsOf:path),
          let dict = (try? PropertyListSerialization.propertyList(from:data,format:nil)) as? [String:Any],
          let tensors = dict["tensors"] as? [String:[Float]] else { return ["available":false] }
    return ["available":true,"sha256":auditSHA(data),
            "tensorSHA256":tensors.mapValues { auditSHA(floatData($0)) },
            "nonzeroTensorCount":tensors.values.filter { $0.contains(where:{$0 != 0}) }.count]
}

private func saveRunCheckpoint(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta,
                               optimizer: PFFP32MetalAdamW, destination: URL,
                               globalStep: Int, exposure: Int, tapeIndex: Int,
                               validation: Float, finalState: PFDeltaRuleMemoryV3.StateV3) throws -> [String: Any] {
    guard !FileManager.default.fileExists(atPath:destination.path) else { throw AuditError("refusing to overwrite audit checkpoint \(destination.path)") }
    let scheduler = try JSONSerialization.data(withJSONObject:["nextTapeIndex":tapeIndex,"exposure":exposure],options:[.sortedKeys])
    guard let optimizerData = optimizer.exportBinaryState() else { throw AuditError("optimizer export failed") }
    let sha = model.saveCheckpointBundle(to:destination,category:"integration_audit",
        globalStep:globalStep,learningRate:optimizer.learningRate,cumulativeSupervisedBytes:exposure,
        validationNLL:validation,optimizerData:optimizerData,optimizerFormat:optimizer.identifier,
        recurrentState:finalState,schedulerData:scheduler)
    guard !sha.isEmpty else { throw AuditError("checkpoint save failed") }
    return ["directory":destination.path,"weightsSHA256":sha,
            "optimizerSHA256":auditSHA(optimizerData),"optimizerStep":optimizer.stepCount,
            "schedulerSHA256":auditSHA(scheduler),"recurrent":savedRecurrentDigest(destination)]
}

func runTraining(_ source: URL, tapePath: URL, seed: UInt64, label: String,
                 start: Int, end: Int, checkpointRoot: URL, slowMilliseconds: Int) throws {
    guard [290501,290502,290503].contains(Int(seed)), start >= 0, end <= 100, start < end,
          slowMilliseconds >= 0 else { throw AuditError("unfrozen training settings") }
    let started = Date()
    let (tape,tapeSHA) = try validatedTape(tapePath,seed:seed)
    let (model,loaded) = try auditLoadModel(source,seed:seed)
    model.memoryV3.useAcceleratedMetalKernels=true
    let optimizer=PFFP32MetalAdamW(learningRate:1e-4,beta1:0.9,beta2:0.995,eps:1e-8,weightDecay:1e-5)
    guard let initialOptimizer=loaded.optimizerData, optimizer.restoreBinaryState(initialOptimizer) else {
        throw AuditError("initial optimizer state unavailable")
    }
    optimizer.learningRate=1e-4
    let sourceMetadata = try JSONSerialization.jsonObject(with:Data(contentsOf:source.appendingPathComponent("metadata.json"))) as! [String:Any]
    let initialGlobalStep=sourceMetadata["globalStep"] as? Int ?? -1
    let initialExposure=sourceMetadata["cumulativeSupervisedBytes"] as? Int ?? -1
    let expectedGlobalStep=176882+start, expectedExposure=415560+63*start
    guard initialGlobalStep==expectedGlobalStep, initialExposure==expectedExposure else {
        throw AuditError("source step/exposure does not match tape position")
    }
    var restoredScheduler: [String:Any] = [:]
    if start > 0 {
        let schedulerURL=source.appendingPathComponent("scheduler_state.json")
        guard let data=try? Data(contentsOf:schedulerURL),
              let state=try? JSONSerialization.jsonObject(with:data) as? [String:Any],
              state["nextTapeIndex"] as? Int == start else { throw AuditError("resume scheduler mismatch") }
        restoredScheduler=state
    }
    let stop=StopFlag()
    let interrupt=DispatchSource.makeSignalSource(signal:SIGINT,queue:.global(qos:.utility))
    let terminate=DispatchSource.makeSignalSource(signal:SIGTERM,queue:.global(qos:.utility))
    signal(SIGINT,SIG_IGN); signal(SIGTERM,SIG_IGN)
    interrupt.setEventHandler { stop.request("SIGINT") }; terminate.setEventHandler { stop.request("SIGTERM") }
    interrupt.resume(); terminate.resume()
    defer { interrupt.cancel(); terminate.cancel(); signal(SIGINT,SIG_DFL); signal(SIGTERM,SIG_DFL) }
    let keys=model.parameters.keys.sorted()
    var snapshots:[[String:Any]]=[]
    var exampleIDs:[String]=[]
    var supervised=0
    var completed=start
    var lastLoss=Double.nan
    var stopReason="budget"
    var lastState=model.memoryV3.initialMemoryState(batchSize:1)
    func record(_ step:Int, _ row:Tape.Row?, _ gradients:[String:MLXArray]?, _ norm:Double?) {
        let snap:[String:Any]=["step":step,"globalStep":176882+step,
            "trainingLoss":lastLoss.isFinite ? lastLoss as Any : NSNull(),
            "validationLoss":validationLoss(model),
            "gradientNorm":norm as Any? ?? NSNull(),
            "gradients":gradients.map(gradientSnapshot) as Any? ?? NSNull(),
            "parameters":parameterDigests(model),"optimizer":optimizerDigests(optimizer),
            "recurrent":PFUnifiedNeuralArchitectureV3_10M_Delta.packState(lastState).mapValues(tensorSHA),
            "learningRate":optimizer.learningRate,"exampleID":row?.id as Any? ?? NSNull(),
            "supervisedBytesSinceStart":supervised,"memory":auditMemory(),
            "seconds":Date().timeIntervalSince(started)]
        snapshots.append(snap)
    }
    record(start,nil,nil,nil)
    for index in start..<end {
        if let reason=stop.signal { stopReason=reason; break }
        if Date().timeIntervalSince(started)>20*60 { stopReason="wall_ceiling"; break }
        if MemoryTracker.peakResidentMemoryBytes()>22*1024*1024*1024 { stopReason="rss_ceiling"; break }
        let row=tape.rows[index]
        let tokens=auditArray(row.tokens), mask=MLXArray(row.mask).reshaped([1,64])
        let current=model.parameters
        let values=keys.map { current[$0]! }
        let vg=valueAndGrad({ (arrays:[MLXArray]) -> [MLXArray] in
            model.parameters=Dictionary(uniqueKeysWithValues:zip(keys,arrays))
            return [model.loss(tokens:tokens,lossMask:mask,isDocumentStart:true).loss]
        },argumentNumbers:Array(values.indices))
        let (loss,gradientArrays)=vg(values)
        let gradients=Dictionary(uniqueKeysWithValues:zip(keys,gradientArrays))
        let (clipped,normArray)=GradientEngine.clipGradientsGPU(gradients,maxNorm:1)
        eval(loss[0],normArray)
        let lv=Double(loss[0].item(Float.self)), gn=Double(normArray.item(Float.self))
        guard lv.isFinite && gn.isFinite else { stopReason="nonfinite"; model.parameters=current; break }
        var updated=current
        optimizer.update(parameters:&updated,gradients:clipped)
        model.parameters=updated
        lastLoss=lv; completed=index+1; supervised += 63; exampleIDs.append(row.id)
        if [1,10,50,100].contains(completed) || completed==end {
            lastState=model.loss(tokens:tokens,lossMask:mask,isDocumentStart:true).finalState
            eval(Array(PFUnifiedNeuralArchitectureV3_10M_Delta.packState(lastState).values))
            record(completed,row,clipped,gn)
        }
        print("Step \(completed) loss \(lv)")
        fflush(stdout)
        if completed==50 && end==100 && start==0 {
            _=try saveRunCheckpoint(model,optimizer:optimizer,
                destination:checkpointRoot.appendingPathComponent("midpoint"),
                globalStep:176882+completed,exposure:415560+63*completed,
                tapeIndex:completed,validation:Float(validationLoss(model)),finalState:lastState)
        }
        if slowMilliseconds>0 { usleep(useconds_t(slowMilliseconds*1000)) }
    }
    if completed>start {
        let row=tape.rows[completed-1]
        if ![1,10,50,100].contains(completed) && completed != end {
            lastState=model.loss(tokens:auditArray(row.tokens),
                lossMask:MLXArray(row.mask).reshaped([1,64]),isDocumentStart:true).finalState
            eval(Array(PFUnifiedNeuralArchitectureV3_10M_Delta.packState(lastState).values))
            record(completed,row,nil,nil)
        }
    }
    let checkpoint=try saveRunCheckpoint(model,optimizer:optimizer,
        destination:checkpointRoot.appendingPathComponent("latest"),
        globalStep:176882+completed,exposure:415560+63*completed,tapeIndex:completed,
        validation:Float(validationLoss(model)),finalState:lastState)
    let result:[String:Any]=["label":label,"seed":seed,"sourceCheckpoint":source.path,
        "sourceWeightSHA256":loaded.weightsSHA256,"sourceOptimizerSHA256":auditSHA(initialOptimizer),
        "sourceGlobalStep":initialGlobalStep,"sourceOptimizerStep":optimizer.stepCount-(completed-start),
        "tape":tapePath.path,"tapeSHA256":tapeSHA,"tapeCondition":tape.condition,
        "start":start,"end":end,"completed":completed,"stopReason":stopReason,
        "exampleIDs":exampleIDs,"supervisedBytes":supervised,"snapshots":snapshots,
        "restoredScheduler":restoredScheduler,"checkpoint":checkpoint,
        "wallSeconds":Date().timeIntervalSince(started),"memory":auditMemory(),
        "recurrentStateUsedAcrossExamples":false]
    try auditWrite(result,to:"run_\(label).json")
    print("Session Finished (\(stopReason)) Steps \(start)->\(completed)")
    guard stopReason=="budget" || stopReason=="SIGINT" || stopReason=="SIGTERM" else {
        throw AuditError("training stopped: \(stopReason)")
    }
}
