import Foundation
import MLX
import PFByteEngine
import PFNeural
import PFTraining

private func scoreRow(_ raw: [Float], _ target: Int32) -> Double {
    let top=Double(raw.max() ?? 0)
    let denominator=raw.reduce(0.0) { $0+exp(Double($1)-top) }
    return top+log(denominator)-Double(raw[Int(target)])
}

private func scoreSample(_ model: PFUnifiedNeuralArchitectureV3_10M_Delta,
                         _ sample: [Int32]) throws -> [String:Any] {
    let digest=auditSHA(Data(sample.flatMap { withUnsafeBytes(of:$0.littleEndian,Array.init) }))
    let window=256
    var state:[String:MLXArray]?=nil
    var sum=0.0, count=0, offset=0
    while offset+window+1<=sample.count {
        let input=Array(sample[offset..<(offset+window)])
        let next=model.forwardSequenceOpaque(tokens:MLXArray(input).reshaped([1,window]),
                                              initialState:state,isDocumentStart:offset==0)
        eval(next.logits)
        let values=next.logits.asArray(Float.self)
        var skip=0
        for position in 0..<window {
            let target=sample[offset+position+1]
            if target==Int32(ByteEncoder.resetTokenId) { continue }
            if input[position]==263 { skip=8 }
            if skip>0 { skip-=1; continue }
            let row=Array(values[(position*model.vocabSize)..<((position+1)*model.vocabSize)])
            sum+=scoreRow(row,target)
            count+=1
        }
        state=model.detachOpaqueState(next.finalState)
        offset+=window
    }
    guard count>0 else { throw AuditError("empty evaluation sample") }
    return ["sampleSHA256":digest,"sampleBytes":sample.count,"targets":count,
            "nll":sum/Double(count),"bpb":sum/Double(count)/log(2.0)]
}

private func qaByteRow(_ record:[String:Any]) throws -> [Int32] {
    guard let question=record["question"] as? String,let answer=record["answer"] as? String else {
        throw AuditError("invalid QA validation row")
    }
    func pad(_ input:[UInt8]) -> [UInt8] { Array(input.prefix(29))+Array(repeating:32,count:max(0,29-input.count)) }
    let bytes=Array("Q:".utf8)+pad(Array(question.utf8))+Array(" A:".utf8)+pad(Array(answer.utf8))
    return [256]+bytes.prefix(63).map(Int32.init)
}

func runEvaluation(_ directory:URL, seed:UInt64, label:String) throws {
    let (model,loaded)=try auditLoadModel(directory,seed:seed)
    model.memoryV3.useAcceleratedMetalKernels=true
    let corpus=URL(fileURLWithPath:"Datasets/corpus_phase26")
    let acquisition=PFLargeScaleCorpusAcquisitionEngine(outputDirectory:corpus)
    guard let manifest=acquisition.loadExistingIfSatisfied(minRequiredBytes:10_000) else {
        throw AuditError("Phase 26 corpus unavailable")
    }
    let scheduler=PFPhase26CorpusScheduler(baseDirectory:corpus,datasetVersion:manifest.datasetVersion,
                                            records:acquisition.records,numLanes:2)
    let definitions:[(String,CorpusPartition,String?,Int)]=[
        ("validation_all",.validation,nil,6144),
        ("validation_en",.validation,"en",4096),
        ("validation_tr",.validation,"tr",4096),
        ("test_all",.test,nil,24576),
        ("test_en",.test,"en",16384),
        ("test_tr",.test,"tr",16384)]
    var metrics:[String:Any]=[:]
    for (name,partition,language,cap) in definitions {
        let sample=scheduler.collectPartitionBytes(partition:partition,language:language,maxBytes:cap)
        metrics[name]=try scoreSample(model,sample)
    }
    let qaPath=URL(fileURLWithPath:"Datasets/repository_qa/qa_records_phase28.json")
    let records=try JSONSerialization.jsonObject(with:Data(contentsOf:qaPath)) as! [[String:Any]]
    var qaRows:[[String:Any]]=[]
    for row in records where row["partition"] as? String == "validation" && row["language"] as? String == "en" {
        let tokens=try qaByteRow(row)
        let mask=[Float](repeating:0,count:35)+[Float](repeating:1,count:29)
        let loss=model.loss(tokens:auditArray(tokens),lossMask:MLXArray(mask).reshaped([1,64]),isDocumentStart:true).loss
        eval(loss)
        qaRows.append(["id":row["id"] ?? "", "nll":Double(loss.item(Float.self))])
    }
    try auditWrite(["label":label,"seed":seed,"loadedStep":loaded.step,"checkpoint":directory.path,
                    "metrics":metrics,"repositoryQAValidation":qaRows,
                    "evaluationPolicy":"Fixed Phase26 validation/test byte caps from R2/R3; test used once for audit, never for selection; repository QA validation only",
                    "memory":auditMemory()],to:"eval_\(label).json")
}
