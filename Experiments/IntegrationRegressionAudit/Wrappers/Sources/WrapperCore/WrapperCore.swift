import Foundation
import Dispatch
import Darwin

public struct WrapperConfiguration {
    public let source: URL
    public let outputRoot: URL
    public let record: URL
    public let stateFile: URL?
    public let command: [String]

    public init(_ arguments: [String]) throws {
        guard let delimiter=arguments.firstIndex(of:"--"), delimiter+1<arguments.count else {
            throw WrapperError("expected -- before worker command")
        }
        let prefix=Array(arguments[..<delimiter])
        func value(_ flag:String) -> String? {
            guard let index=prefix.firstIndex(of:flag),index+1<prefix.count else { return nil }
            return prefix[index+1]
        }
        guard let source=value("--source"),let output=value("--output"),let record=value("--record") else {
            throw WrapperError("--source, --output and --record required")
        }
        self.source=URL(fileURLWithPath:source)
        self.outputRoot=URL(fileURLWithPath:output)
        self.record=URL(fileURLWithPath:record)
        self.stateFile=value("--state-file").map { URL(fileURLWithPath:$0) }
        self.command=Array(arguments[(delimiter+1)...])
    }
}

public struct WrapperError: Error, CustomStringConvertible {
    public let description:String
    public init(_ message:String) { description=message }
}

@MainActor public protocol WrapperObserver: AnyObject {
    func started() throws
    func advanced(_ step:Int) throws
    func stopped(_ signal:String) throws
    func completed(_ digest:String?) throws
    func failed(_ message:String) throws
}

@MainActor public func runWrapped(arguments:[String], kind:String,
                                  observer:WrapperObserver?,
                                  verifier:((URL)throws->String)?) throws {
    let config=try WrapperConfiguration(arguments)
    let started=Date()
    let sourceDigest=try verifier?(config.source)
    try observer?.started()
    let process=Process()
    process.executableURL=URL(fileURLWithPath:config.command[0])
    process.arguments=Array(config.command.dropFirst())
    let pipe=Pipe()
    process.standardOutput=pipe
    process.standardError=pipe
    try process.run()
    pipe.fileHandleForWriting.closeFile()
    signal(SIGINT,SIG_IGN); signal(SIGTERM,SIG_IGN)
    let signalQueue=DispatchQueue(label:"pfregression.wrapper.signals")
    let intSource=DispatchSource.makeSignalSource(signal:SIGINT,queue:signalQueue)
    let termSource=DispatchSource.makeSignalSource(signal:SIGTERM,queue:signalQueue)
    intSource.setEventHandler { kill(process.processIdentifier,SIGINT) }
    termSource.setEventHandler { kill(process.processIdentifier,SIGTERM) }
    intSource.resume(); termSource.resume()
    defer { intSource.cancel(); termSource.cancel(); signal(SIGINT,SIG_DFL); signal(SIGTERM,SIG_DFL) }
    var pending=""
    var lastStep=0
    var observedSignal:String?=nil
    var outputLines=0
    while true {
        let data=pipe.fileHandleForReading.availableData
        if data.isEmpty { break }
        FileHandle.standardOutput.write(data)
        pending += String(decoding:data,as:UTF8.self)
        while let newline=pending.firstIndex(of:"\n") {
            let line=String(pending[..<newline]); pending.removeSubrange(...newline)
            outputLines+=1
            if line.hasPrefix("Step "),let step=Int(line.split(separator:" ")[1]),step>lastStep {
                lastStep=step; try observer?.advanced(step)
            }
            if line.contains("Session Finished (SIGINT)") { observedSignal="SIGINT"; try observer?.stopped("SIGINT") }
            if line.contains("Session Finished (SIGTERM)") { observedSignal="SIGTERM"; try observer?.stopped("SIGTERM") }
        }
    }
    process.waitUntilExit()
    var outputDigest:String?=nil
    var verificationSeconds=0.0
    if process.terminationStatus==0 {
        let verifyStart=Date()
        outputDigest=try verifier?(config.outputRoot.appendingPathComponent("latest"))
        verificationSeconds=Date().timeIntervalSince(verifyStart)
        try observer?.completed(outputDigest)
    } else {
        try observer?.failed("worker exit \(process.terminationStatus)")
    }
    let record:[String:Any]=["kind":kind,"source":config.source.path,
        "sourceVerifiedSHA256":sourceDigest as Any? ?? NSNull(),
        "outputVerifiedSHA256":outputDigest as Any? ?? NSNull(),
        "workerCommand":config.command,"workerExit":process.terminationStatus,
        "lastObservedStep":lastStep,"signal":observedSignal as Any? ?? NSNull(),
        "wallSeconds":Date().timeIntervalSince(started),
        "postVerificationSeconds":verificationSeconds,"outputLineCount":outputLines]
    try FileManager.default.createDirectory(at:config.record.deletingLastPathComponent(),withIntermediateDirectories:true)
    try JSONSerialization.data(withJSONObject:record,options:[.prettyPrinted,.sortedKeys])
        .write(to:config.record,options:.atomic)
    guard process.terminationStatus==0 else { throw WrapperError("worker exited \(process.terminationStatus)") }
}
