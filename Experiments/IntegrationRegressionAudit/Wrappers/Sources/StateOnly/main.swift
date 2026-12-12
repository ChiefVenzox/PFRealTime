import Foundation
import SwiftState
import WrapperCore

private struct ResearchState: State, Codable {
    var phase="idle"
    var step=0
    var stopSignal:String?=nil
    var checkpointSHA256:String?=nil
    var error:String?=nil
}

private enum Event: Action {
    case prepare, begin, advance(Int), evaluate, checkpoint, verify, complete(String?), stop(String), fail(String)
}

@MainActor private final class StateLifecycle: WrapperObserver {
    let store:Store<ResearchState>
    let path:URL
    var transcript:[String]=[]
    init(path:URL) {
        self.path=path
        self.store=Store(initialState:ResearchState()) { state,action in
            guard let action=action as? Event else { return }
            switch action {
            case .prepare where state.phase=="idle": state.phase="preparing"
            case .begin where state.phase=="preparing": state.phase="running"
            case .advance(let step) where state.phase=="running" && step>state.step: state.step=step
            case .evaluate where state.phase=="running": state.phase="evaluating"
            case .checkpoint where state.phase=="evaluating": state.phase="checkpointing"
            case .verify where state.phase=="checkpointing": state.phase="verifyingCheckpoint"
            case .complete(let digest) where state.phase=="verifyingCheckpoint":
                state.checkpointSHA256=digest
                state.phase=state.stopSignal==nil ? "completed" : "stopped"
            case .stop(let signal) where state.phase=="running":state.stopSignal=signal
            case .fail(let message):state.error=message;state.phase="failed"
            default:break
            }
        }
    }
    private func dispatch(_ action:Event,_ name:String) throws {
        let before=store.state
        store.dispatch(action)
        let after=store.state
        transcript.append("\(name):\(before.phase):\(before.step)->\(after.phase):\(after.step)")
        try FileManager.default.createDirectory(at:path.deletingLastPathComponent(),withIntermediateDirectories:true)
        let snapshot:[String:Any]=["phase":after.phase,"step":after.step,
            "stopSignal":after.stopSignal as Any? ?? NSNull(),
            "checkpointSHA256":after.checkpointSHA256 as Any? ?? NSNull(),
            "error":after.error as Any? ?? NSNull(),"transitions":transcript]
        try JSONSerialization.data(withJSONObject:snapshot,options:[.prettyPrinted,.sortedKeys])
            .write(to:path,options:.atomic)
    }
    func started() throws { try dispatch(.prepare,"prepare");try dispatch(.begin,"begin") }
    func advanced(_ step:Int) throws { try dispatch(.advance(step),"advance") }
    func stopped(_ signal:String) throws { try dispatch(.stop(signal),"stop") }
    func completed(_ digest:String?) throws {
        try dispatch(.evaluate,"evaluate")
        try dispatch(.checkpoint,"checkpoint")
        try dispatch(.verify,"verify")
        try dispatch(.complete(digest),"complete")
    }
    func failed(_ message:String) throws { try dispatch(.fail(message),"fail") }
}

do {
    let config=try WrapperConfiguration(Array(CommandLine.arguments.dropFirst()))
    guard let stateFile=config.stateFile else { throw WrapperError("--state-file required") }
    let lifecycle=StateLifecycle(path:stateFile)
    try runWrapped(arguments:Array(CommandLine.arguments.dropFirst()),kind:"swiftstate-only",
                   observer:lifecycle,verifier:nil)
} catch {
    fputs("pfregressionstate: \(error)\n",stderr)
    exit(1)
}
