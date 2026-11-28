# Graceful Shutdown Validation (`SIGINT` & `SIGTERM`)

## 1. Root Cause of Phase 24 `Ctrl+C` Failure

In Phase 24 (`Phase21SustainedTrainingCLI.swift`), `signal(SIGINT, SIG_IGN)` disabled default kernel termination while `DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)` queued the handler onto `DispatchQueue.main`. Because `engine.train()` blocked the main thread synchronously without draining `RunLoop.main`, `SIGINT` events never fired and `SIGTERM` had no handler.

## 2. Non-Blocking Background Signal Architecture & Live OS Verification

`PFGracefulShutdownController` registers `DispatchSourceSignal` listeners for both `SIGINT` and `SIGTERM` on a dedicated background serial queue (`com.pfrealtime.shutdown`, `.userInteractive`), setting only a lock-protected flag. At the end of the current bounded step (`~85 ms`), `PFSustainedLearningEngineV3` synchronizes Metal GPU buffers, writes and SHA-256-verifies `graceful_shutdown/` and `latest/`, flushes `production_training.log`, and exits cleanly.

Verified against live OS-delivered signals ([`GRACEFUL_SHUTDOWN_EVIDENCE.json`](../../Evidence/phase25/GRACEFUL_SHUTDOWN_EVIDENCE.json)):
- **Live `SIGINT` (`kill -INT 16272`)**: Process exited cleanly with **Exit Code `0`**, preserving verified `graceful_shutdown/` (`weights.bin` `11.36 MB`, `optimizer_8bit.bin` `4.88 MB`, `recurrent_state.bin` `383 KB`, `scheduler_state.json`).
- **Live `SIGTERM` (`kill -TERM 16295`)**: Process exited cleanly with **Exit Code `0`**, preserving complete verified `graceful_shutdown/` state.
