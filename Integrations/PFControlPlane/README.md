# PFControlPlane

**Language:** English | [Türkçe](README.tr.md)

A separately built control plane for managing PFRealTime training lifecycles.
SwiftState `Store` tracks run state and step progress, while SwiftCryptEngine
SHA-256 verifies saved checkpoint files against metadata and integrity manifests.
All neural tensors, optimizer states, and Metal compute remain inside core
PFRealTime.

```text
pfcontrol → SwiftState store → pfcli training process → Metal
          ↘ SwiftCryptEngine SHA-256 → verify saved checkpoint
```

This optional package requires **Swift 6.4**; the core `PFRealTime` package
retains its **Swift 6.0 / macOS 14** requirement. SwiftState is pinned to
revision `54de81b6d75037e333958fca98a508298bc9c37b`. The vendored
SwiftCryptEngine revision and macOS availability fixes are documented in
[Vendor/README.md](Vendor/README.md).

## Build and Test

```bash
swift build -c release
swift build --package-path Integrations/PFControlPlane -c release
swift test --package-path Integrations/PFControlPlane
```

## CLI Commands

Run `pfcontrol --help` (or `-h` / `help`) to display all supported commands and exit with status `0`:

```bash
Integrations/PFControlPlane/.build/release/pfcontrol --help
```

### Start a Managed Training Run (`run`)

```bash
Integrations/PFControlPlane/.build/release/pfcontrol run \
  --pfcli .build/release/pfcli -- train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --max-steps 30 --duration-seconds 30 \
  --corpus-dir Datasets/local_quickstart_corpus \
  --checkpoint-dir Checkpoints/local_quickstart \
  --offline
```

`pfcontrol run` persists lifecycle transitions, step progress, `executablePath`,
and `launchArguments` to `<checkpoint-dir>/run_state.json`, creates and verifies
the integrity manifest for `<checkpoint-dir>/latest` on exit, and syncs the
verified checkpoint step.

### Inspect Run Status (`status`)

```bash
Integrations/PFControlPlane/.build/release/pfcontrol status Checkpoints/local_quickstart
Integrations/PFControlPlane/.build/release/pfcontrol status Checkpoints/local_quickstart --json
```

`status` loads `run_state.json` and verifies `<checkpoint-dir>/latest` without
mutating the checkpoint, reporting `phase`, `step`, `stop_signal`,
`checkpoint_sha256`, verification status, and `resume_eligible`.

### Resume an Interrupted Run (`resume`)

```bash
Integrations/PFControlPlane/.build/release/pfcontrol resume Checkpoints/local_quickstart
Integrations/PFControlPlane/.build/release/pfcontrol resume Checkpoints/local_quickstart \
  --pfcli .build/release/pfcli -- --max-steps 100
```

`resume` restores `run_state.json`, validates `<checkpoint-dir>/latest` via
SHA-256 (`RunCoordinator.validateResume(at:)`), and relaunches `pfcli` with the
saved arguments (appending `--resume` and any overrides after `--`). If the run
is already `completed`, `failed`, or fails SHA-256 verification, `pfcontrol`
refuses to launch, prints a diagnostic message, and exits with status `1`.

### Checkpoint Verification & Control-Plane Benchmark

```bash
# Verify an existing checkpoint bundle
Integrations/PFControlPlane/.build/release/pfcontrol verify-checkpoint \
  Checkpoints/phase28_production_delta_10m/latest

# Write and verify an integrity manifest sidecar
Integrations/PFControlPlane/.build/release/pfcontrol write-manifest \
  Checkpoints/phase28_production_delta_10m/latest

# Benchmark SwiftState control-plane transitions (control state only)
Integrations/PFControlPlane/.build/release/pfcontrol benchmark-control 100000
```

## Signal Forwarding and Integrity Guarantees

- `pfcontrol` forwards `SIGINT` and `SIGTERM` to `pfcli`, records the forwarded
  signal immediately, and parses unified `[pfcontrol]` lifecycle markers emitted
  across V1, Phase 26, Phase 27, and Phase 28 training paths.
- When a run finishes normally, `run_state.json` transitions to `completed`; when
  interrupted by `SIGINT` or `SIGTERM` and `<checkpoint-dir>/latest` passes
  verification, `run_state.json` transitions to `stopped` with `stopSignal`
  populated and `resumeEligible == true`.
- `CheckpointVerifier` hashes files incrementally with SHA-256, rejects
  symlinks, FIFOs, and non-allowlisted manifest entries, and enforces a 512 MiB
  binary file size cap. SHA-256 detects corruption or tampering; it does not
  authenticate authorship.
