# Source-change audit (read-only archive comparison)

The four source archives were downloaded from the specified commit URLs and compared with `difflib`; no Git command or branch operation was used. Archive hashes are in `historical_snapshots/` and `reproducibility.md`. These archives contain source, not matching binary checkpoints for every historical commit.

## pre_to_qa

Root Swift source files changed: 3; control-plane Swift files changed: 0; vendored Swift files changed: 0.

- `Sources/PFCLI/Phase21SustainedTrainingCLI.swift`
- `Sources/PFCLI/main.swift`
- `Sources/PFTraining/PFPhase28MigrationMultiObjectiveAndCurriculum.swift`

## qa_to_integration

Root Swift source files changed: 1; control-plane Swift files changed: 4; vendored Swift files changed: 2.

- `Sources/PFNeural/PFUnifiedNeuralArchitectureV3_10M_Delta.swift`
- `Integrations/PFControlPlane/Sources/PFControlCLI/main.swift`
- `Integrations/PFControlPlane/Sources/PFControlPlane/CheckpointVerifier.swift`
- `Integrations/PFControlPlane/Sources/PFControlPlane/RunCoordinator.swift`
- `Integrations/PFControlPlane/Sources/PFControlPlane/RunLogParser.swift`
- `Integrations/PFControlPlane/Vendor/SwiftCryptEngine/Package.swift`
- `Integrations/PFControlPlane/Vendor/SwiftCryptEngine/Sources/SwiftCryptEngine/SHA256.swift`

## integration_to_p29a

Root Swift source files changed: 0; control-plane Swift files changed: 3; vendored Swift files changed: 1.

- `Integrations/PFControlPlane/Sources/PFControlCLI/main.swift`
- `Integrations/PFControlPlane/Sources/PFControlPlane/CheckpointVerifier.swift`
- `Integrations/PFControlPlane/Sources/PFControlPlane/RunCoordinator.swift`
- `Integrations/PFControlPlane/Vendor/SwiftCryptEngine/Sources/SwiftCryptEngine/SHA256.swift`

## p29a_to_current

Root Swift source files changed: 0; control-plane Swift files changed: 0; vendored Swift files changed: 0.


## Causal inspection

Pre → repository QA added only CLI/data-selection and QA evaluation paths in three root source files. It did not modify V3 forward, backward, optimizer or checkpoint loading.

Repository QA → integration changed V3 `loadCheckpointBundle` to require metadata architecture and a matching weights SHA-256 *before* parameter assignment. The forward/backward code is unchanged. The integration commit added PFControlPlane as a separate package with process/lifecycle and checkpoint verification.

Integration → current root `Sources` are byte-identical (apart from a non-source `.DS_Store`). Later local PFControlPlane changes added streaming verification and versioned manifests. No root neural source depends on SwiftState or SwiftCryptEngine. This static result does not rule out indirect effects through load rejection, process timing, signal handling or changed repository-QA training distribution.

The pre-integration V3 loader accepted valid weight plists without checking metadata SHA or architecture; the integration guard narrowed acceptance. Both versions still iterate the plist and silently skip absent or shape-mismatched tensors after an otherwise valid aggregate digest. The separate `CheckpointManager` generic loader also skips missing tensor files. These paths need copy-only behavioral tests; source reading alone does not establish an observed regression.

