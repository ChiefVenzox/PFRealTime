# Security Policy

## Supported Versions

PFRealTime is currently an experimental research preview (`v0.1.0-alpha`). Security fixes apply to the latest commit on the `main` branch.

| Version | Supported |
|---|---|
| `v0.1.0-alpha` (`main`) | Yes |
| Earlier commits (`<= Phase 8`) | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities, credential leaks, memory-corruption exploits, or serialization flaws through public GitHub issues.

Instead, use **GitHub Private Vulnerability Reporting** on the official repository (`https://github.com/ChiefVenzox/PFRealTime/security/advisories/new`).

Include:
1. Affected Swift module and file path (e.g., `Sources/PFCore/BinaryEventCodec.swift` or `Sources/PFTraining/PFGracefulShutdownController.swift`).
2. Minimal reproduction steps on macOS / Swift 6.
3. Expected vs. observed behavior and potential impact.

## Repository Hygiene & Model Safety

- Never commit API keys, private tokens, `.env` files, SSH keys, or personal filesystem paths.
- Checkpoint binary files (`*.bin`, `Checkpoints/`) use Swift `PropertyListSerialization` / JSON metadata intended solely for trusted local research artifacts. Do not load untrusted binary checkpoints from unverified external sources.
