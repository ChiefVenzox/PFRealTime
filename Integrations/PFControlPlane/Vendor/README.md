# SwiftCryptEngine source snapshot

This directory contains the `SwiftCryptEngine` SHA-256 source and MIT license from
[`ChiefVenzox/SwiftCryptEngine`](https://github.com/ChiefVenzox/SwiftCryptEngine)
at commit `7c050df20687df70038f5d522c0ddaa4f21029ce`. Only the SHA-256
component is included because checkpoint verification does not use the ciphers,
compression modules, upstream CLI, or upstream tests.

The snapshot has two macOS compatibility changes and one extraction change:

- `Span` iteration availability is raised from Apple OS 26 to 27, matching the
  actual Swift standard library availability.
- The corresponding `#available` branches use 27, retaining the collection
  fallback on macOS 14–26.
- The three hexadecimal formatting calls use a small local helper because the
  upstream helper is housed in the omitted XOR module.

Upstream currently declares macOS 14 support but fails to compile against that
deployment target. The local snapshot keeps PFRealTime's macOS 14 minimum and
preserves the upstream implementation of SHA-256 used at checkpoint boundaries.
When upstream fixes availability, replace this snapshot with a pinned remote
Swift package dependency and rerun the control-plane tests.
