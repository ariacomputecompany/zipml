# RFC 0002: Shared Contract Governance

## Decision

All cross-service contracts are governed through `crates/zipml-shared`.

## Required Review Stages

1. Add or update the shared crate first.
2. Complete cross-service interface review before downstream lock-in.
3. Extend contract tests in the shared crate.
4. Review durable schema mapping back to the canonical manifest.
5. Approve a versioning plan for any contract-breaking change.

## Remove, Do Not Deprecate

`zipml` has no compatibility-shim lane for incompatible production paths.

- Remove abandoned paths instead of leaving deprecated runtime branches alive.
- Do not add private service-local copies of shared records.
- Do not keep inference-native fallback logic in training runtimes.
- Do not silently reinterpret existing JSON keys.
