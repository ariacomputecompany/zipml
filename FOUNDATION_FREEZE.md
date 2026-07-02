# Foundation Freeze

The `zipml-shared` contract surface is now in freeze mode for the first service
 implementation wave.

## Frozen Surfaces

- provider, connectivity, device, runtime, lifecycle, planner, scheduler,
  failover, status, persistence, and verification modules
- JSON field names already present in those modules
- canonical persistence entity names and table names in
  [persistence.rs](/Users/deepsaint/Desktop/zipml/crates/zipml-shared/src/persistence.rs)

## Allowed Changes

- additive fields only when they do not rename or reinterpret existing fields
- additive enum variants only when older services can ignore them safely
- new modules only for genuinely new cross-service domains

## Disallowed Changes

- renaming existing JSON keys
- splitting a shared record into service-local variants
- changing the meaning of existing status strings without a versioned migration
- introducing private duplicates of shared persistence records in service crates

## Working Rule

- service packages should build on these contracts directly
- storage migrations should point back to the canonical manifest
- any contract-breaking change requires an explicit versioning plan
