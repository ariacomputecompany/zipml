#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

required_files=(
  "crates/zipml-shared/src/observability.rs"
  "docs/runbooks/scheduler-stalls.md"
  "docs/runbooks/replay-pressure.md"
  "docs/runbooks/checkpoint-pressure.md"
  "docs/runbooks/provider-rejection.md"
  "docs/runbooks/recovery-churn.md"
  "tests/observability_core.fozzy.json"
  "tests/observability_host.fozzy.json"
  "fozzy.toml"
)

for path in "${required_files[@]}"; do
  if [[ ! -f "${path}" ]]; then
    echo "missing required observability artifact: ${path}" >&2
    exit 1
  fi
done

if ! rg -q 'pub mod observability;' crates/zipml-shared/src/lib.rs; then
  echo "observability module is not exported from zipml-shared" >&2
  exit 1
fi

if ! rg -q 'pub use observability::\*;' crates/zipml-shared/src/lib.rs; then
  echo "observability public re-export missing from zipml-shared" >&2
  exit 1
fi

if ! rg -q 'canonical_observability_manifest' crates/zipml-shared/tests; then
  echo "observability contract tests are missing" >&2
  exit 1
fi

cargo test --workspace
