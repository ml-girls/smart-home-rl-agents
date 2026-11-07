#!/usr/bin/env bash
# Apply our SimuHome patches in order to a pristine SimuHome checkout.
# Usage: scripts/apply_patches.sh /path/to/SimuHome-main [--dry-run]
set -euo pipefail
target=${1:?usage: $0 /path/to/SimuHome-main [--dry-run]}
patches="$(cd "$(dirname "$0")/../patches" && pwd)"
for p in "$patches"/0*.patch; do
  echo "applying $(basename "$p")"
  patch -d "$target" -p1 --forward ${2:-} < "$p"
done
