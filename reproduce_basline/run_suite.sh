#!/usr/bin/env bash
set -euo pipefail
baseline_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$baseline_root/feature_extractors/run.sh" -u -m reproduce_basline.run "$@"
