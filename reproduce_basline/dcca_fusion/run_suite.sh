#!/usr/bin/env bash
set -euo pipefail
experiment_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
exec bash "$experiment_root/feature_extractors/run.sh" -u -m reproduce_basline.dcca_fusion.run "$@"
