#!/usr/bin/env bash
# Regenerate the R reference fixtures of fbgc_ml (ml/tests/data/r/) in a pinned R container.
# Needs Docker and uv. Inputs are public only: base-R datasets and data/synthetic.
#   bash tools/r_fixtures.sh
set -euo pipefail

R_IMAGE="rocker/r-ver:4.6.2@sha256:b344cf44c8cfb787d9e091cb88a9694fbc771e7600edaa7b545030babfc05bf3"
repo="$(cd "$(dirname "$0")/.." && pwd)"
inputs="$(mktemp -d)"
trap 'rm -rf "$inputs"' EXIT
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

uv run --project "$repo" python "$repo/ml/tests/r/export_fixture_inputs.py" "$inputs"
rm -rf "$repo/ml/tests/data/r"
mkdir -p "$repo/ml/tests/data/r"
MSYS_NO_PATHCONV=1 docker run --rm --network none \
  -v "$(host_path "$repo/ml/tests/r"):/fixtures:ro" \
  -v "$(host_path "$inputs"):/inputs:ro" \
  -v "$(host_path "$repo/ml/tests/data/r"):/out" \
  "$R_IMAGE" Rscript /fixtures/make_fixtures.R /inputs /out
echo "R fixtures written to ml/tests/data/r"
