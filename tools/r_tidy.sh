#!/usr/bin/env bash
# Run the tidy R reproduction (r-reference/tidy/) on the synthetic data in the pinned R container
# and compare its results with the committed Python results (data/results/). Needs Docker and uv.
# Nothing is written into the repo: inputs and outputs live in a temporary folder.
#   bash tools/r_tidy.sh
set -euo pipefail

R_IMAGE="rocker/r-ver:4.6.2@sha256:b344cf44c8cfb787d9e091cb88a9694fbc771e7600edaa7b545030babfc05bf3"
repo="$(cd "$(dirname "$0")/.." && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

mkdir -p "$work/inputs" "$work/out"
uv run --project "$repo" python "$repo/tools/r_tidy_inputs.py" "$work/inputs"
MSYS_NO_PATHCONV=1 docker run --rm --network none \
  -v "$(host_path "$repo/r-reference/tidy"):/tidy:ro" \
  -v "$(host_path "$work/inputs"):/inputs:ro" \
  -v "$(host_path "$work/out"):/out" \
  "$R_IMAGE" Rscript /tidy/run_all.R /inputs /out
uv run --project "$repo" python "$repo/tools/r_tidy_compare.py" "$work/out" "$repo/data/results"
