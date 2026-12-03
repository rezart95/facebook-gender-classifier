#!/usr/bin/env bash
# Regenerate the R reference fixtures of fbgc_ml (ml/tests/data/r/) in a pinned R container.
# Needs Docker and uv. Inputs are public only: base-R datasets and data/synthetic.
#   bash tools/r_fixtures.sh              # rewrite ml/tests/data/r/
#   bash tools/r_fixtures.sh --out DIR    # write elsewhere (CI drift check), the repo untouched
set -euo pipefail

R_IMAGE="rocker/r-ver:4.6.2@sha256:b344cf44c8cfb787d9e091cb88a9694fbc771e7600edaa7b545030babfc05bf3"
repo="$(cd "$(dirname "$0")/.." && pwd)"
out="$repo/ml/tests/data/r"
if [ "${1:-}" = "--out" ]; then
  [ -n "${2:-}" ] || { echo "usage: bash tools/r_fixtures.sh [--out DIR]" >&2; exit 2; }
  if [ -e "$2" ] && [ -n "$(ls -A "$2" 2>/dev/null)" ]; then
    echo "refusing --out $2: it must be a new or empty folder" >&2
    exit 2
  fi
  mkdir -p "$2"
  out="$(cd "$2" && pwd)"
  fresh=1
elif [ -n "${1:-}" ]; then
  echo "usage: bash tools/r_fixtures.sh [--out DIR]" >&2
  exit 2
fi
inputs="$(mktemp -d)"
trap 'rm -rf "$inputs"' EXIT
host_path() { if command -v cygpath >/dev/null; then cygpath -m "$1"; else echo "$1"; fi; }

uv run --project "$repo" python "$repo/ml/tests/r/export_fixture_inputs.py" "$inputs"
[ -n "${fresh:-}" ] || rm -rf "$out" # only the default folder is ever wiped
mkdir -p "$out"
MSYS_NO_PATHCONV=1 docker run --rm --network none \
  -v "$(host_path "$repo/ml/tests/r"):/fixtures:ro" \
  -v "$(host_path "$inputs"):/inputs:ro" \
  -v "$(host_path "$out"):/out" \
  "$R_IMAGE" Rscript /fixtures/make_fixtures.R /inputs /out
echo "R fixtures written to $out"
