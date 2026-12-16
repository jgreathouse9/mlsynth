#!/usr/bin/env bash
# Live reference for GEOX against GeoLift's market selection.
#
# Clones GeoLift-Legacy and MarketMatching at pinned commits (neither is
# installed: GeoLift's market selection path needs only their sourced
# functions, and installing them would pull bsts/Boom/CausalImpact), installs
# the dtw package from the CRAN mirror at a pinned commit, and runs
# reference.R. augsynth 0.2.0 must already be installed by
# benchmarks/R/install_augsynth.sh.
#
#   bash benchmarks/reference/geox_geolift/reference.sh
#
# The commits are in pins.sh: GeoLift-Legacy 2.7.5, MarketMatching 1.2.1,
# dtw 1.23-3.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
WORK="${MLSYNTH_GEOLIFT_WORK:-/tmp/geox_geolift_ref}"
mkdir -p "$WORK"

clone() {  # clone <owner/repo> <sha> <dir>
  if [ ! -d "$WORK/$3/.git" ]; then
    git clone --quiet "https://github.com/$1" "$WORK/$3"
  fi
  git -C "$WORK/$3" checkout --quiet "$2"
}
. "$HERE/pins.sh"
clone facebookincubator/GeoLift-Legacy "$GEOLIFT_SHA" geolift
clone cran/MarketMatching "$MARKETMATCHING_SHA" marketmatching
clone cran/dtw "$DTW_SHA" dtw
if ! Rscript -e 'quit(status = !(requireNamespace("dtw", quietly = TRUE) && packageVersion("dtw") == "1.23.3"))'; then
  R CMD INSTALL --no-docs --no-help "$WORK/dtw" >/dev/null
fi

Rscript "$HERE/reference.R" "$WORK/geolift" "$WORK/marketmatching" \
  "$ROOT/basedata/geolift_market_data.csv" "$HERE"
