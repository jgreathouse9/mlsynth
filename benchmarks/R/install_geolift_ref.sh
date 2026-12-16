#!/usr/bin/env bash
# Dependencies of GeoLift's market selection, for the live GeoLift references
# under benchmarks/reference/geox_geolift (timing.sh, reference.sh), which the
# geox_augsynth_geolift_timing case runs.
#
# Neither GeoLift-Legacy nor MarketMatching is installed: the market selection
# path needs only their sourced functions, and installing them would pull
# bsts/Boom/CausalImpact. They are cloned at the commits in pins.sh into the
# benchmark cache, where timing.sh looks for them. augsynth 0.2.0 comes from
# install_augsynth.sh, which the benchmark job runs before this script.
#
# dtw and proxy are compiled from the github.com/cran mirror at the commits in
# pins.sh: CRAN itself is proxy-blocked in the sandbox, and timing.sh refuses a
# dtw other than 1.23-3.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
. "$ROOT/benchmarks/reference/geox_geolift/pins.sh"
CACHE="${MLSYNTH_GEOLIFT_CACHE:-$ROOT/benchmarks/reference/.cache/geolift_ref}"

DEBIAN_FRONTEND=noninteractive apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
  r-base-core r-base-dev \
  r-cran-dplyr r-cran-tidyr r-cran-tibble r-cran-stringr r-cran-foreach

mkdir -p "$CACHE"
checkout() {  # checkout <owner/repo> <sha> <dir>
  if [ ! -d "$CACHE/$3/.git" ]; then
    git clone --quiet "https://github.com/$1" "$CACHE/$3"
  fi
  git -C "$CACHE/$3" checkout --quiet "$2"
}
checkout cran/proxy "$PROXY_SHA" proxy
checkout cran/dtw "$DTW_SHA" dtw
R CMD INSTALL --no-docs --no-help "$CACHE/proxy" >/dev/null
R CMD INSTALL --no-docs --no-help "$CACHE/dtw" >/dev/null
checkout facebookincubator/GeoLift-Legacy "$GEOLIFT_SHA" geolift
checkout cran/MarketMatching "$MARKETMATCHING_SHA" marketmatching

Rscript -e 'suppressMessages({library(dplyr); library(tidyr); library(tibble); library(stringr); library(foreach); library(dtw)}); cat("dtw", as.character(packageVersion("dtw")), "OK\n")'
