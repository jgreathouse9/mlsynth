#!/usr/bin/env bash
# GeoLiftMarketSelection's wall time on the walkthrough, one thread, for the
# timing pin in benchmarks/cases/geox_augsynth_geolift_timing.py.
#
#   bash benchmarks/reference/geox_geolift/timing.sh [reps]
#
# Exits 3, which the case reports as a skip, when R, a package the call needs,
# or a checkout is unavailable; benchmarks/R/install_geolift_ref.sh provisions
# all of them, and the daily benchmark job runs it. Any other failure exits
# with R's own status.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
. "$HERE/pins.sh"
CACHE="${MLSYNTH_GEOLIFT_CACHE:-$ROOT/benchmarks/reference/.cache/geolift_ref}"
REPS="${1:-3}"

skip() { echo "geox_geolift timing: $1" >&2; exit 3; }

command -v Rscript >/dev/null 2>&1 || skip "Rscript is not installed"
missing="$(Rscript -e '
ok <- function(p, v = NULL) requireNamespace(p, quietly = TRUE) &&
  (is.null(v) || packageVersion(p) == v)
need <- c(dplyr = "", tidyr = "", tibble = "", stringr = "", foreach = "",
          augsynth = "0.2.0", dtw = "1.23.3")
miss <- names(need)[!mapply(function(p, v) ok(p, if (nzchar(v)) v), names(need), need)]
cat(paste(miss, collapse = ", "))
' 2>/dev/null)" || skip "Rscript could not check the packages"
[ -z "$missing" ] || skip "R packages missing or at another version: $missing (run benchmarks/R/install_geolift_ref.sh)"
mkdir -p "$CACHE"

checkout() {  # checkout <owner/repo> <sha> <dir>
  if [ ! -d "$CACHE/$3/.git" ]; then
    git clone --quiet "https://github.com/$1" "$CACHE/$3" 2>/dev/null || skip "cannot clone $1"
  fi
  git -C "$CACHE/$3" checkout --quiet "$2" 2>/dev/null || skip "cannot check out $1 at $2"
}
checkout facebookincubator/GeoLift-Legacy "$GEOLIFT_SHA" geolift
checkout cran/MarketMatching "$MARKETMATCHING_SHA" marketmatching

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec Rscript "$HERE/timing.R" "$CACHE/geolift" "$CACHE/marketmatching" \
  "$ROOT/basedata/geolift_market_data.csv" "$REPS"
