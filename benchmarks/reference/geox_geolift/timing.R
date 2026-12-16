# GeoLiftMarketSelection's wall time on GeoLift's walkthrough configuration,
# for the timing pin in benchmarks/cases/geox_augsynth_geolift_timing.py.
#
# The call is reference.R's: the same arguments, the same sourcing of the
# GeoLift-Legacy and MarketMatching checkouts, at dtw = 0 and dtw = 1 under
# block and iid conformal inference. Each arm runs `reps` times in this one
# session and reports its fastest run. The case checks the block arms'
# BestMarkets against the committed gold (best_block_<dtw>.csv), so a call that
# drifted from reference.R's would fail there and not time something else.
#
#   Rscript timing.R <geolift_dir> <marketmatching_dir> <panel_csv> <reps>
#
# Writes tab-separated lines to stdout:
#   time     <arm>  <fastest seconds>  <every run, comma-separated>
#   best     <arm>  <location>  <duration>  <rank>  <EffectSize>  <Investment>
#   session  <key>  <value>
args <- commandArgs(trailingOnly = TRUE)
geolift_dir <- args[1]; mm_dir <- args[2]; panel_csv <- args[3]
reps <- as.integer(args[4])

suppressMessages({
  library(dplyr); library(tidyr); library(tibble); library(stringr)
  library(foreach); library(dtw); library(augsynth)
})
source(file.path(mm_dir, "R", "functions.R"))
for (f in c("auxiliary.R", "pre_test_power.R")) {
  txt <- readLines(file.path(geolift_dir, "R", f))
  txt <- gsub("MarketMatching::best_matches", "best_matches", txt, fixed = TRUE)
  eval(parse(text = txt))
}

panel <- read.csv(panel_csv, stringsAsFactors = FALSE)
panel$time <- match(panel$date, sort(unique(panel$date)))
data <- panel[, c("location", "time", "Y")]

sorted_names <- function(x) {
  vapply(strsplit(x, ", ", fixed = TRUE), function(v) paste(sort(v), collapse = ", "), "")
}

for (ctype in c("block", "iid")) {
  for (w in c(0, 1)) {
    arm <- sprintf("%s_%s", ctype, w)
    runs <- numeric(reps)
    for (i in seq_len(reps)) {
      set.seed(42)
      runs[i] <- system.time(capture.output(ms <- suppressMessages(GeoLiftMarketSelection(
        data = data, treatment_periods = c(10, 15), N = c(2, 3, 4, 5),
        effect_size = seq(0, 0.2, 0.05), include_markets = "chicago",
        exclude_markets = "honolulu", cpic = 7.50, budget = 1e5,
        fixed_effects = TRUE, side_of_test = "two_sided", dtw = w,
        conformal_type = ctype, ns = 1000, parallel = FALSE, print = FALSE))))[["elapsed"]]
    }
    cat(sprintf("time\t%s\t%.4f\t%s\n", arm, min(runs),
                paste(sprintf("%.4f", runs), collapse = ",")))
    best <- ms$BestMarkets
    loc <- sorted_names(best$location)
    for (k in seq_len(nrow(best))) {
      cat(sprintf("best\t%s\t%s\t%d\t%d\t%.17g\t%.17g\n", arm, loc[k],
                  as.integer(best$duration[k]), as.integer(best$rank[k]),
                  best$EffectSize[k], best$Investment[k]))
    }
  }
}
cat(sprintf("session\tR\t%s\n", R.version.string))
cat(sprintf("session\taugsynth\t%s\n", as.character(packageVersion("augsynth"))))
cat(sprintf("session\tdtw\t%s\n", as.character(packageVersion("dtw"))))
cat(sprintf("session\tBLAS\t%s\n", extSoftVersion()[["BLAS"]]))
