# GeoLiftMarketSelection on GeoLift's walkthrough configuration, at dtw = 0 and
# dtw = 1, under block and iid conformal inference.
#
# Sourced unmodified from the checkouts reference.sh makes, apart from dropping
# the `MarketMatching::` prefix (MarketMatching is sourced, not installed).
# run_simulations is wrapped to keep its per-cell table, which
# GeoLiftMarketSelection otherwise reduces to BestMarkets.
#
# Writes, per configuration <conformal>_<dtw>:
#   cells_<tag>.csv  one row per (region, duration, effect size): the conformal
#                    p-value, the scaled L2 imbalance, the detected lift, the
#                    ATT and the investment, at 17 significant digits
#   best_<tag>.csv   the BestMarkets table GeoLiftMarketSelection returns
# and prints the == REFERENCE VALUES == block generate.py parses.
args <- commandArgs(trailingOnly = TRUE)
geolift_dir <- args[1]; mm_dir <- args[2]; panel_csv <- args[3]; out_dir <- args[4]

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
cells <- NULL
run_simulations_geolift <- run_simulations
run_simulations <- function(...) {
  out <- run_simulations_geolift(...)
  cells <<- rbind(cells, out)
  out
}

panel <- read.csv(panel_csv, stringsAsFactors = FALSE)
panel$time <- match(panel$date, sort(unique(panel$date)))
data <- panel[, c("location", "time", "Y")]

num17 <- function(df) {
  for (k in names(df)) if (is.numeric(df[[k]])) df[[k]] <- sprintf("%.17g", df[[k]])
  df
}
sorted_names <- function(x) {
  vapply(strsplit(x, ", ", fixed = TRUE), function(v) paste(sort(v), collapse = ", "), "")
}

cat("== REFERENCE VALUES ==\n")
for (ctype in c("block", "iid")) {
  for (w in c(0, 1)) {
    tag <- sprintf("%s_%s", ctype, w)
    cells <- NULL
    set.seed(42)
    elapsed <- system.time(capture.output(ms <- suppressMessages(GeoLiftMarketSelection(
      data = data, treatment_periods = c(10, 15), N = c(2, 3, 4, 5),
      effect_size = seq(0, 0.2, 0.05), include_markets = "chicago",
      exclude_markets = "honolulu", cpic = 7.50, budget = 1e5,
      fixed_effects = TRUE, side_of_test = "two_sided", dtw = w,
      conformal_type = ctype, ns = 1000, parallel = FALSE, print = FALSE))))[["elapsed"]]
    cells$location <- sorted_names(cells$location)
    write.csv(num17(cells), file.path(out_dir, sprintf("cells_%s.csv", tag)), row.names = FALSE)
    best <- ms$BestMarkets
    write.csv(num17(best), file.path(out_dir, sprintf("best_%s.csv", tag)), row.names = FALSE)
    cat(sprintf("%s_n_cells\t%d\n", tag, nrow(cells)))
    cat(sprintf("%s_n_regions\t%d\n", tag, length(unique(cells$location))))
    cat(sprintf("%s_n_best\t%d\n", tag, nrow(best)))
    cat(sprintf("%s_elapsed_s\t%.3f\n", tag, elapsed))
  }
}
cat("== SESSION INFO ==\n")
cat(R.version.string, "\n")
for (p in c("augsynth", "dtw", "dplyr", "tidyr", "osqp")) {
  cat(p, as.character(packageVersion(p)), "\n")
}
