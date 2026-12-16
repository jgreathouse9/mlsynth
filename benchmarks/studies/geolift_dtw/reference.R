# Live reference for GeoLift's MarketSelection at dtw > 0.
#
# Sources GeoLift-Legacy's own MarketSelection / MarketCorrelations and
# MarketMatching's own best_matches / calculate_distances from their checkouts,
# unmodified apart from dropping the `MarketMatching::` prefix (the package is
# not installed -- its bsts/Boom/CausalImpact imports are not needed by
# best_matches -- so the function is taken from the sourced file).
#
#   GeoLift-Legacy  5ec1b6ca380b7b2632a5b1208d31a9d0a0c449c4  (2.7.5)
#   MarketMatching  5fe368e00a5ee62ca6ef20cf33ba150200a3a713  (cran, 1.2.1)
#   dtw             5a4aef71e14a3df0115104f58ffcdc3652859f12  (cran, 1.23-3)
#
#   Rscript reference.R <GeoLift-Legacy checkout> <MarketMatching checkout> \
#       basedata/geolift_market_data.csv benchmarks/studies/geolift_dtw/gold
args <- commandArgs(trailingOnly = TRUE)
geolift_dir <- args[1]; mm_dir <- args[2]; panel_csv <- args[3]; out_dir <- args[4]

suppressMessages({library(dplyr); library(tidyr); library(dtw)})

source(file.path(mm_dir, "R", "functions.R"))

extract_fn <- function(path, name) {
  exprs <- parse(path, keep.source = FALSE)
  for (e in exprs) {
    if (is.call(e) && identical(e[[1]], as.name("<-")) && identical(e[[2]], as.name(name))) {
      return(e)
    }
  }
  stop("function not found: ", name)
}
ms <- extract_fn(file.path(geolift_dir, "R", "pre_test_power.R"), "MarketSelection")
ms_txt <- gsub("MarketMatching::best_matches", "best_matches", deparse(ms), fixed = TRUE)
eval(parse(text = ms_txt))
eval(extract_fn(file.path(geolift_dir, "R", "auxiliary.R"), "MarketCorrelations"))

panel <- read.csv(panel_csv, stringsAsFactors = FALSE)
dates <- sort(unique(panel$date))
panel$time <- match(panel$date, dates)
data <- panel[, c("location", "time", "Y")]

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
for (excl in list(character(0), "honolulu")) {
  tag <- if (length(excl)) "excl" else "all"
  for (w in c(0, 0.25, 0.5, 0.75, 1)) {
    bc <- suppressMessages(MarketSelection(data, dtw = w, exclude_markets = excl))
    write.table(bc, file.path(out_dir, sprintf("best_controls_%s_%s.csv", tag, w)),
                sep = ",", row.names = FALSE, col.names = FALSE, quote = FALSE)
  }
}

# Seam-level dump: every pair's raw DTW distance, relative distance and
# correlation, straight from best_matches at dtw = 1 on the full panel.
astime <- seq(as.Date("2000/1/1"), by = "day", length.out = max(data$time))
d2 <- data; d2$astime <- astime[d2$time]
mm <- best_matches(data = d2, id_variable = "location", date_variable = "astime",
                   matching_variable = "Y", parallel = FALSE, warping_limit = 1,
                   dtw_emphasis = 1, start_match_period = min(d2$astime),
                   end_match_period = max(d2$astime),
                   matches = length(unique(d2$location)) - 1)
bm <- mm$BestMatches[, c("location", "BestControl", "RelativeDistance", "Correlation", "rank")]
bm$RAWDIST <- mm$BestMatches$RAWDIST
write.csv(format(bm, digits = 17), file.path(out_dir, "best_matches_dtw1.csv"),
          row.names = FALSE, quote = FALSE)
cat("reference written to", out_dir, "\n")
