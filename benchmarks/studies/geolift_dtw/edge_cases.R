# Two inputs on which GeoLift's MarketSelection and a port have to part:
# a market that is an exact scaled copy of another, and a constant market.
#
#   Rscript edge_cases.R <GeoLift-Legacy checkout> <MarketMatching checkout>
#
# Same checkouts and the same sourcing as reference.R.
suppressMessages({library(dplyr); library(tidyr); library(dtw)})
args <- commandArgs(trailingOnly = TRUE)
source(file.path(args[2], "R", "functions.R"))
extract_fn <- function(path, name) { for (e in parse(path, keep.source = FALSE)) if (is.call(e) && identical(e[[1]], as.name("<-")) && identical(e[[2]], as.name(name))) return(e); stop(name) }
eval(parse(text = gsub("MarketMatching::best_matches", "best_matches", deparse(extract_fn(file.path(args[1], "R", "pre_test_power.R"), "MarketSelection")), fixed = TRUE)))
eval(extract_fn(file.path(args[1], "R", "auxiliary.R"), "MarketCorrelations"))
a <- c(1, 2, 4, 3, 5, 8, 6, 7)
mk <- function(l, y) data.frame(location = l, time = seq_along(y), Y = y)
# "aaa" is an exact scaled copy of "bbb" and sorts before it
d <- rbind(mk("bbb", a), mk("aaa", 2 * a), mk("ccc", c(3, 1, 2, 5, 4, 6, 8, 9)), mk("ddd", c(9, 7, 8, 5, 6, 3, 2, 1)))
cat("cor(a, 2a) == 1:", cor(a, 2 * a) == 1, "\n")
cat("-- dtw = 0, MarketCorrelations (column 1 is the anchor)\n"); print(MarketSelection(d, dtw = 0))
# a constant market
d2 <- rbind(d, mk("eee", rep(4, 8)))
cat("-- dtw = 1 with a constant market\n"); print(suppressWarnings(MarketSelection(d2, dtw = 1)))
cat("-- dtw = 0 with a constant market\n"); print(suppressWarnings(MarketSelection(d2, dtw = 0)))
