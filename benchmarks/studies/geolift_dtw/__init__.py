"""GeoLift's market ranking at ``dtw > 0``, in numpy, against the R it ports.

``GeoLiftMarketSelection`` ranks each market's neighbours before it nominates
test regions. At ``dtw = 0``, its default, the ranking is a Pearson correlation
and GEOX already reproduces it. At ``dtw > 0`` the ranking comes from
``MarketMatching::best_matches``, which blends a dynamic time warping distance
with the correlation. This study ports that branch and compares it with the R,
market by market.
"""
