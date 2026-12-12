"""The tables of profile.py's records. python table.py results/<name>.json ..."""
import json, sys
for path in sys.argv[1:]:
    d = json.load(open(path)); recs = d["subproblems"]
    nodes = sum(x["nodes"] for x in recs) or 1; work = sum(x["work"] for x in recs) or 1
    secs = sum(x["seconds"] for x in recs) or 1
    print(f"\n{path}: {d['markets']} markets, seed {d['seed']}, from the {d['start']} design {d['start_cost']:.6f} "
          f"to {d['end_cost']:.6f} (root bound {d['root']:.6f}), {d['seconds']:.1f} s")
    print("| size | subproblems | skipped | nodes | share of nodes | share of visits | share of seconds | "
          "largest tree, nodes | covers | cost removed |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for dim in sorted({x["dim"] for x in recs}):
        rs = [x for x in recs if x["dim"] == dim]
        print(f"| {dim} | {len(rs)} | {d['calls'][str(dim)] - len(rs)} | {sum(x['nodes'] for x in rs):,} | "
              f"{100 * sum(x['nodes'] for x in rs) / nodes:.1f}% | {100 * sum(x['work'] for x in rs) / work:.1f}% | "
              f"{100 * sum(x['seconds'] for x in rs) / secs:.1f}% | {max(x['nodes'] for x in rs):,} | "
              f"{sum(x['took'] for x in rs)} | {sum(x['removed'] for x in rs):.6f} |")
    took = [x for x in recs if x["took"]]
    paying = {x["dim"] for x in took}
    first = min((i for i, x in enumerate(recs) if x["took"]), default=len(recs))
    last = max((i for i, x in enumerate(recs) if x["took"]), default=-1)
    share = lambda rs, key: 100 * sum(x[key] for x in rs) / (work if key == "work" else nodes)
    print(f"visits: {share(recs[:first], 'work'):.1f}% before the first cover, {share(recs[last + 1:], 'work'):.1f}% "
          f"after the last, {share([x for x in recs if x['dim'] not in paying], 'work'):.1f}% at sizes that took no "
          f"cover, {share([x for x in recs if not x['took']], 'work'):.1f}% in subproblems that took none; "
          f"stopped by a cap: {sum(x['status'] != 'proved' for x in recs)}")
