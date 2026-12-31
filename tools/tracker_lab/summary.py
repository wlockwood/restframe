"""Print medians with coverage and lower-tail real clip scores."""
import csv
from collections import defaultdict
import sys

import numpy as np


def summarize(path):
    groups = defaultdict(list)
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            groups[row["case"], row["method"]].append(row)
    cases = list(dict.fromkeys(c for c, m in groups))
    methods = list(dict.fromkeys(m for c, m in groups))
    print("method", *cases, "gap30_p10 gap30_ms" if "gap30" in cases else "")
    for method in methods:
        cells = [method]
        for case in cases:
            rows = groups[case, method]
            scores = [float(r["score"]) for r in rows if r["score"]]
            cell = f"{np.median(scores):.3f}" if scores else "-"
            if len(scores) != len(rows):
                cell += f"({len(scores)}/{len(rows)})"
            cells.append(cell)
        if "gap30" not in cases:
            print(*cells)
            continue
        rows = groups["gap30", method]
        if not rows:
            print(*cells, "-", "-")
            continue
        scores = [float(r["score"]) for r in rows if r["score"]]
        print(*cells, f"{np.percentile(scores, 10):.3f}" if scores else "-",
              f"{np.median([float(r['ms']) for r in rows]):.1f}")


    if "gain_chain" not in methods or "gap30" not in cases:
        return
    data = [row for rows in groups.values() for row in rows]
    by_method = {m: {r["index"]: float(r["score"]) for r in data
                     if r["case"] == "gap30" and r["method"] == m and r["score"]}
                 for m in methods}
    print("Paired against gain_chain: method, shared windows, wins, median difference")
    baseline = by_method["gain_chain"]
    for method, scores in by_method.items():
        shared = baseline.keys() & scores.keys()
        if shared and method != "gain_chain":
            diffs = [scores[i]-baseline[i] for i in shared]
            print(method, len(shared), sum(d > 0 for d in diffs), f"{np.median(diffs):+.3f}")

if __name__ == "__main__":
    summarize(sys.argv[1])



