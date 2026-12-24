"""Picks, on the development scans alone, the version of every rival (trained on crops or on whole scans) that enters the
planned tests, separately for existing heads and for new heads. python -m lat.rival_pick FINAL OUT.json"""
import json
import sys

import numpy as np

from lat.final_score import aucs

V = {"c": {"alone": ["c_stus", "c_stusw"], "rest": ["c_rest", "c_restw"]}, "m": {"alone": ["m_stums", "m_stumsw"], "rest": ["m_rest", "m_restw"]}}


def dev(root, run, read):
    z = np.load(f"{root}/{run}/{read}_dev.npz")
    return float(np.mean([np.nanmean(aucs(z["y"].astype(float), p)) for p in z["glance"]]))


if __name__ == "__main__":
    root, out = sys.argv[1:3]
    R = {}
    for e, q in V.items():
        R[e] = {}
        for r, runs in q.items():
            a = {h: {v: dev(root, v, h) for v in runs} for h in ("unch", "own")}
            R[e][r] = {"versions": runs, "dev": a, **{h: max(a[h], key=a[h].get) for h in a}}
            print(e, r, {h: {v: round(x, 4) for v, x in a[h].items()} for h in a}, "picked: existing heads", R[e][r]["unch"], ", new heads", R[e][r]["own"])
        w = {"c": "c_e4sw", "m": "m_m24sw"}[e]
        c = {"c": "c_e4s_", "m": "m_m24s_"}[e]
        print(e, "NativeEntry, not picked: whole scans", {h: round(dev(root, w, h), 4) for h in ("unch", "own")}, "crops, three seeds", {h: [round(dev(root, c + str(k), h), 4) for k in range(3)] for h in ("unch", "own")})
    json.dump(R, open(out, "w"), indent=1)
