"""Collects the results of the handover depths from results/depth: python analysis/depth_summary.py OUT.json results/agreement.json. Gives results/depth.json."""
import json, os, re, sys
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "depth")
J = lambda f: json.load(open(os.path.join(H, f), encoding="utf-8")) if os.path.exists(os.path.join(H, f)) else None
AG = json.load(open(sys.argv[2], encoding="utf-8"))
E = {"CT-FM": dict(p="c", sharp="c_d1.5g1.5", one="c_e4swL", alone="c_stuswL", enl="c_enlL", D=["5", "4", "3", "0"], t="time_ctfm.json", rs="read 1:1.5", rep="ladder_report_depth_{}.json"),
     "Merlin": dict(p="m", sharp="m_15", one="m_m24swL", alone="m_stumswL", enl="m_enlL", D=["3_36", "3_24", "3", "0"], t="time_merlin.json", rs="read 1:1x1.5", rep="ladder_report_depth_merlin_{}.json")}
O = {}
ch = open(os.path.join(H, "ladder_choice.txt")).read()
for e, q in E.items():
    T = J(q["t"])["reads"]
    a = {k: float(v) for k, v in re.findall(r"'(\w+)': ([\d.]+)", next(l for l in ch.split("\n") if l.startswith(e)))}
    o = O[e] = {"rows": {}, "cmp": {}, "choice": re.search(r"choice: (\w+)", next(l for l in ch.split("\n") if l.startswith(e))).group(1)}
    names = {"sharp": q["sharp"], "one": q["one"], **{"lad_" + d: f"{q['p']}_lad_{d}" for d in q["D"]}}
    for k, n in names.items():
        c = T[q["rs"] if k == "sharp" else n]
        r = o["rows"][k] = {"gflop": c["gflop"], "ms": c["ms"], "mb": c["mb"]}
        if k != "sharp":
            r["agree"] = a[n] if n in a else AG[e][n]["agree"]
        elif e == "CT-FM":
            r.update(gflop=1661.3, mb=1280)  # as in the main table (padded to the grid of the stored reads)
        for s in ("test", "confirm"):
            R = J(q["rep"].format(s))["runs"]
            r[s] = R[n + ("@glance" if k == "sharp" else "/unch@glance")]["auroc"]
            N = J(f"ladder_report_new_{s}.json")
            if N and n + "@glance" in N["runs"]:
                r["new_" + s] = N["runs"][n + "@glance"]["auroc"]
    L = [k for k in o["rows"] if k.startswith("lad_") and o["rows"][k]["gflop"] < o["rows"]["sharp"]["gflop"]]  # second form of the rule (not blind for these two encoders)
    o["choice2"] = next(k for k in L if o["rows"][k]["agree"] >= max(o["rows"][q]["agree"] for q in L) - 0.02)
    inv = {v: k for k, v in names.items()}
    inv.update({q["alone"]: "alone", q["enl"]: "enl"})
    for s in ("test", "confirm"):
        for f, w in ((q["rep"].format(s), "old"), (f"ladder_report_new_{s}.json", "new")):
            for c in (J(f) or {"cmp": []})["cmp"]:
                x, y = (t.split("@")[0].replace("/unch", "") for t in (c["a"], c["b"]))
                if x in inv and y in inv:
                    o["cmp"][f"{inv[x]}-{inv[y]} {w} {s}"] = [c["diff"], c["lo"], c["hi"]]
    P = J("place_test.json")
    if P and q["enl"] + "/unch@glance" in P["runs"]:  # learned enlargement trained on its own (r48)
        o["enl"] = {s: {"old": J(f"place_{s}.json")["runs"][q["enl"] + "/unch@glance"]["auroc"], "new": J(f"place_{s}.json")["runs"][q["enl"] + "@glance"]["auroc"]} for s in ("test", "confirm")}
        for s in ("test", "confirm"):
            for c in J(f"place_{s}.json")["cmp"]:
                o["enl"][f"{c['a']} - {c['b']} {s}"] = [c["diff"], c["lo"], c["hi"]]
OPS = {"sharp": 1661.0, "one": 477.3, "lad_4": 285.8, "lad_3": 477.3, "lad_2": 1170.4, "lad_0": 2118.0}  # volume of 112 x 240 x 240 voxels
for e, n in (("Models Genesis", "genesis"), ("SuPreM", "suprem")):
    C, R = J(f"choice_{n}.json"), J(f"judge_{n}.json")
    if not (C and R):
        continue
    o = O[e] = {"rows": {}, "cmp": {}, "choice": C["choice"], "choice2": C["choice among cheaper depths"]}
    T = J(f"time_{n}.json")["reads"]
    for k in ("sharp", "one", "lad_4", "lad_3", "lad_2", "lad_0"):
        z = "entry" if k == "one" else k
        c = T["read 1:1x1.5" if k == "sharp" else k]
        r = o["rows"][k] = {"gflop": OPS[k], "ms": c["ms"], "mb": c["mb"]}
        if k != "sharp":
            r["agree"] = C["agreement"][z]
        for s in ("test", "confirm"):
            A = R[s]["auroc"]
            for key, w in (("sharp" if k == "sharp" else z + "/old", s), (z + "/new", "new_" + s)):
                if key in A:
                    r[w] = A[key]
    for s in ("test", "confirm"):
        for c, v in R[s]["cmp"].items():
            x, y = (t.replace("entry", "one") for t in c.split(" - "))
            o["cmp"][f"{x.split('/')[0]}-{y.split('/')[0]} {(x.split('/') + ['old'])[1]} {s}"] = v
json.dump(O, open(sys.argv[1], "w"), indent=1)
print({e: list(o["rows"]) for e, o in O.items()}, {e: sorted(o["cmp"])[:4] for e, o in O.items()})
