"""Sample, series choice, preparation and labels of the Valencia external test (BIMCV-COVID19+, iterations 1 to 3).
The data have to be requested from BIMCV and unpacked locally. The rules are those of docs/external_test_plan.md.
python -m lat.external_bimcv order  --lists DIR --out sessions.json                         (DIR: the *-tvf.txt file lists of the archives)
python -m lat.external_bimcv prep   --sessions sessions.json --root DIR --out VOL --first 0 --last 1400
python -m lat.external_bimcv labels --log VOL/prep.jsonl --tsv Labels_covid_123.tsv --out labels.csv --first 0 --n 600"""
import argparse
import ast
import collections
import csv
import glob
import json
import os
import random

import numpy as np

TAGS = {"thick": "00180050", "orient": "00200037"}
MAP = {"Arterial wall calcification": ["aortic atheromatosis"], "Cardiomegaly": ["cardiomegaly"], "Pericardial effusion": ["pericardial effusion"],
       "Hiatal hernia": ["hiatal hernia"], "Lymphadenopathy": ["adenopathy"], "Emphysema": ["emphysema", "bullas"],
       "Atelectasis": ["atelectasis", "total atelectasis", "lobar atelectasis", "segmental atelectasis", "laminar atelectasis", "round atelectasis", "atelectasis basal"],
       "Lung nodule": ["nodule", "multiple nodules"], "Lung opacity": ["ground glass pattern", "infiltrates", "alveolar pattern", "increased density"],
       "Pulmonary fibrotic sequela": ["fibrotic band", "pulmonary fibrosis"],
       "Pleural effusion": ["pleural effusion", "loculated pleural effusion", "loculated fissural effusion", "hydropneumothorax"],
       "Consolidation": ["consolidation", "air bronchogram"], "Bronchiectasis": ["bronchiectasis"]}


def order(lists):
    """patients in random order (seed 0), one random CT session each, with the chest CT files above 8 MB of that session"""
    P = {}
    for f in sorted(glob.glob(os.path.join(lists, "*"))):
        arch = os.path.basename(f)[:-8]
        for line in open(f, encoding="utf-8", errors="replace"):
            p = line.split()
            n = p[-1]
            if n.endswith("ct.nii.gz") and "chest" in n and int(p[2]) > 8e6:
                q = n.split("/")
                P.setdefault(q[1], {}).setdefault(q[2], []).append((arch, n, int(p[2])))
    r = random.Random(0)
    o = sorted(P)
    r.shuffle(o)
    pick = [(s, r.choice(sorted(P[s]))) for s in o]
    return [(s, e, P[s][e]) for s, e in pick]


def axial(o):  # slice normal within 18 degrees of z
    return o and len(o) >= 6 and abs(np.cross(np.array(o[:3], float), np.array(o[3:6], float))[2]) > 0.95


def choose(series):
    """smallest file among the axial series of at most 3 mm, from the scan settings only"""
    ok = [q for q in series if axial(q["orient"]) and q["thick"] and 0 < q["thick"][0] <= 3]
    return min(ok, key=lambda q: q["size"]) if ok else None


def lungs(v, z):
    """first and last slice of the lungs: air inside the body (below -400 HU, not at the in-plane border) in parts of at least 0.3 litres"""
    from scipy import ndimage as ndi
    k = [max(1, int(round(4 / q))) for q in z]
    s = v[::k[0], ::k[1], ::k[2]]
    lab, n = ndi.label(s < -400)
    if not n:
        return None
    edge = np.unique(np.concatenate([lab[0].ravel(), lab[-1].ravel(), lab[:, 0].ravel(), lab[:, -1].ravel()]))
    c = np.bincount(lab.ravel()) * np.prod([q * r for q, r in zip(z, k)]) / 1e6
    ok = [i for i in range(1, n + 1) if i not in edge and c[i] >= 0.3]
    if not ok:
        return None
    f = np.flatnonzero(np.isin(lab, ok).any((0, 1)))
    return f[0] * k[2], min(v.shape[2], (f[-1] + 1) * k[2])


def prepare(im, out):
    """crop to the lungs plus 30 mm, resample to 1 x 1 x 3 mm. Returns the record of the scan"""
    import nibabel as nib
    import torch
    import torch.nn.functional as F
    im = nib.as_closest_canonical(im)
    v = np.asanyarray(im.dataobj).astype(np.float32)
    v = v[..., 0] if v.ndim == 4 else v
    z = [float(q) for q in im.header.get_zooms()[:3]]
    L = lungs(v, z)
    mm = 0 if L is None else round((L[1] - L[0]) * z[2], 1)
    if mm < 150:
        return dict(kept=0, lung=mm)
    m = int(round(30 / z[2]))
    v = v[..., max(0, L[0] - m):L[1] + m]
    size = [max(1, round(n * q / t)) for n, q, t in zip(v.shape, z, (1, 1, 3))]
    o = F.interpolate(torch.from_numpy(np.ascontiguousarray(v))[None, None], size=size, mode="trilinear", align_corners=False)[0, 0]
    nib.save(nib.Nifti1Image(o.round().clamp(-32768, 32767).numpy().astype(np.int16), np.diag([1., 1., 3., 1.])), out)
    return dict(kept=1, lung=mm)


def prep(a):
    import nibabel as nib
    S = json.load(open(a.sessions))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "prep.jsonl"), "a") as log:
        for i in range(a.first, min(a.last, len(S))):
            s, e, files = S[i]
            r = dict(i=i, sub=s, ses=e, kept=0)
            try:
                ser = []
                for _, n, size in files:
                    p = os.path.join(a.root, n.replace(".nii.gz", ".json"))
                    if os.path.exists(p):
                        j = json.load(open(p, encoding="utf-8"))
                        ser.append(dict(name=n, size=size, **{t: (j.get(v) or {}).get("Value") if isinstance(j.get(v), dict) else None for t, v in TAGS.items()}))
                q = choose(ser)
                if q is None:
                    r["why"] = "no thin axial series"
                else:
                    r.update(prepare(nib.load(os.path.join(a.root, q["name"])), os.path.join(a.out, f"b{i:04d}.nii.gz")))
            except Exception as x:  # noqa: BLE001  a broken file is counted and reported, not skipped silently
                r["err"] = repr(x)[:200]
            log.write(json.dumps(r) + "\n")
            log.flush()


def labels(a):
    csv.field_size_limit(10**9)
    L, seen = collections.defaultdict(set), set()
    for r in csv.DictReader(open(a.tsv, encoding="utf-8"), delimiter="\t"):
        k = (r["PatientID"], r["ReportID"])
        L[k] |= {x.strip() for x in ast.literal_eval(r["Labels"])} if r["Labels"].strip() else set()
        if r["Report"].strip():
            seen.add(k)
    R = {d["i"]: d for d in map(json.loads, open(a.log))}
    rows, st = [], collections.Counter()
    for i in sorted(q for q in R if q >= a.first):
        d = R[i]
        k = (d["sub"], d["ses"])
        st["read"] += 1
        if d.get("err"):
            st["error"] += 1
        elif not d.get("kept"):
            st[d.get("why") or "lung range below 150 mm"] += 1
        elif k not in seen:
            st["no report"] += 1
        else:
            rows.append([f"b{i:04d}", 1] + [int(any(t in L[k] for t in v)) for v in MAP.values()])
            if len(rows) >= a.n:
                break
    with open(a.out, "w", newline="") as o:
        w = csv.writer(o)
        w.writerow(["name", "kept"] + list(MAP))
        w.writerows(rows)
    print(len(rows), dict(st))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["order", "prep", "labels"])
    for k in ("lists", "sessions", "root", "log", "tsv", "out"):
        ap.add_argument("--" + k)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=1400)
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args()
    if a.what == "order":
        json.dump(order(a.lists), open(a.out, "w"))
    elif a.what == "prep":
        prep(a)
    else:
        labels(a)
