"""Apply saved student heads to another split (for example the untouched calibration or confirmation split).
For every RUNS/<dir matching --pattern>/<key>.pt it writes <key>.<split>.npz with the test-time probabilities.
python -m lat.predict_heads --runs DIR --pattern "rm2_s*" --split cal --feat F --cache C --split_dir S
                            --labels_train LT --labels_valid LV"""
import argparse
import glob
import os

import numpy as np
import torch

from lat.common import macro_auroc
from lat.distill import infer, load, view
from lat.train_views import ViewFusion


def main():
    ap = argparse.ArgumentParser()
    for k in ["runs", "split", "feat", "cache", "split_dir", "labels_train", "labels_valid"]:
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--pattern", default="*")
    ap.add_argument("--source", default="views", choices=["views", "reads"])
    ap.add_argument("--reads_feat", default="")
    ap.add_argument("--reads_names", default="")
    ap.add_argument("--grid", default="", help="token grid of the heads (default 4,6,6)")
    ap.add_argument("--view_factors", default="", help="factors kept in the views bundle (default all)")
    ap.add_argument("--only", default="", help="only checkpoints whose key starts with this (e.g. kdfeat@crop)")
    a = ap.parse_args()
    b = load(a, a.split)
    y = b["y"].numpy()
    for ck_path in sorted(glob.glob(os.path.join(a.runs, a.pattern, "*.pt"))):
        if a.only and not os.path.basename(ck_path).startswith(a.only):
            continue
        out = ck_path[:-3] + (".npz" if a.split == "test" else f".{a.split}.npz")
        if os.path.exists(out):
            continue
        ck = torch.load(ck_path, map_location="cuda", weights_only=False)
        m = ViewFusion(1, C=ck.get("C", 512), d=ck["d"], drop=ck["drop"], fusion="late", grid=ck.get("grid", (4, 6, 6))).cuda()
        m.load_state_dict(ck["state"])
        p = torch.sigmoid(infer(m, view(b, ck["factor"]))).numpy()
        np.savez_compressed(out, p=p.astype(np.float16), names=np.array(b["names"]), y=y.astype(np.uint8))
        print(os.path.relpath(out, a.runs), f"{macro_auroc(y, p):.4f}", flush=True)


if __name__ == "__main__":
    main()
