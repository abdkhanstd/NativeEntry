"""Operations of the entry network and of the frozen deep stages, separately, for one volume shape."""
import argparse
import json

import torch
import torch.nn.functional as F

from lat.encoders import ENCODERS
from lat.entry_time import Split, gflops, load_entry

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="ctfm")
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--shape", default="112,352,352")
    ap.add_argument("--entry", required=True, help="RUN/last.pt@POOL")
    a = ap.parse_args()
    _, net, _ = ENCODERS[a.encoder][0](a.model_dir)
    p, d = a.entry.split("@")
    d = [int(k) for k in d.split("x")]
    m, ck = load_entry(p)
    sp = Split(a.encoder, net, ck["args"]["door"])
    v = torch.rand(1, 1, *map(int, a.shape.split(",")), device="cuda")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        ent = lambda v: m.raw(m(sp.inp(F.avg_pool3d(v, (d[0], d[-1], d[-1]), ceil_mode=True))))
        h = ent(v)
        print(json.dumps({"entry": round(gflops(ent, v), 1), "deep": round(gflops(sp.deep, h), 1), "cut_shape": list(h.shape)}))
