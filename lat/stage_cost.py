"""Where a frozen 3D encoder spends its compute: share of the operations, time and weights of every stage."""
import json
import sys
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from lat.encoders import ENCODERS


def main():
    out = {}
    for name, md in (a.split("=") for a in sys.argv[1:]):
        fwd, net, _ = ENCODERS[name][0](md)
        rows = []
        if name == "ctfm":
            st = [("conv_init", net.conv_init)]
            for i, lv in enumerate(net.layers):
                st.append((f"level{i + 1}", torch.nn.Sequential(lv["blocks"], *([lv["downsample"]] if i < len(net.layers) - 1 else []))))
        else:
            class Three(torch.nn.Module):  # one intensity channel, read three times
                def forward(self, x):
                    return x.expand(-1, 3, -1, -1, -1)
            st = [("conv1", torch.nn.Sequential(Three(), net.conv1, net.bn1, net.relu, net.maxpool))] + [(f"layer{i}", getattr(net, f"layer{i}")) for i in (1, 2, 3, 4)]
        x = torch.randn(1, 1, 112, 352, 352, device="cuda", dtype=torch.float16)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            h = x.flip(3).flip(4) if name != "ctfm" else x
            seq = []
            for n, m in st:
                for rep in range(3):
                    torch.cuda.synchronize()
                    t0 = time.time()
                    y = m(h)
                    torch.cuda.synchronize()
                    dt = time.time() - t0
                with FlopCounterMode(display=False) as fc:
                    m(h)
                seq.append({"stage": n, "in": list(h.shape[1:]), "out": list(y.shape[1:]), "gflop": fc.get_total_flops() / 1e9,
                            "ms": dt * 1e3, "mparam": sum(p.numel() for p in m.parameters()) / 1e6})
                h = y
        G, M, P = (sum(r[k] for r in seq) for k in ("gflop", "ms", "mparam"))
        print(name, f"total {G:.0f} GFLOP {M:.0f} ms {P:.1f} M weights, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        for r in seq:
            print(f"  {r['stage']:10s} in {str(r['in']):24s} out {str(r['out']):24s} {100 * r['gflop'] / G:5.1f}% ops {100 * r['ms'] / M:5.1f}% time {100 * r['mparam'] / P:6.2f}% weights")
        out[name] = seq
    json.dump(out, open("stage_cost.json", "w"), indent=1)


if __name__ == "__main__":
    main()
