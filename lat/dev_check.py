"""Quick check on the development scans: existing heads (trained on the sharp read) applied unchanged to the tokens of
other reads, and the share of the sharp tokens that each read leaves unexplained.
python -m lat.dev_check VIEWS_WITH_{} HEADS_DIR SHARP_TOKENS_DIR READ_DIR [READ_DIR ...]"""
import os
import sys

import numpy as np
import torch

from lat.common import macro_auroc
from lat.distill import infer
from lat.fold import load_head


def main():
    views, heads, sharp, reads = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    B = torch.load(views.format("dev"), weights_only=False, mmap=True)
    y, names = B["y"].numpy(), B["names"]
    load = lambda d: torch.from_numpy(np.stack([np.load(os.path.join(d, n + ".npy")) for n in names]).astype(np.float32))
    s = load(sharp) if os.path.isdir(sharp) else B["x"][:, list(B["factors"]).index(int(sharp))].float()  # folder or cached factor
    var = ((s - s.mean(0)) ** 2).mean()
    for r in reads:
        t = load(r)
        v = "glance" if os.path.exists(os.path.join(heads, "glance_s0.pt")) else "plain"
        p = [torch.sigmoid(infer(load_head(os.path.join(heads, f"{v}_s{k}.pt"), t.shape[-1]), t[:, None])).numpy() for k in range(5)]
        share = (((t - s) ** 2).mean() / var).item()
        print(os.path.basename(r.rstrip("/")), "existing heads", round(float(np.mean([macro_auroc(y, q) for q in p])), 4),
              "unexplained token share", round(share, 3), flush=True)


if __name__ == "__main__":
    main()
