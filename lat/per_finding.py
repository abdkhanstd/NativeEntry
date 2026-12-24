"""Per finding: does the finding need detail or scale? Seed-mean AUROC of saved development predictions."""
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

from lat.data import LABELS

root, reads = sys.argv[1], sys.argv[2].split(",")
A = {}
for r in reads:
    z = np.load(os.path.join(root, r, "dev_glance.npz"))
    A[r] = np.array([[roc_auc_score(z["y"][:, j], p[:, j]) for j in range(len(LABELS))] for p in z["p"]]).mean(0)
y = z["y"]
print(f"{'finding':34s} pos " + " ".join(f"{r:>7s}" for r in reads))
for j, l in enumerate(LABELS):
    print(f"{l:34s} {int(y[:, j].sum()):3d} " + " ".join(f"{A[r][j]:7.3f}" for r in reads))
print(f"{'mean':38s} " + " ".join(f"{A[r].mean():7.4f}" for r in reads))
