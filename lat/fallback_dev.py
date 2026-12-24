"""Certified fallback, cheap test on development scans: how many decisions of existing heads change on the entry, and what
share of scans must get the sharp read to keep the changed share below alpha (conformal risk control, no labels)."""
import re
import sys

import numpy as np
from scipy.stats import norm

lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def youden(y, s):
    t = np.zeros(s.shape[1])
    for k in range(s.shape[1]):
        o = np.argsort(-s[:, k])
        yy = y[o, k] > 0.5
        j = np.cumsum(yy) / max(1, yy.sum()) - np.cumsum(~yy) / max(1, (~yy).sum())
        i = min(int(j.argmax()), len(o) - 2)
        t[k] = (s[o[i], k] + s[o[i + 1], k]) / 2
    return t


def crc(u, L, alpha):  # smallest share of sharp reads whose corrected risk is at most alpha; returns lambda
    o = np.argsort(u)  # accept the scans with the smallest u
    n, c = len(u), np.cumsum(L[o])
    ok = np.where((c + 1) / (n + 1) <= alpha)[0]
    return u[o[ok[-1]]] if len(ok) else -np.inf


def main(root, B=100):
    for e, sharp, entry in (("ctfm", "c_d1.5g1.5", "c_e4s_0"), ("merlin", "m_15", "m_m24s_0")):
        a, b = np.load(f"{root}/{sharp}/own_dev.npz"), np.load(f"{root}/{entry}/unch_dev.npz")
        assert (a["names"] == b["names"]).all()
        y, S, E = a["y"], lg(a["glance"]), lg(b["glance"])
        pid = np.array(["_".join(re.split("_", n)[:2]) for n in a["names"]])
        U = np.unique(pid)
        T = np.array([youden(y, s) for s in S])
        F = ((S > T[:, None]) != (E > T[:, None])).mean(-1)  # head, scan
        D = S > T[:, None]
        floor = np.mean([(D[i] != D[j]).mean() for i in range(5) for j in range(i)])
        print(f"{e}: changed decisions {F.mean():.4f} (heads {F.mean(1).round(3)}), between two heads on the sharp read {floor:.4f}")
        for al in (0.02, 0.03, 0.05, 0.08):
            R = []
            for r in range(B):
                rng = np.random.default_rng(r)
                h = set(rng.permutation(U)[: len(U) // 2])
                c = np.array([p in h for p in pid])
                for s in range(5):
                    sd = (S[s, c] - E[s, c]).std(0)
                    u = norm.cdf(-np.abs(E[s] - T[s]) / sd).mean(1)
                    acc = u[~c] <= crc(u[c], F[s, c], al)
                    f, sh = F[s, ~c], 1 - acc.mean()
                    ora = np.sort(f)[: int(acc.sum())].sum() / len(f)
                    R.append((sh, (f * acc).mean(), f.mean() * (1 - sh), ora))
            m = np.mean(R, 0)
            print(f"  alpha {al}: sharp reads {m[0]:.3f} changed {m[1]:.4f}, random routing {m[2]:.4f} (ratio {m[1] / m[2]:.2f}), best possible {m[3]:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
