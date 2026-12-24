"""Share of the decisions of existing heads that change when the read changes (thresholds from the development scans of the
sharp read), beside the share that differs between two heads trained from different seeds on the same sharp read."""
import json
import re
import sys

import numpy as np

from lat.fallback_dev import youden


def main(root, out, B=1000):
    R = {}
    for e, sharp, ent, two, alone, rest, own in (("ctfm", "c_d1.5g1.5", ["c_e4s_0", "c_e4s_1", "c_e4s_2"], "c_2", "c_stusw", "c_restw", "c_d6g6"),
                                           ("merlin", "m_15", ["m_m24s_0", "m_m24s_1", "m_m24s_2"], "m_2", "m_stumsw", "m_restw", "m_d2x3g2x3")):
        z = np.load(f"{root}/{sharp}/own_dev.npz")
        T = np.array([youden(z["y"], s) for s in z["glance"]])[:, None]
        for sp in ("test", "cal", "confirm"):
            z = np.load(f"{root}/{sharp}/own_{sp}.npz")
            S, y = z["glance"] > T, z["y"] > 0.5
            ch = lambda r: ((np.load(f"{root}/{r}/unch_{sp}.npz")["glance"] > T) != S).mean((0, 2))
            F = {"entry": np.mean([ch(r) for r in ent], 0), "seeds": np.mean([(S[i] != S[j]).mean(-1) for i in range(5) for j in range(i)], 0)}
            for k, r in (("two", two), ("alone", alone), ("rest", rest), ("own", own)):
                try:
                    F[k] = ch(r)
                except FileNotFoundError:
                    pass
            pid = np.array(["_".join(re.split("_", n)[:2]) for n in z["names"]])
            U = np.unique(pid)
            ix, rng = [np.where(pid == u)[0] for u in U], np.random.default_rng(0)
            D = {k: [] for k in F}
            for _ in range(B):
                i = np.concatenate([ix[j] for j in rng.integers(0, len(U), len(U))])
                for k in F:
                    D[k].append(F["entry"][i].mean() - F[k][i].mean())
            R[f"{e}/{sp}"] = {k: {"changed": float(F[k].mean()), "entry_minus": [float(F["entry"].mean() - F[k].mean()), *map(float, np.quantile(D[k], [.025, .975]))]} for k in F}
            print(e, sp, {k: round(float(v.mean()), 4) for k, v in F.items()}, "entry - seeds", np.round(R[f"{e}/{sp}"]["seeds"]["entry_minus"], 4))
    json.dump(R, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
