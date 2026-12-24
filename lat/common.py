"""Metrics, splits and bootstrap utilities."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def patient_of(name):
    p = name.split("_")
    return p[0] + "_" + p[1]


def macro_auroc(y, p):
    out = []
    for j in range(y.shape[1]):
        if 0 < y[:, j].sum() < len(y):
            out.append(roc_auc_score(y[:, j], p[:, j]))
    return float(np.mean(out))


def per_label_auroc(y, p):
    return np.array([roc_auc_score(y[:, j], p[:, j]) if 0 < y[:, j].sum() < len(y) else np.nan
                     for j in range(y.shape[1])])


def macro_auprc(y, p):
    return float(np.mean([average_precision_score(y[:, j], p[:, j]) for j in range(y.shape[1])
                          if y[:, j].sum() > 0]))


def f1_thresholds(y, p):
    """Per-label threshold maximising F1 (chosen on the development split, never on test)."""
    th = []
    for j in range(y.shape[1]):
        best, bt = -1, .5
        for t in np.unique(np.quantile(p[:, j], np.linspace(0.01, .99, 99))):
            pr = p[:, j] >= t
            tp = (pr & (y[:, j] == 1)).sum()
            f1 = 2 * tp / max(1, pr.sum() + y[:, j].sum())
            if f1 > best:
                best, bt = f1, t
        th.append(bt)
    return np.array(th)


def threshold_metrics(y, p, th):
    pr = p >= th
    tp = (pr & (y == 1)).sum(0)
    fp = (pr & (y == 0)).sum(0)
    fn = (~pr & (y == 1)).sum(0)
    f1 = 2 * tp / np.maximum(1, 2 * tp + fp + fn)
    acc = (pr == (y == 1)).mean(0)
    w = y.sum(0) / y.sum()
    prec = tp / np.maximum(1, tp + fp)
    rec = tp / np.maximum(1, tp + fn)
    return {"macro_f1": float(f1.mean()), "weighted_f1": float((f1 * w).sum()),
            "macro_acc": float(acc.mean()), "weighted_acc": float((acc * w).sum()),
            "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean())}


def ece(y, p, bins=15):
    """Expected calibration error over all (case, label) probabilities."""
    y, p = y.ravel(), p.ravel()
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p >= a) & (p < b) if b < 1 else (p >= a) & (p <= b)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def brier(y, p):
    return float(((p - y) ** 2).mean())


def all_metrics(y, p, th=None):
    out = {"auroc": macro_auroc(y, p), "auprc": macro_auprc(y, p), "ece": ece(y, p), "brier": brier(y, p)}
    if th is not None:
        out.update(threshold_metrics(y, p, th))
    return out


def cluster_bootstrap(names, stat_fn, n_boot=1000, seed=0):
    """Patient-level bootstrap: resample patients with replacement, keep all their scans."""
    pats = np.array([patient_of(n) for n in names])
    up, inv = np.unique(pats, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(up))]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(up), len(up))
        idx = np.concatenate([groups[i] for i in pick])
        vals.append(stat_fn(idx))
    return np.array(vals)


def boot_weights(names, n_boot=1000, seed=0):
    """Per-scan multiplicities for the same patient-level resamples that cluster_bootstrap draws."""
    pats = np.array([patient_of(n) for n in names])
    up, inv = np.unique(pats, return_inverse=True)
    rng = np.random.default_rng(seed)
    w = np.empty((n_boot, len(names)))
    for b in range(n_boot):
        w[b] = np.bincount(rng.integers(0, len(up), len(up)), minlength=len(up))[inv]
    return w


def boot_macro_auroc(y, p, w):
    """Macro AUROC for every resample at once (weights from boot_weights). Ties count one half,
    labels with no positive or no negative in a resample are left out of that resample's mean."""
    out = np.full((w.shape[0], y.shape[1]), np.nan)
    for j in range(y.shape[1]):
        o = np.argsort(p[:, j], kind="mergesort")
        s, pos = p[o, j], y[o, j] == 1
        ws = w[:, o]
        neg = np.where(pos, 0.0, ws)
        c0 = np.concatenate([np.zeros((len(w), 1)), np.cumsum(neg, 1)], 1)
        _, start, cnt = np.unique(s, return_index=True, return_counts=True)
        grp = np.repeat(np.arange(len(start)), cnt)
        a, e = start[grp], (start + cnt)[grp]
        below = c0[:, a] + 0.5 * (c0[:, e] - c0[:, a])
        wp = ws[:, pos].sum(1)
        wn = neg.sum(1)
        num = (ws[:, pos] * below[:, pos]).sum(1)
        ok = (wp > 0) & (wn > 0)
        out[ok, j] = num[ok] / (wp[ok] * wn[ok])
    return np.nanmean(out, 1)


def ci(vals, alpha=.05):
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
