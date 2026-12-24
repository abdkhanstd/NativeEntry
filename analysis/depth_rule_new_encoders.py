# Handover depths on Models Genesis and SuPreM (r54.sh). choose: agreement on the development scans, no labels, choice written; judge: AUROC with 1,000 resamples of patients
import json, os, sys, time
import numpy as np
from scipy.stats import rankdata
W = os.path.join(os.environ.get('NE_WORK', 'work'), '')  # run folder; the names below it are those of our runs
P, D, what, n = W + 'r37/', W + 'r54/', sys.argv[1], sys.argv[2]
L = ('lad_4', 'lad_3', 'lad_2', 'lad_0')  # from late (cheap) to early handover
OPS = {'lad_4': 285.8, 'lad_3': 477.3, 'lad_2': 1170.4, 'lad_0': 2118.0}
rk = lambda p: np.apply_along_axis(rankdata, 0, p)
sp = lambda a, b: float(np.mean([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(a.shape[1])]))
if what == 'choose':
    rd = lambda f: (lambda z: (z['plain'].mean(0), [str(t) for t in z['names']]))(np.load(f))
    s, names = rd(f'{P}fin/{n}_sharp/own_dev.npz')
    A = {}
    for r in L + ('entry',):
        p, m = rd(f'{P}unch/{n}/entry_dev.npz' if r == 'entry' else f'{D}unch/{n}/{r}_dev.npz'); assert m == names; A[r] = sp(rk(p), rk(s))
    b = max(A[r] for r in L)
    c = next(r for r in L if A[r] >= b - 0.02)
    M = [r for r in L if OPS[r] < 1661.0]; b2 = max(A[r] for r in M); c2 = next(r for r in M if A[r] >= b2 - 0.02)  # second form: only depths with fewer operations than the sharp read
    json.dump({'written': time.strftime('%Y-%m-%d %H:%M:%S'), 'rule': 'cheapest depth at most 0.02 below the best agreement', 'agreement': A, 'choice': c, 'choice among cheaper depths': c2}, open(f'{D}choice_{n}.json', 'w'), indent=1); print(n, {k: round(v, 4) for k, v in A.items()}, 'choice', c, 'among depths cheaper than the sharp read', c2); sys.exit()
J = json.load(open(f'{D}choice_{n}.json')); c, c2 = J['choice'], J['choice among cheaper depths']
def auc(p, y, w):
    v = []
    for j in range(y.shape[1]):
        o = np.argsort(p[:, j], kind='stable'); l, ww, q = y[o, j], w[o], p[o, j]; s = np.cumsum(ww * (1 - l)); _, i, k = np.unique(q, return_index=True, return_inverse=True); e = np.append(i[1:], len(q)) - 1
        lo = np.where(i > 0, s[i - 1], 0); n1 = (ww * l).sum(); v.append(((ww * l) * (lo[k] + s[e][k]) / 2).sum() / (n1 * s[-1]) if n1 > 0 else np.nan)
    return float(np.nanmean(v))
rd = lambda f: (lambda z: (z['plain'], z['y'].astype(float), [str(t) for t in z['names']]))(np.load(f))
O = {'choice': c, 'choice among cheaper depths': c2}
for t in ('test', 'confirm', 'dev'):
    S = {r + '/old': rd(f'{D}unch/{n}/{r}_{t}.npz') for r in L}
    for k, f in [('entry/old', f'{P}unch/{n}/entry_{t}.npz'), ('entry/new', f'{P}fin/{n}_entry/own_{t}.npz'), ('sharp', f'{P}fin/{n}_sharp/own_dev.npz' if t == 'dev' else W + f'r43/{n}/sharp_test.npz')] + [(r + '/new', f'{D}fin/{n}_{r}/own_{t}.npz') for r in L]:
        if os.path.exists(f) and not (k == 'sharp' and t == 'confirm'): S[k] = rd(f)
    y, names = S['lad_3/old'][1:]; assert all(v[2] == names for v in S.values())
    g = np.unique(['_'.join(q.split('_')[:2]) for q in names], return_inverse=True)[1]; m = g.max() + 1; rng = np.random.default_rng(1)
    A = {k: float(np.mean([auc(h, y, np.ones(len(y))) for h in v[0]])) for k, v in S.items()}; B = {k: [] for k in S}
    for _ in range(1000):
        w = np.bincount(rng.integers(0, m, m), minlength=m)[g].astype(float)
        for k, v in S.items(): B[k].append(np.mean([auc(h, y, w) for h in v[0]]))
    best = max(L, key=lambda r: A[r + '/old'])
    best2 = max((r for r in L if OPS[r] < 1661.0), key=lambda r: A[r + '/old'])
    C = [('lad_3/old', 'entry/old'), ('lad_3/old', 'lad_4/old'), ('lad_2/old', 'lad_3/old'), ('lad_0/old', 'lad_2/old'), ('lad_0/old', 'lad_4/old'), (c + '/old', best + '/old'), (c2 + '/old', best2 + '/old')] + [(r + '/old', 'sharp') for r in L] + [(r + '/new', 'sharp') for r in L] + [('lad_3/new', 'entry/new')]
    O[t] = {'auroc': A, 'best': best, 'cmp': {a + ' - ' + b: [A[a] - A[b], *np.percentile(np.array(B[a]) - np.array(B[b]), [2.5, 97.5]).tolist()] for a, b in C if a in A and b in A}}
    print(n, t, 'choice', c, 'most accurate', best, {k: round(v, 4) for k, v in A.items()}); [print('   ', k, '%+.4f [%+.4f, %+.4f]' % tuple(v)) for k, v in O[t]['cmp'].items()]
json.dump(O, open(f'{D}judge_{n}.json', 'w'), indent=1)
