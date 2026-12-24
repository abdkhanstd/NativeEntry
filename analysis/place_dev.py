# all settings in which NativeEntry and the restorer were compared at equal operations: agreement with the sharp read (no labels) and AUROC of the averaged output of the five existing heads, development scans; patient bootstrap
import numpy as np, json, os
from scipy.stats import rankdata
W = os.path.join(os.environ.get('NE_WORK', 'work'), '')  # run folder; the names below it are those of our runs
P=W; F=P+'fold/final/'; R=P+'r27/fin/'; Q=P+'r24/fin/'
def rd(p):
    z=np.load(p); k='glance' if 'glance' in z.files else 'plain'; q=z[k]; return z['y'].astype(float),(q if q.ndim==3 else q[None]).mean(0),[str(t) for t in z['names']]
rk=lambda p:np.apply_along_axis(rankdata,0,p); sp=lambda a,b:float(np.mean([np.corrcoef(a[:,j],b[:,j])[0,1] for j in range(a.shape[1])]))
def auc(p,y):
    r=rk(p); n1=y.sum(0); n0=len(y)-n1
    with np.errstate(all='ignore'): return np.nanmean(((r*y).sum(0)-n1*(n1+1)/2)/(n1*n0))
S=[('CT-FM','k4, cut 4',F+'c_e4sw/unch',F+'c_restw/unch',F+'c_d1.5g1.5/own'),('CT-FM','k4, cut 5',R+'c_entry5/unch',F+'c_restw/unch',F+'c_d1.5g1.5/own'),('CT-FM','k2, cut 4',Q+'c_entry2/unch',Q+'c_rest2/unch',F+'c_d1.5g1.5/own'),
   ('Merlin','k2, cut 3.24',F+'m_m24sw/unch',F+'m_restw/unch',F+'m_15/own'),('Merlin','k2, cut 3',R+'m_entry3/unch',R+'m_rest3/unch',F+'m_15/own'),('Merlin','k4, cut 3.24',Q+'m_entry4/unch',Q+'m_rest4/unch',F+'m_15/own'),
   ('Sybil','k2, cut 3',P+'r17/syb/unch/entry',P+'r29/unch/rest',P+'syb/fin/sharp/own'),
   ('CT-FM','k4, cut 4, long',F+'c_e4swL/unch',F+'c_restwL/unch',F+'c_d1.5g1.5/own'),('Merlin','k2, cut 3.24, long',F+'m_m24swL/unch',F+'m_restwL/unch',F+'m_15/own')]
O=[]
for e,s,a,b,c in S:
    if not (os.path.exists(a+'_dev.npz') and os.path.exists(b+'_dev.npz')): print('not yet',e,s); continue
    y,pa,n=rd(a+'_dev.npz'); _,pb,n2=rd(b+'_dev.npz'); _,ps,n3=rd(c+'_dev.npz'); assert n==n2==n3
    pat=np.array(['_'.join(t.split('_')[:2]) for t in n]); u,iv=np.unique(pat,return_inverse=True); g=[np.where(iv==i)[0] for i in range(len(u))]; rng=np.random.default_rng(0)
    B=[]
    for _ in range(1000):
        i=np.concatenate([g[k] for k in rng.integers(0,len(u),len(u))]); B.append(auc(pa[i],y[i])-auc(pb[i],y[i]))
    o=dict(encoder=e,setting=s,agree=[sp(rk(pa),rk(ps)),sp(rk(pb),rk(ps))],auroc=[float(auc(pa,y)),float(auc(pb,y))],lo=float(np.percentile(B,2.5)),hi=float(np.percentile(B,97.5))); o['diff']=o['auroc'][0]-o['auroc'][1]
    print(e,s,{k:np.round(v,4).tolist() for k,v in o.items() if k not in ('encoder','setting')}); O.append(o)
json.dump(O,open(P+'r29/place.json','w'),indent=1)
