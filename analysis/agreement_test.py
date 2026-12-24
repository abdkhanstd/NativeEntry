# agreement on the development scans (no labels) against AUROC on the development, test and confirmation scans, existing heads
import numpy as np, glob, os, json
from scipy.stats import rankdata, spearmanr
W = os.path.join(os.environ.get('NE_WORK', 'work'), '')  # run folder; the names below it are those of our runs
P=W; F=P+'fold/final/'
def rd(p):
    z=np.load(p); k='glance' if 'glance' in z.files else 'plain'; q=z[k]; return z['y'].astype(float),(q if q.ndim==3 else q[None]),[str(t) for t in z['names']]
R=lambda p:np.apply_along_axis(rankdata,0,p)
sp=lambda a,b:float(np.mean([np.corrcoef(a[:,j],b[:,j])[0,1] for j in range(a.shape[1])]))
def auc(p,y):
    r=R(p); n1=y.sum(0); n0=len(y)-n1; return float(np.nanmean(((r*y).sum(0)-n1*(n1+1)/2)/(n1*n0)))
A=lambda f:(lambda y,p,n:float(np.mean([auc(h,y) for h in p])))(*rd(f))
G={'CT-FM':(F+'c_d1.5g1.5/own_dev.npz',[(os.path.basename(os.path.dirname(f)),f) for f in glob.glob(F+'c_*/unch_dev.npz')]),
   'Merlin':(F+'m_15/own_dev.npz',[(os.path.basename(os.path.dirname(f)),f) for f in glob.glob(F+'m_*/unch_dev.npz')]),
   'Sybil':(P+'syb/fin/sharp/own_dev.npz',[(k,P+f) for k,f in (('crop0','syb/unch/e0_dev.npz'),('crop1','syb/unch/e1_dev.npz'),('crop2','syb/unch/e2_dev.npz'),('entry','r17/syb/unch/entry_dev.npz'),('rest','r29/unch/rest_dev.npz'),('alone_crop','syb/unch/stu_dev.npz'),('alone','r17/syb/unch/alone_dev.npz'),('two','syb/unch/two_dev.npz'),('enlarged','syb/unch/coarse_enl_dev.npz'),('own_grid','syb/unch/coarse_own_dev.npz'),('full','syb/unch/full_dev.npz'))])}
O={}; rng=np.random.default_rng(0)
for g,(s,L) in G.items():
    _,ps,n=rd(s); ps=ps.mean(0); O[g]={}; D={}
    for k,f in L:
        _,p,m=rd(f)
        if m!=n: continue
        D[k]=p.mean(0); o={'agree':sp(R(D[k]),R(ps)),'dev':A(f)}
        for t in ('test','confirm'):
            if os.path.exists(f.replace('_dev.npz','_%s.npz'%t)): o[t]=A(f.replace('_dev.npz','_%s.npz'%t))
        O[g][k]=o
    for t in ('dev','test','confirm'):
        q=[(v['agree'],v[t]) for v in O[g].values() if t in v]
        if len(q)<5: continue
        a=np.array(q); w=c=0
        for i in range(len(a)):
            for j in range(i):
                d=a[i]-a[j]
                if abs(d[1])>=0.003: w+=1; c+=d[0]*d[1]>0
        print(g,t,len(q),'reads, rank correlation %.3f, right order %d of %d'%(spearmanr(a).statistic,c,w))
    for e,r in {'CT-FM':(('c_e4s_0','c_restw'),('c_e4s_1','c_restw'),('c_e4s_2','c_restw'),('c_e4sw','c_restw')),'Merlin':(('m_m24s_0','m_restw'),('m_m24s_1','m_restw'),('m_m24s_2','m_restw'),('m_m24sw','m_restw')),'Sybil':(('entry','rest'),('crop0','rest'))}[g]:
        a,b=O[g][e],O[g][r]; ch=e if a['agree']>b['agree'] else r
        S={}
        for N in (25,50,100,200,400):
            z=0
            for _ in range(300):
                i=rng.choice(len(n),N,replace=False); z+=(sp(R(D[e][i]),R(ps[i]))>sp(R(D[r][i]),R(ps[i])))==(a['agree']>b['agree'])
            S[N]=round(z/300,2)
        print('  %s against %s: agreement %.4f %.4f choice %s | '%(e,r,a['agree'],b['agree'],ch)+' '.join('%s %.4f %.4f %+.4f'%(t,a[t],b[t],a[t]-b[t]) for t in ('dev','test','confirm') if t in a and t in b),'| same choice with N scans',S)
json.dump(O,open(P+'r29/agreement.json','w'),indent=1)
