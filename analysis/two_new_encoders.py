# Models Genesis and SuPreM: NativeEntry, rivals and the sharp read, existing and new heads (plain, five seeds), test and development scans, patient bootstrap (1,000); shares of 300 random subsets with the same choice
import os
import numpy as np, json
from scipy.stats import rankdata
W = os.path.join(os.environ.get('NE_WORK', 'work'), '')  # run folder; the names below it are those of our runs
P=W + 'r37/'; O={}
def rd(f): z=np.load(f); return z['plain'],z['y'].astype(float),[str(n) for n in z['names']]
def ranks(p): return np.stack([np.apply_along_axis(rankdata,0,h) for h in p])
def auc(p,y,w):
    v=[]
    for j in range(y.shape[1]):
        o=np.argsort(p[:,j],kind='stable'); l,ww,q=y[o,j],w[o],p[o,j]; c=np.cumsum(ww*(1-l)); _,i,k=np.unique(q,return_index=True,return_inverse=True); e=np.append(i[1:],len(q))-1
        lo=np.where(i>0,c[i-1],0); n1=(ww*l).sum(); v.append(((ww*l)*(lo[k]+c[e][k])/2).sum()/(n1*c[-1]) if n1>0 else np.nan)
    return float(np.nanmean(v))
for n in ('genesis','suprem'):
    O[n]={}
    for t in ('test','dev'):
        S={'sharp':rd(f'{P}fin/{n}_sharp/own_dev.npz' if t=='dev' else W + f'r43/{n}/sharp_test.npz')}
        for r in ('entry','rest','alone'): S[r+'/old']=rd(f'{P}unch/{n}/{r}_{t}.npz'); S[r+'/new']=rd(f'{P}fin/{n}_{r}/own_{t}.npz')
        y,names=S['sharp'][1:]; assert all(v[2]==names for v in S.values())
        g=np.unique(['_'.join(q.split('_')[:2]) for q in names],return_inverse=True)[1]; m=g.max()+1; rng=np.random.default_rng(1)
        A={k:np.mean([auc(h,y,np.ones(len(y))) for h in v[0]]) for k,v in S.items()}; B={k:[] for k in S}
        for _ in range(1000):
            w=np.bincount(rng.integers(0,m,m),minlength=m)[g].astype(float)
            for k,v in S.items(): B[k].append(np.mean([auc(h,y,w) for h in v[0]]))
        C=[('entry/old','sharp'),('rest/old','sharp'),('alone/old','sharp'),('entry/new','sharp'),('rest/new','sharp'),('alone/new','sharp'),('entry/old','rest/old'),('entry/old','alone/old'),('entry/new','rest/new'),('entry/new','alone/new')]
        O[n][t]={'auroc':{k:float(v) for k,v in A.items()},'cmp':{a+' - '+b:[float(A[a]-A[b]),*np.percentile(np.array(B[a])-np.array(B[b]),[2.5,97.5]).tolist()] for a,b in C}}
        print(n,t,{k:round(v,4) for k,v in A.items()}); [print('   ',k,'%+.4f [%+.4f, %+.4f]'%tuple(v)) for k,v in O[n][t]['cmp'].items()]
    rk=lambda p:np.apply_along_axis(rankdata,0,p); sp=lambda a,b:np.mean([np.corrcoef(a[:,j],b[:,j])[0,1] for j in range(a.shape[1])])
    s=rd(f'{P}fin/{n}_sharp/own_dev.npz')[0].mean(0); D={r:rd(f'{P}unch/{n}/{r}_dev.npz')[0].mean(0) for r in ('entry','rest','alone')}; rng=np.random.default_rng(0); Z=0
    for _ in range(300):
        i=rng.choice(len(s),100,replace=False); a=[sp(rk(D[r][i]),rk(s[i])) for r in ('entry','rest','alone')]; Z+=int(np.argmax(a)==0)
    O[n]['same choice with 100 scans']=Z/300; print(n,'same choice with 100 scans',Z/300)
json.dump(O,open(P+'ne2.json','w'),indent=1)
