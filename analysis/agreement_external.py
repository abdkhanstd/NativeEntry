# agreement with the sharp read on external scans (no labels) against AUROC with existing heads on the same scans
import numpy as np, json, os, sys
from scipy.stats import rankdata, spearmanr
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from lat.external_new import names_of, truth
from lat.data import LABELS
from lat.external_eval import wauc
W = os.path.join(os.environ.get('NE_WORK', 'work'), '')  # run folder; the names below it are those of our runs
P=W; X=W + 'ext/'
R=lambda p:np.apply_along_axis(rankdata,0,p)
sp=lambda a,b:float(np.mean([np.corrcoef(a[:,j],b[:,j])[0,1] for j in range(a.shape[1])]))
O={}
for s in ('basel','val1','val2'):
    z=dict(np.load(P+'r21/all_%s.npz'%s)); q=np.load(P+'r22/all_%s.npz'%s)
    assert (z['names']==q['names']).all(); z.update({k:q[k] for k in q.files})
    n=[str(t) for t in z['names']]; FS,Y=truth(X+s+'/labels.csv',n); J=[LABELS.index(f) for f in FS]; w=np.ones((1,len(n)))
    A=lambda k:float(np.mean([wauc(Y[:,i],h[:,j],w)[0] for h in z[k] for i,j in enumerate(J)]))
    for e,ref in (('c_','c_d1.5g1.5@glance'),('m_','m_15@glance')):
        r=R(z[ref].mean(0)); D={}
        for k in z:
            if k.startswith(e) and k.endswith('/unch@glance'): D[k[:-12]]=(sp(R(z[k].mean(0)),r),A(k))
        a=np.array(list(D.values())); c=t=0
        for i in range(len(a)):
            for j in range(i):
                d=a[i]-a[j]
                if abs(d[1])>=0.003: t+=1; c+=d[0]*d[1]>0
        E,B=('c_e4s_0','c_restw') if e=='c_' else ('m_m24s_0','m_restw')
        O[s+'/'+e]={'reads':D,'rho':float(spearmanr(a).statistic),'right':int(c),'pairs':int(t),'choice':E if D[E][0]>D[B][0] else B,'auc_diff':D[E][1]-D[B][1],'agree':[D[E][0],D[B][0]]}
        o=O[s+'/'+e]; print(s,e,len(D),'reads rho %.3f right %d/%d choice %s agree %.4f %.4f AUROC entry-rest %+.4f'%(o['rho'],c,t,o['choice'],*o['agree'],o['auc_diff']))
json.dump(O,open(P+'r29/agree_ext.json','w'),indent=1)
