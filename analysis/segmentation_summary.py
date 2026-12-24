# Dice of all reads of the segmentation network with paired bootstrap over the scans: first run (r32), longer rivals (r34), full-resolution output (r35, r36, r39), models trained with masks (r38) -> seg2.json
import numpy as np, json, warnings, os; warnings.simplefilter('ignore')
W = os.path.join(os.environ.get('NE_WORK', 'work'), '')  # run folder; the names below it are those of our runs
P=W
def cat(L,pre=''):
    z=[np.load(P+f) for f in L]; n=[str(t) for q in z for t in q['names']]; k=[a for a in z[0].files if a!='names']; return n,{pre+a:np.concatenate([q[a] for q in z]) for a in k}
def join(L):
    order=None; out={}
    for f,pre in L:
        if not all(os.path.exists(P+t) for t in f): print('missing',f); continue
        n,q=cat(f,pre); order=order or n; ix=[n.index(t) for t in order]; out.update({k:v[ix] for k,v in q.items()})
    return out
val=join([(['r26/val_reads.npz'],''),(['r26/val_entry.npz'],''),(['r26/val_two_0.npz','r26/val_two_1.npz'],''),(['r28/val_rest.npz'],''),(['r28/val_alone.npz'],''),(['r34/up_val_0.npz','r34/up_val_1.npz'],''),(['r34/val_restL.npz'],''),(['r34/val_aloneL.npz'],''),(['r35/val_e4f.npz'],''),(['r35/val_e2f.npz'],''),(['r39/val_rest4f.npz'],''),(['r39/val_rest2f.npz'],''),(['r47/val_enl4m.npz'],''),(['r45/val_rest4fL.npz'],''),(['r47/val_enl4i.npz'],''),(['r38/ts6_val.npz'],'ts6_'),(['r38/ts3_val.npz'],'ts3_')])
test=join([(['r32/test_%d.npz'%i for i in (0,1,2)],''),(['r39/test_reads_0.npz','r39/test_reads_1.npz'],''),(['r39/test_rest4f.npz'],''),(['r39/test_rest2f.npz'],''),(['r39/test_long_0.npz'],''),(['r39/test_e2f_0.npz','r39/test_e2f_1.npz'],''),(['r47/test_enl4m.npz'],''),(['r45/test_rest4fL.npz'],''),(['r47/test_enl4i.npz'],''),(['r38/ts6_test.npz'],'ts6_'),(['r38/ts3_test.npz'],'ts3_')])
O={}
PAIR=[('entry',k) for k in ('up:4:4:2','own:2:0','own:2:1','own:4:0','rest','alone','restL','aloneL','ts6_pool','e4f')]+[('sharp:2','entry'),('rest','up:4:4:2'),('rest','alone'),('restL','aloneL'),('restL','rest'),('aloneL','alone')]
PAIR+=[('e4f',k) for k in ('enl4m','enl4i','up:4:4:0','rest4f','rest4fL','own:2:0','ts6_pool','entry')]+[('e2f',k) for k in ('up:2:2:0','rest2f','own:2:0','ts3_pool')]+[('sharp:0','e4f'),('sharp:0','e2f'),('enl4m','up:4:4:0'),('enl4m','rest4f'),('enl4m','rest4fL'),('rest4fL','rest4f'),('rest4fL','up:4:4:0'),('enl4m','enl4i'),('sharp:0','enl4m')]
for s,Z in (('val',val),('test',test)):
    Z={k:np.where(v<0,np.nan,v)[:,1:] for k,v in Z.items()}; n=len(next(iter(Z.values()))); rng=np.random.default_rng(0); B=[rng.integers(0,n,n) for _ in range(10000 if s=='test' else 2000)]
    m=lambda v,i:float(np.nanmean(np.nanmean(v[i],0))); M={k:m(v,np.arange(n)) for k,v in Z.items()}; use={k for p in PAIR for k in p if k in Z}; C={k:np.array([m(Z[k],b) for b in B]) for k in use}
    O[s]={'n':n,'mean':M,'cmp':{a+'|'+b:[M[a]-M[b],*np.percentile(C[a]-C[b],[2.5,97.5]).tolist()] for a,b in PAIR if a in Z and b in Z},'classes':int(np.isfinite(np.nanmean(next(iter(Z.values())),0)).sum())}
    print(s,n,O[s]['classes'],{k:round(v,4) for k,v in M.items()}); [print('  ',k,'%+.4f [%+.4f, %+.4f]'%tuple(v)) for k,v in O[s]['cmp'].items()]
f=lambda q:{k:float(np.nanmean(np.nanmean(np.where(v<0,np.nan,v)[:,1:],0))) for k,v in q.items()}
O['agree']=f(cat(['r32/agree_%d.npz'%i for i in (0,1)])[1])
if os.path.exists(P+'r39/agree_long.npz'): O['agree'].update({k:v for k,v in f(cat(['r39/agree_long.npz'])[1]).items() if k!='sharp:2'})
O['agree_full']={}
for K in (4,2):
    if os.path.exists(P+'r39/agree%d.npz'%K): O['agree_full'].update(f(cat(['r39/agree%d.npz'%K])[1]))

for K in 'mi':
    O['agree_full'].update(f(cat(['r47/agree_%s.npz'%K])[1]))
if os.path.exists(P+'r45/agree_rest4fL.npz'): O['agree_full'].update({k:v for k,v in f(cat(['r45/agree_rest4fL.npz'])[1]).items() if k!='sharp:0'})
print({k:{a:round(b,4) for a,b in O[k].items()} for k in ('agree','agree_full') if k in O}); json.dump(O,open(P+'r39/seg2.json','w'),indent=1)
