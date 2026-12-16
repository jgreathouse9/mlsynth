import numpy as np, itertools
from pack import minpack
rng=np.random.default_rng(1)
for trial in range(200):
    n=int(rng.integers(4,11)); NF=int(rng.integers(1,25))
    gs=[]
    for _ in range(NF):
        s=int(rng.integers(2,5)); s=min(s,n)
        gs.append(tuple(sorted(rng.choice(n,s,replace=False))))
    w=rng.normal(size=NF)
    gm=np.array([sum(1<<i for i in g) for g in gs],np.uint64); sz=np.array([len(g) for g in gs],float)
    v,nodes,sel=minpack(gm,w,sz,n,10**7)
    best=0.0
    for r in range(1,NF+1):
        for c in itertools.combinations(range(NF),r):
            m=0;ok=True
            for g in c:
                if m & int(gm[g]): ok=False;break
                m|=int(gm[g])
            if ok: best=min(best,sum(w[g] for g in c))
        if r>6: break
    assert abs(v-best)<1e-9 or (v<best+1e-9 and r>6), (trial,v,best)
print('ok')
from pack2 import minpack2
rng=np.random.default_rng(2)
for trial in range(300):
    n=int(rng.integers(4,11)); NF=int(rng.integers(1,25))
    gs=[tuple(sorted(rng.choice(n,min(int(rng.integers(2,5)),n),replace=False))) for _ in range(NF)]
    w=np.round(rng.normal(size=NF)*64)/64
    gm=np.array([sum(1<<i for i in g) for g in gs],np.uint64); sz=np.array([len(g) for g in gs],float)
    u=np.zeros(n)
    for g in range(NF):
        if w[g]<0:
            for i in gs[g]: u[i]=max(u[i],-w[g]/len(gs[g]))
    v,nodes,sel=minpack2(gm,w,sz,u,n,1e-12,10**7)
    v1,_,_=minpack(gm,w,sz,n,10**7)
    assert abs(v-v1)<1e-12,(v,v1)
    chosen=[g for g in sel if g>=0]; assert abs(sum(w[g] for g in chosen)-v)<1e-12
print('ok2')
