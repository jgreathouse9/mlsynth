"""Bound of the Lagrangian whose blocks are pairs of markets, with prices on single groups only (no library change).

Block (i, j) chooses the group covering market i and the group covering market j: one group, or a compatible pair. Its
hull, projected on the group variables x, is the set where the weights at i can be transported onto the weights at j along
compatible choices. When they cannot, a minimum cut gives a set A of groups at i and a set B at j, every two of them in
conflict, with x(A) + x(B) > 1. Groups in A share i, groups in B share j, so the row x(A) + x(B) <= 1 is a clique
inequality of the conflict graph, and the bound is at most that of all clique inequalities. Rows are separated by one
maximum flow per pair of markets, lifted to maximal cliques, and added until every block is satisfied.
Conflict: sharing a market (mode share), or also a disjoint pair whose reduced costs pass the root gap (mode gap).
Panel as rlt_lag.py: make_seasonal_sales_panel, seed 0, Q = 2, first 42 of 60 periods. Single-threaded.
python -u market_pair_blocks.py <worktree> <markets> <share|gap> <seconds>"""
import os,sys,time
for v in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMBA_NUM_THREADS"): os.environ[v]="1"
W=sys.argv[1]; sys.path.insert(0,W)
import warnings; warnings.filterwarnings("ignore")
import numpy as np,highspy
from fractions import Fraction
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
import mlsynth; assert mlsynth.__file__.startswith(W)
from mlsynth.utils.pangeo_helpers import columns, make_seasonal_sales_panel, prepare_pangeo_inputs
n,mode,LIM=int(sys.argv[2]),sys.argv[3],float(sys.argv[4]); Q=2; t0=time.time()
def log(*a): print(f"{time.time()-t0:7.1f}s",*a,flush=True)
inp=prepare_pangeo_inputs(df=make_seasonal_sales_panel(units_per_arm=n,arms=("A",),T=60,seed=0),outcome="sales",arm="arm",unitid="unit",time="time")
idx=np.asarray(inp.arm_units["A"]); Y=inp.Y[:,:42]
recs,d=columns.solve_exact(idx,Y,Q); pool=columns.score_columns(idx,Y,Q); z=float(d["objective_value"])
log("solve_exact",d.get("status"),"z",z)
pool=columns.score_columns(idx,Y,Q); k=columns.min_groups(n,Q,1); root=columns.root_lp(pool,k); L=float(root.bound)
keep=np.flatnonzero(root.reduced_costs<=columns._up(Fraction(z)*(1+Fraction(1,10**9))-Fraction(root.bound)))
rc=np.asarray(root.reduced_costs,float)[keep]; c=np.asarray(pool.cost,float)[keep]; C=keep.size
inc=columns._incidence(pool.members[keep],n).astype(bool)
conf=(inc.astype(np.int32)@inc.T.astype(np.int32))>0
if mode=="gap": conf|=(rc[:,None]+rc[None,:])>z*(1+1e-9)-L
np.fill_diagonal(conf,False)
log(f"L {L:.6f} gap {100*(z/L-1):.2f}% groups {C}")
h=highspy.Highs(); h.setOptionValue("output_flag",False); h.setOptionValue("threads",1); inf=highspy.kHighsInf
for j in range(C): h.addCol(float(c[j]),0.,inf,0,[],[])
for i in range(n):
    s=np.flatnonzero(inc[:,i]); h.addRow(1.,1.,s.size,s.astype(np.int32),np.ones(s.size))
h.addRow(float(k),inf,C,np.arange(C,dtype=np.int32),np.ones(C)); M=inc
seen=set(); SC=10**8; r=0; done=False
while time.time()-t0<LIM:
    h.run(); x=np.array(h.getSolution().col_value); v=h.getInfo().objective_function_value
    if r%5==0: log(f"round {r} rows {len(seen)} value {v:.6f} closes {100*(v-L)/(z-L):.1f}% support {(x>1e-9).sum()}")
    S=np.flatnonzero(x>1e-9); new=0
    for i in range(n):
        for j in range(i+1,n):
            A=S[M[S,i]]; B=S[M[S,j]]; a,b=len(A),len(B); ok=~conf[np.ix_(A,B)]
            G=np.zeros((a+b+2,)*2,np.int64); G[0,1:a+1]=np.round(x[A]*SC); G[a+1:a+b+1,-1]=np.round(x[B]*SC); G[1:a+1,a+1:a+b+1]=np.where(ok,4*SC,0)
            g=csr_matrix(G.astype(np.int32)); f=maximum_flow(g,0,a+b+1)
            if f.flow_value>=SC*(1-1e-6): continue
            res=csr_matrix((g-f.flow).maximum(0)); res.eliminate_zeros(); R=set(breadth_first_order(res,0,return_predecessors=False).tolist())
            K=[A[t] for t in range(a) if t+1 in R]+[B[t] for t in range(b) if t+a+1 not in R]; K=sorted(set(map(int,K)))
            if x[K].sum()<=1+1e-6: continue
            assert conf[np.ix_(K,K)].sum()==len(K)*(len(K)-1),"not a clique"
            if tuple(K) in seen: continue
            for g_ in np.argsort(rc,kind="stable"):          # lift to a maximal clique (at least as strong)
                if g_ not in K and conf[g_,K].all(): K.append(int(g_))
            K=tuple(sorted(K))
            if K in seen: continue
            seen.add(K); new+=1; h.addRow(-inf,1.,len(K),np.array(K,np.int32),np.ones(len(K)))
    r+=1
    if not new: done=True; break
log("CONVERGED" if done else "TIME LIMIT",mode,f"n {n} rounds {r} rows {len(seen)} value {v:.6f} closes {100*(v-L)/(z-L):.2f}% of gap; z {z:.6f}")
