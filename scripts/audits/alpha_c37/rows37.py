"""Section 5 of ALPHA_C37 by brute force on the real positions: no y file, no price, no return."""
import sys, numpy as np, pandas as pd, torch, pyarrow.parquet as pq, pyarrow.compute as pc, pyarrow as pa
torch.set_num_threads(1)
S="/home/shanhefu/QuantAgent/runtime/archives/audits/cycle33/hybrid_trial/first/store/"; P="/home/shanhefu/QuantAgent/runtime/data/gold/full_universe_r33/execution_panel.parquet"
ses=pd.DatetimeIndex(pd.read_parquet(S+"sessions.parquet")["session"]); sym=pd.Index(pd.read_parquet(S+"symbols.parquet")["symbol"]); n,T=len(sym),len(ses)
ex={h:np.load(S+f"exit{h}.npy",mmap_mode="r") for h in (5,20)}; U=np.load(S+"universe.npy",mmap_mode="r")
# 60: the 61st next row of the stock itself, never before the calendar's day; only where the 20-day label's row exists in the panel
t=pq.read_table(P,columns=["symbol","trade_date","gap_classification"],filters=[("trade_date",">=",pd.Timestamp("2016-01-04")),("trade_date","<=",pd.Timestamp("2025-08-29"))])
from quantagent.data.ashare.execution_panel import GAP_TRADED, GAP_NO_TRADE
t=t.filter(pc.is_in(t["gap_classification"],pa.array([GAP_TRADED,GAP_NO_TRADE])))
d=ses.get_indexer(t["trade_date"].to_pandas()); c=t["symbol"].combine_chunks().dictionary_encode(); s=sym.get_indexer(c.dictionary.to_pandas())[c.indices.to_numpy()]; del t
k=(s>=0)&(d>=0); s,d=s[k].astype(np.int32),d[k].astype(np.int32); o=np.lexsort((d,s)); s,d=s[o],d[o]
def own(h):
    out=np.full((n,T),T,np.int32); later=np.full(len(s),T,np.int32); same=np.zeros(len(s),bool); same[:-(h+1)]=s[h+1:]==s[:-(h+1)]; later[:-(h+1)]=np.where(same[:-(h+1)],d[h+1:],T)
    out[s,d]=np.where(later<T,np.maximum(later,d+h+1),T); return out
e20=own(20); a=np.asarray(ex[20]); has=a<T; print("my rule for 20 sessions against the stored exits:",int(has.sum()),"cells,",int((e20[has]!=a[has]).sum()),"differ"); del e20
e60=own(60); row=np.asarray(ex[5])<T; e60[~row]=T; ex[60]=e60
if len(sys.argv)>2: z=np.load(sys.argv[2],mmap_mode="r"); print("exit60 of the study against my rule:",int((np.asarray(z)!=e60).sum()),"cells differ of",e60.size); ex[60]=z
#          # the cells in which the first round has its labels
from quantagent.research import hybrid_model as M, hybrid_nets as N
from quantagent.research.alpha_steps import windows
W=windows(ses); drop=float(sys.argv[1]) if len(sys.argv)>1 else 0.0
class St(dict):
    windows=W
    def __getitem__(self,name):
        if name=="universe": return U
        h=int(name.strip("yexit")); x=ex[h]
        if name[0]=="e": return x
        y=np.random.default_rng(h).random(x.shape,dtype=np.float32); y[np.asarray(x)>=T]=np.nan
        if drop: y[np.random.default_rng(50+h).random(x.shape,dtype=np.float32)<drop]=np.nan       # a label can be missing though its exit is known
        return y
st=St(); bad=0
for year,w in W.items():
    Y=M.Year(st,year,[],None,"cpu"); days=np.arange(ses.searchsorted(pd.Timestamp("2016-01-04")),w.cutoff+1,5)
    first_test=np.flatnonzero(ses.year==year)[0]; E=np.stack([np.asarray(ex[h][:,days]) for h in (5,20,60)]); end=E.max(0)
    lab=(end<=w.cutoff)&np.asarray(U[:,days])
    if drop: lab&=np.isfinite(np.stack([st[f"y{h}"][:,days] for h in (5,20,60)])).all(0)
    m=np.flatnonzero(lab.any(0))[-1]+1; days,lab,end,E=days[:m],lab[:,:m],end[:,:m],E[:,:,:m]
    ok=np.array_equal(days,Y.days) and np.array_equal(lab,Y.target.isfinite().numpy())
    late=(E>(days+1+np.array([5,20,60])[:,None])[:,None]+20).any(0)
    size=[len(days)//10+(i<len(days)%10) for i in range(10)]; edge=np.r_[0,np.cumsum(size)]
    R={"small":M.rows_of(Y.target,Y.days,Y.exits,N.SMALL_BLOCKS),"gru":M.rows_of(Y.target,Y.days,Y.exits,N.GRU_BLOCKS)}
    out=[]
    for what,r in R.items():
        for i,b in enumerate(r.blocks):
            sig=np.arange(edge[b-1],edge[b]); chk=np.zeros_like(lab); chk[:,sig]=lab[:,sig]&~late[:,sig]
            cov=np.zeros(T+2,np.int64); q,j=np.nonzero(chk); np.add.at(cov,days[j]+1,1); np.add.at(cov,end[q,j]+1,-1); held=np.cumsum(cov)>0; cum=np.r_[0,np.cumsum(held)]
            touch=cum[end+1]-cum[np.broadcast_to(days+1,end.shape)]>0
            far=(days<=days[sig[0]]-60)|(days>=days[sig[-1]]+60)
            fit=lab&far&~touch
            g=[np.zeros_like(lab) for _ in range(2)]
            for z,own_ in zip(g,r.sets[i]): z[r.stock[own_],r.signal[own_]]=True
            same=np.array_equal(g[0],fit) and np.array_equal(g[1],chk)
            F,C=g; assert end[F].max()<=w.cutoff and end[C].max()<=w.cutoff and not touch[F].any() and not (F&C).any() and far[F.any(0)].all() and set(np.flatnonzero(C.any(0)))<=set(sig)
            bad+=not same; 
            if what=="small": out.append((b,int(F.sum()),int(C.sum()),int((lab&~F&~C).sum())))
            else: assert torch.equal(r.sets[i][0],R["small"].sets[b-1][0]) and torch.equal(r.sets[i][1],R["small"].sets[b-1][1])
    print(year,"cutoff",ses[w.cutoff].date(),"test from",ses[first_test].date(),"gap",first_test-w.cutoff,"signals",len(days),ses[days[0]].date(),ses[days[-1]].date(),"window same",ok,"fit/check/cleared",out,flush=True); bad+=not ok
print("members that differ from the text:",bad,"dropped labels",drop)
