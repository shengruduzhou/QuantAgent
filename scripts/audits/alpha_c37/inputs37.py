"""Every input of groups 甲 to 丁, the flags and the states that the learners are handed, held against the stored cell of the same stock and date; no label, no price. Argument: folder `inputs`."""
import sys, json, numpy as np, pandas as pd, torch
from pathlib import Path
from quantagent.research import hybrid_model as M, hybrid_inputs as I
from quantagent.research.alpha_steps import windows
torch.set_num_threads(1); D=Path(sys.argv[1]); S="/home/shanhefu/QuantAgent/runtime/archives/audits/cycle33/hybrid_trial/first/store/"
ses=pd.DatetimeIndex(pd.read_parquet(S+"sessions.parquet")["session"]); sym=pd.Index(pd.read_parquet(S+"symbols.parquet")["symbol"]); U=np.load(S+"universe.npy",mmap_mode="r"); T=len(ses)
e={h:np.load(S+f"exit{h}.npy",mmap_mode="r") for h in (5,20)}; e[60]=np.load(D.parent/"store/exit60.npy",mmap_mode="r"); W=windows(ses)
class St:
    sessions, symbols, windows = ses, sym, W
    def __getitem__(s,name):
        if name=="universe": return U
        h=int(name.strip("yexit")); return e[h] if name[0]=="e" else np.where(np.asarray(e[h])<T,np.float32(.5),np.float32(np.nan)) + np.arange(len(sym),dtype=np.float32)[:,None]
st=St(); cols=[c["name"] for c in json.loads((D/"columns.json").read_text())["columns"]]; files={y:np.load(D/f"hybrid_{y}.npy",mmap_mode="r") for y in range(2016,2026)}
states=np.load(D/"states.npy"); base=int(np.flatnonzero(ses>=pd.Timestamp("2016-01-04"))[0]); calls=[]
def nothing(store,first,last,every,texts,device): d=np.arange(first,last+1,every); calls.append(d); return torch.zeros((1,len(sym),len(d)))
M.own_features=nothing; print("columns",len(cols),"states",states.shape,flush=True); bad=seen=0
for year in W:
    for a in range(0,len(cols),40):
        inp=I.Inputs(D,st); part=cols[a:a+40]; inp.place={k:inp.place[k] for k in part}; assert set(part)==set(inp.place)
        y=M.Year(st,year,[],inp,"cpu")
        for what,days in (("train",y.days),("test",y.test_days)):
            calls.clear(); x=getattr(y,what).numpy(); assert np.array_equal(calls[0],days) and len(x)==1+len(part)+len(states)
            for n,name in enumerate(part):
                want=np.empty(x.shape[1:],np.float32)
                for yy in np.unique(ses.year[days]):
                    at=ses.year[days]==yy; first=np.flatnonzero((ses.year==yy)&(ses>=pd.Timestamp("2016-01-04")))[0]; v=np.asarray(files[yy][cols.index(name)][:,days[at]-first]); want[:,at]=np.where(v==I.MISSING,0,v)/np.float32(I.SCALE)
                bad+=int((want!=x[1+n]).sum()); seen+=want.size
            if a==0:
                u=np.asarray(U[:,days])
                for n in range(len(states)): z=np.where(u,states[n][days-base],0).astype(np.float32); bad+=int((z!=x[1+len(part)+n]).sum()); seen+=z.size
            del x; y.__dict__.pop(what)
    print(year,len(y.days),"training signals,",len(y.test_days),"scored sessions: cells so far",seen,"differ",bad,flush=True)
