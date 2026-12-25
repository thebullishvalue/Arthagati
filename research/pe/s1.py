"""Memory x rescaling x splice for a PE-only score, which part of the rescale costs what, and a walk-forward choice."""
from pc import *
S={}
for sp in (0,1):
    for hl in (252,504,756,1260,2520,BIG):
        c=cheap(sp,hl); S[sp,hl,"fixed"]=w(c)
        st=stages(.5*(2*c-1)); S[sp,hl,"engine"]=w(st["ou"])
c=cheap(0,252); st=stages(.5*(2*c-1)); r=.5*(2*c-1)
S["decomp","mean only",0]=w(r-st["m"]); S["decomp","spread only",0]=w(r/st["sd"]); S["decomp","mean+spread (z)",0]=w(st["z"]); S["decomp","z then OU mean",0]=w(st["z"]-st["mu"]); S["decomp","z then OU spread",0]=w(st["z"]/st["ts"])
meas=engine(raw,A.resolve_profile("measured",list(raw.columns))[0]).Mood_Score.to_numpy(); S["app","Measured",0]=w(meas); S["app","-PE raw",0]=w(-pe); S["app","-PE spliced",0]=w(-spl)
base=yearly(S[0,252,"engine"]); rows=[]
for k,s in S.items():
    y=yearly(s); d=y-base; d=d[np.isfinite(d)]
    rows.append(dict(k=str(k),dev=dev(s),hold=hold(s),yr=f"{(d>1e-9).sum()}/{len(d)}",t=d.mean()/(d.std(ddof=1)/len(d)**.5) if d.std()>0 else 0))
print("factor",fac,"HS",raw.DATE[HS]); print(pd.DataFrame(rows).round(3).to_string())
pickle.dump(S,open("S.pkl","wb"))
# walk forward
cand=[k for k in S if k[0] in (0,1)]
print("walk-forward: pick on past dev only; test next 504 rows")
for T in range(2010,2026,2):
    t=int(np.searchsorted(raw.DATE.values,np.datetime64(f"{T}-01-01"))); e=t-250
    cs=[k for k in cand if k[0]==0 or t>ib]; pk=max(cs,key=lambda k:sc(S[k],W0,e)[0]); q=lambda k:sc(S[k],t,min(t+504,n),nb=4)[0]
    print(T,pk,*(f"{q(k):+.3f}" for k in (pk,(0,252,"engine"),("app","Measured",0),("app","-PE raw",0))))
