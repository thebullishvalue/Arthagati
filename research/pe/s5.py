"""Every reading on random markets: python s5.py 400 (about 90 s on 4 cores). Writes s5.pkl."""
import os; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ["OMP_NUM_THREADS"]="1"
from pc import *
import io,contextlib,time
from multiprocessing import Pool
A.rolling_hurst=lambda x,**k:np.full(len(x),.5); A.rolling_entropy=lambda x,**k:np.full(len(x),.9)
PR=A.resolve_profile("measured",list(raw.columns))[0]; er=nif/pe; es=nif/spl; r=np.diff(np.log(nif)); rb=r-0
def pro(c,k=30): return np.clip(k*norm.ppf(np.clip(c,.001,.999)),-100,100)
def spread(s,F,a,z,cut):
    # top minus bottom, bands ±20 (cut=None) or by terciles of the score in window
    x=s[a:z]; f=F[a:z]; ok=np.isfinite(f)
    lo,hi=(-20,20) if cut is None else np.quantile(x[ok],[1/3,2/3])
    u,d=f[ok&(x>=hi)],f[ok&(x<=lo)]
    return (u.mean()-d.mean())*100 if min(len(u),len(d))>=20 else np.nan
def stats(p,full=True):
    P=p/er; PS=p/es; o={}
    sig={"-price":-p,"-PE":-PS,"PE engine-as-is":None}
    c1=1-A.adaptive_percentile(P,half_life=252); sig["PE engine-as-is"]=stages(.5*(2*c1-1))["ou"]
    sig["PE 1y direct"]=pro(c1)
    for hl,nm in ((504,"PE 2y spl"),(1260,"PE 5y spl")): sig[nm]=pro(1-A.adaptive_percentile(PS,half_life=hl))
    d=raw.copy(); d["NIFTY"]=p; d["NIFTY50_PE"]=P; d["NIFTY50_EY"]=100/P
    with contextlib.redirect_stdout(io.StringIO()): sig["Measured"]=A._calculate_historical_mood_impl(d,PR).Mood_Score.to_numpy()
    F={h:val._forward_returns(p,h) for h in (60,125,250)}
    for k,s in sig.items():
        s=w(s); o[k,"holdrho"]=val.score_window(s,p,slice(HS,n),H,6)[0]; o[k,"devrho"]=val.score_window(s,p,slice(W0,HS),H,6)[0]
        for h in F:
            o[k,f"rhoFull{h}"]=val._rho(s[W0:],F[h][W0:]); o[k,f"terc{h}"]=spread(s,F[h],W0,n,1)
            if k[0]!="-": o[k,f"bandDev{h}"]=spread(s,F[h],W0,HS,None); o[k,f"bandHold{h}"]=spread(s,F[h],HS,n,None)
    return o
def one(i):
    g=np.random.default_rng(1000+i); L=20; m=n-1       # 20-day blocks: keeps volatility clustering, no valuation link
    st=g.integers(0,m,m//L+1); ix=(st[:,None]+np.arange(L)).ravel()[:m]%m
    return stats(nif[0]*np.exp(np.r_[0,np.cumsum(r[ix])]))
if __name__=="__main__":
    t=time.time(); real=stats(nif); print("one",time.time()-t,flush=True)
    N=int(sys.argv[1]); 
    with Pool(4) as p: sims=p.map(one,range(N),chunksize=5)
    pickle.dump((real,sims),open("s5.pkl","wb")); print(time.time()-t)
