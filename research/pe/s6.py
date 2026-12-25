"""Differences between readings against random markets, and 1- and 125-day blocks. Needs s5.pkl."""
import pickle,numpy as np
from s5 import *
import s5
def two(a):
    i,L=a; g=np.random.default_rng(9000+i); m=n-1; st=g.integers(0,m,m//L+1); ix=(st[:,None]+np.arange(L)).ravel()[:m]%m
    return stats(nif[0]*np.exp(np.r_[0,np.cumsum(r[ix])]))
if __name__=="__main__":
    real,sims=pickle.load(open("s5.pkl","rb"))
    def P(f,S):
        o=f(real); x=np.array([f(s) for s in S],float); x=x[np.isfinite(x)]; return f"{o:+.3f} vs random {x.mean():+.3f} p={(1+(x>=o).sum())/(1+len(x)):.3f}"
    prs=[("PE 1y direct","PE engine-as-is"),("PE 5y spl","PE 1y direct"),("PE 5y spl","PE engine-as-is"),("PE 5y spl","Measured"),("Measured","PE engine-as-is"),("-PE","-price"),("-PE","Measured")]
    for a,b in prs:
        for st in ("holdrho","devrho","rhoFull60","rhoFull125","rhoFull250"): print(f"{a} − {b}  {st}: "+P(lambda s:s[a,st]-s[b,st],sims))
    with Pool(4) as p:
        for L in (1,125):
            S=p.map(two,[(i+L*1000,L) for i in range(160)],chunksize=5)
            for k in (("Measured","holdrho"),("Measured","rhoFull125"),("Measured","bandDev125"),("Measured","bandHold125"),("PE 5y spl","holdrho"),("PE 5y spl","rhoFull125"),("-PE","holdrho"),("-price","holdrho")): print("block",L,k,P(lambda s:s[k],S))
