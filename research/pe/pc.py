"""Shared by every script here: the sheet, spliced PE, the engine's Layer 4 by stage, and dev/holdout scoring over re-cuts."""
import sys,os,pickle
from harness import *
import validation as val, precedent as prec, config as C
from scipy.stats import norm
raw=load(); n=len(raw); W0=252; HS=n-int(round(n*.25)); nif=raw.NIFTY.to_numpy(float); pe=raw.NIFTY50_PE.to_numpy(float)
ib=int(raw.index[raw.DATE==pd.Timestamp("2021-03-31")][0]); fac=(pe[ib]/pe[ib-1])/(nif[ib]/nif[ib-1]); spl=pe.copy(); spl[:ib]*=fac
H=(20,60,125); BIG=10**7
_p={}
def pct(sp,hl):
    if (sp,hl) not in _p: _p[sp,hl]=A.adaptive_percentile(spl if sp else pe,half_life=hl)
    return _p[sp,hl]
def cheap(sp,hl): return 1-pct(sp,hl)          # 0 dear .. 1 cheap
def stages(r):
    """engine L4, by stage"""
    N=len(r); c=np.arange(1,N+1); cs=np.cumsum(r); m=cs/c
    v=(np.cumsum(r**2)-cs**2/c)/np.maximum(c-1,1); sd=np.maximum(np.sqrt(np.maximum(v,0)),1e-6); sd[0]=1
    z=(r-m)/sd; x,y=z[:-1],z[1:]; k=np.arange(1,N)
    sx,sy=np.cumsum(x),np.cumsum(y); vx=np.cumsum(x*x)-sx**2/k; cv=np.cumsum(x*y)-sx*sy/k
    bh=cv/np.where(vx<1e-12,1e-12,vx); b=np.clip(bh+(1+3*bh)/k,1e-6,1-1e-6); a=sy/k-b*sx/k
    t=np.clip(-np.log(b),1e-4,10); mu=np.zeros(N); th=np.full(N,.05); sg=np.ones(N)
    ve=np.cumsum((y-a-b*x)**2)/k; s2=2*t*ve/np.maximum(1-b*b,1e-12); ok=k>=50
    mu[1:][ok]=(a/(1-b))[ok]; th[1:][ok]=t[ok]; sg[1:][ok]=np.sqrt(np.maximum(s2,1e-12))[ok]
    ts=np.maximum(sg/np.sqrt(2*np.maximum(th,1e-4)),1e-6)
    return dict(m=m,sd=sd,mu=mu,ts=ts,z=z,ou=(z-mu)/ts*30)
def w(s): s=np.asarray(s,float).copy(); s[:W0]=np.nan; return s
def sc(s,a,b,hs=H,nb=6): return val.score_window(s,nif,slice(a,b),hs,nb)
dparts=[(W0+o,nb) for o in range(0,200,50) for nb in (4,6,8)]; hparts=[(HS+o,nb) for o in range(0,125,40) for nb in (4,6,8)]
def dev(s): return np.mean([sc(s,a,HS,nb=k)[0] for a,k in dparts])
def hold(s): return np.mean([sc(s,a,n,nb=k)[0] for a,k in hparts])
yrs=raw.DATE.dt.year.to_numpy(); F60=val._forward_returns(nif,60)
def yearly(s): return np.array([val._rho(s[max(np.where(yrs==y)[0][0],W0):np.where(yrs==y)[0][-1]+1],F60[max(np.where(yrs==y)[0][0],W0):np.where(yrs==y)[0][-1]+1]) for y in range(2007,2027)])
