"""Band order by threshold, against shifted labels (the null this study later rejects). Needs V.pkl."""
from pc import *
V=pickle.load(open("V.pkl","rb")); F={h:val._forward_returns(nif,h) for h in (20,60,125,250)}; warm=np.arange(n)<W0
def side(s,b): return np.where(s>=b,1,np.where(s<=-b,-1,0))
print("holdout days Bear/Neut/Bull and closed at +125; rows",n-HS)
def spr(s,b,a,z,h):
    q=side(s,b)[a:z]; f=F[h][a:z]; g=lambda j:f[(q==j)&np.isfinite(f)]
    return (g(1).mean()-g(-1).mean())*100 if min(len(g(1)),len(g(-1)))>=20 else np.nan
rng=np.random.default_rng(3)
def null(s,b,hs=(20,60,125),N=400):
    q=side(s,b)[HS:]; m=len(q)
    def st(q):
        t=0
        for h in hs:
            f=F[h][HS:]; x,y=f[(q==1)&np.isfinite(f)],f[(q==-1)&np.isfinite(f)]
            if min(len(x),len(y))<5: return np.nan
            t+=(x.mean()-y.mean())/np.nanstd(f)
        return t
    a=st(q); v=np.array([st(np.roll(q,rng.integers(125,m-125))) for _ in range(N)]); v=v[np.isfinite(v)]
    return a,((v>=a).sum()+1)/(len(v)+1)
for k,s in V.items():
    for b in (20,15,10):
        q=side(s,b)[HS:]
        a,p=null(s,b)
        print(f"{k:22s} b{b} days {(q==-1).sum():4d}/{(q==0).sum():4d}/{(q==1).sum():4d}  dev "+" ".join(f"{spr(s,b,W0,HS,h):+5.1f}" for h in F)+"  hold "+" ".join(f"{spr(s,b,HS,n,h):+5.1f}" for h in F)+f"  p {p:.3f}")
# year of bullish episodes in holdout
for k in ("PE 5y direct","PE 5y direct spliced"):
    q=side(V[k],20); print(k,"bull by year",{int(y):int(((yrs==y)&(q==1)).sum()) for y in range(2007,2027)},"\n   bear",{int(y):int(((yrs==y)&(q==-1)).sum()) for y in range(2007,2027)})
