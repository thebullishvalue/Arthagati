"""Memory against Precedent, then the first random markets: minus the price alone ranks them well."""
from pc import *
exec(open("s3.py").read().split("print(\"holdout days")[0].split("\n",1)[1])
exec(open("s3.py").read()[open("s3.py").read().index("def spr("):open("s3.py").read().index("for k,s in V.items()")])
def pro(c,k=30): return np.clip(k*norm.ppf(np.clip(c,.001,.999)),-100,100)
print("memory, spliced, direct: dev hold | holdout bear/neut/bull | spreads dev/hold | p")
for hl in (252,378,504,756,1008,1260):
    s=pro(cheap(1,hl)); q=side(s,20)[HS:]; a,p=null(s,20)
    print(hl,round(dev(w(s)),3),round(hold(w(s)),3),(q==-1).sum(),(q==0).sum(),(q==1).sum()," ".join(f"{spr(s,20,W0,HS,h):+.1f}" for h in F),"|"," ".join(f"{spr(s,20,HS,n,h):+.1f}" for h in F),round(p,3),"today",round(s[-1],1))
# price-only and random-walk nulls
print("\nprice only, no valuation: val.score_window on H")
eps=nif/spl
for k,s in {"-PE":-pe,"-NIFTY level":-nif,"-NIFTY/200d mean":-(nif/pd.Series(nif).rolling(200).mean().to_numpy()),"1y pct of -NIFTY":1-A.adaptive_percentile(nif,half_life=252),"5y pct of -NIFTY":1-A.adaptive_percentile(nif,half_life=1260),"+EPS":eps}.items():
    print(f"  {k:18s} dev {sc(w(s),W0,HS)[0]:+.3f} hold {sc(w(s),HS,n)[0]:+.3f}")
rng=np.random.default_rng(0); r=np.diff(np.log(nif)); R=[];Q=[];M=[]
Fo=nif.copy()
mv=np.log(spl); 
def scx(s,p,a,b): return val.score_window(s,p,slice(a,b),H,6)[0]
for i in range(300):
    # iid bootstrap of real daily returns: unpredictable market, real earnings path
    p=np.exp(np.r_[0,np.cumsum(rng.choice(r,n-1))])*nif[0]
    R.append(scx(-p,p,HS,n)); Q.append(scx(w(-p),p,W0,HS)); M.append(scx(-(p/eps),p,HS,n))
R,Q,M=map(np.array,(R,Q,M))
for nm,x,o in (("holdout −price",R,sc(-nif,HS,n)[0]),("dev −price",Q,sc(w(-nif),W0,HS)[0]),("holdout −price/EPS",M,sc(-pe,HS,n)[0])):
    print(f"  random market, {nm}: mean {x.mean():+.3f} sd {x.std():.3f} 95th {np.percentile(x,95):+.3f}; real {o:+.3f}; share ≥ real {(x>=o).mean():.3f}")
pickle.dump((R,Q,M),open("null.pkl","wb"))
