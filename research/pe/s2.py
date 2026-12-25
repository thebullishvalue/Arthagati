"""The app's v2.16.0 verdicts, band shares, Precedent, Anumaan and a yearly bootstrap for each reading. Writes V.pkl."""
from pc import *
from ui.signals import wt_crossovers
def pro(c,k): return np.clip(k*norm.ppf(np.clip(c,.001,.999)),-100,100)
V={"today Measured":engine(raw,A.resolve_profile("measured",list(raw.columns))[0]).Mood_Score.to_numpy(),
 "PE, engine as is":stages(.5*(2*cheap(0,252)-1))["ou"].clip(-100,100),
 "PE 1y direct":pro(cheap(0,252),30),"PE 5y direct":pro(cheap(0,1260),30),
 "PE 5y direct spliced":pro(cheap(1,1260),30),"PE 10y spliced":pro(cheap(1,2520),30),"PE all spliced":pro(cheap(1,BIG),30)}
warm=np.arange(n)<W0
def cls(s,a,b): return np.select([s<=-b,s<=-a,s<a,s<b],[0,1,2,3],4)
F250=val._forward_returns(nif,250)
pick=["2008-01-08","2009-03-09","2015-03-03","2020-01-17","2020-03-23","2021-10-18","2022-06-17","2024-09-26","2025-03-03"]
for k,s in V.items():
    m=pd.DataFrame(dict(DATE=raw.DATE,Mood_Score=s,NIFTY=nif,Is_Warmup=warm)); r=val.validate(m,baseline=-pe)
    print(f"\n## {k}: {r.verdict} hold {r.holdout_rho:+.3f} vs {r.baseline_rho:+.3f} margin {r.margin:+.3f} ahead {r.blocks_ahead}/6 dev {r.dev_rho:+.3f} p {r.p_value:.3f} | "+" ".join(f"{h}:{x:+.2f}" for h,x in r.per_horizon.items()))
    x=s[W0:]; print("  today %.1f  pct>0 %.0f%%  daily|chg| %.2f  since Nov21 mean %.1f sd all %.1f"%(s[-1],(x>0).mean()*100,np.median(np.abs(np.diff(x))),s[HS:].mean(),x.std()))
    print("  "+" ".join(f"{d[:7]}:{s[np.searchsorted(raw.DATE.values,np.datetime64(d))]:+.0f}" for d in pick))
    for a,b in ((20,45),(30,60)):
        q=cls(s,a,b)[W0:]; f=F250[W0:]; g=val._forward_returns(nif,60)[W0:]
        P=prec.build(m) if (a,b)==(20,45) else None
        print(f"  {a}/{b} share "+"/".join(f"{(q==j).mean()*100:.1f}" for j in range(5))+" 250D "+"/".join(f"{np.nanmean(f[q==j])*100:+.0f}" if (q==j).sum()>20 else "-" for j in range(5))+" 60D "+"/".join(f"{np.nanmean(g[q==j])*100:+.1f}" if (q==j).sum()>20 else "-" for j in range(5)))
        if P: print("  precedent",P.verdict,round(P.p_value,3))
    m["Mood_Score"]=s; wt=A._calculate_wavetrend_impl(m); an=A.anumaan_engine.run(s.astype(float)); rec=A.anumaan_engine.record(an)
    print("  anumaan",{a:(round(b,3) if isinstance(b,float) else b) for a,b in rec.items()})
# bootstrap of the gain per year blocks & implied-earnings jumps
e=np.diff(np.log(nif/pe)); o=np.argsort(-np.abs(e))[:6]; print("\nimplied-earnings jumps",[(str(raw.DATE[i+1].date()),round((np.exp(e[i])-1)*100,1)) for i in o])
rng=np.random.default_rng(1)
def d(a,b): 
    y=yearly(w(V[a]))-yearly(w(V[b])); y=y[np.isfinite(y)]; bs=rng.choice(y,(20000,len(y))).mean(1); return f"{a} − {b}: {y.mean():+.3f} [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}] {sum(y>0)}/{len(y)}"
for a,b in (("PE 1y direct","PE, engine as is"),("PE 5y direct","PE 1y direct"),("PE 5y direct spliced","PE 5y direct"),("PE 5y direct spliced","PE, engine as is"),("PE 5y direct spliced","today Measured"),("PE all spliced","PE 5y direct spliced")): print(d(a,b))
print("corr with Measured",{k:round(val._rho(w(s),w(V["today Measured"])),2) for k,s in V.items()}); pickle.dump(V,open("V.pkl","wb"))
