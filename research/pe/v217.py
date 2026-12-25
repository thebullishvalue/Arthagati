"""On v2.17.0 or later. Every profile's verdicts, or the Analogs p by block length and market count.

    python v217.py measured pe ...     the app's own Validation and Precedent verdicts, 1,000 markets
    python v217.py blocks              Measured's Analogs statistic on 3,500 fresh markets (about 60 s on 4 cores)
"""
import os; os.environ["OPENBLAS_NUM_THREADS"]=os.environ["OMP_NUM_THREADS"]="1"
from pc import *
import io,contextlib
from multiprocessing import Pool
import random_market as rm
AV=[c for c in raw.columns if c not in C.NON_PREDICTOR_COLS and c not in C.CIRCULAR_COLUMNS and c not in C.DUPLICATE_COLUMNS and raw[c].dtype.kind in "fi" and (raw[c].notna()&(raw[c]!=0)).mean()*100>=C.PREDICTOR_MIN_COVERAGE and raw[c].nunique()>=C.PREDICTOR_MIN_UNIQUE]
warm=np.arange(n)<W0
def score(p):
    with contextlib.redirect_stdout(io.StringIO()): return A._calculate_historical_mood_impl(raw,p)
def spreads(mood,price):
    b=prec.band_index(mood,~warm)[HS:]; o=[]
    for h in H:
        R=rm.forward_returns(price,h)[HS:]*100; m=prec._mean_by_band(R,b); o+=[m[2]-m[0],np.nanstd(R)]
    return o
def job(a):
    seed,block=a; X=rm.simulate_prices(nif,250,block,seed); M=A._score_random_markets_impl(raw,A.resolve_profile("measured",AV)[0],X)
    return block,np.array([spreads(s,x) for s,x in zip(M,X)]),val.score_window_rows(np.where(warm,np.nan,M),X,slice(HS,n),H)
if __name__=="__main__":
    if sys.argv[1:]!=["blocks"]:
        for k in sys.argv[1:]:
            p=A.resolve_profile(k,AV)[0]; m=score(p); M=A.score_random_markets(raw,p); v=val.validate(m,M,baseline=-pe); q=prec.build(m,M)
            print(f"{k:11s} dev {v.dev_rho:+.3f} p {v.dev_p:.3f} | holdout {v.holdout_rho:+.3f} chance {v.chance_rho:+.3f} p {v.p_value:.3f} {v.verdict} | vs -PE {v.margin:+.3f} chance {v.margin_chance:+.3f} | Analogs {q.verdict} p {q.p_value:.3f} ({q.n_markets} markets)",flush=True)
        sys.exit()
    m=score(A.resolve_profile("measured",AV)[0]); real=np.array(spreads(m.Mood_Score.to_numpy(),nif)); rho=val.score_window(w(m.Mood_Score),nif,slice(HS,n),H)[0]
    with Pool(4) as p: J=p.map(job,[(100+i,20) for i in range(8)]+[(200+i,B) for B in (5,60,125) for i in range(2)],chunksize=1)
    pv=lambda x,o:(1+(x[np.isfinite(x)]>=o).sum())/(1+np.isfinite(x).sum())
    st=lambda Z:np.mean([Z[...,2*i]/Z[...,2*i+1] for i in range(3)],axis=0)
    for B in (20,5,60,125):
        X=np.concatenate([o for b,o,_ in J if b==B]); r=np.concatenate([o for b,_,o in J if b==B])
        print(f"block {B:3d}: {len(X)} markets, {np.isfinite(st(X)).sum()} with both sides | Validation p {pv(r,rho):.3f} | Analogs p {pv(st(X),st(real)):.3f} | raw points p",*(f"+{h}D {pv(X[:,2*i],real[2*i]):.3f}" for i,h in enumerate(H)))
