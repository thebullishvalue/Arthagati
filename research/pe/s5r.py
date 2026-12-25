"""The table of s5.pkl."""
import pickle,numpy as np,pandas as pd
real,sims=pickle.load(open("s5.pkl","rb")); rows=[]
for k in real:
    x=np.array([s[k] for s in sims],float); x=x[np.isfinite(x)]; o=real[k]
    rows.append((*k,o,x.mean(),np.quantile(x,.95),(1+(x>=o).sum())/(1+len(x)),len(x)))
T=pd.DataFrame(rows,columns="sig stat real null_mean null95 p nsim".split()).round(3); pd.set_option("display.width",160); print(T.to_string(index=False))
