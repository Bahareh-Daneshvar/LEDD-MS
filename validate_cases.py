"""Refit both policies from the beginning on one history in each mixture context."""
from pathlib import Path
import json
import numpy as np,pandas as pd
from experiments.mixtures import Rolling,monitor,digest
from experiments.mixture_streams import history,CONTEXTS
D=pd.read_csv(Path(__file__).resolve().parent/'reference/deadline.csv.gz').set_index(['seed','case','method'])
for i,c in enumerate(CONTEXTS):
 seed=531000+1000*i+5
 x,_,grp,p,L=history(c,seed)
 q=grp[22:29]==L
 for k in ('hold','mean','relation'):
  z=x[:29].copy()
  if k=='mean':z[22:,:,p[2]][q]+=(-1)**(seed//4)*.8
  if k=='relation':
   r=.9*(-1)**(seed//4)
   z[22:,:,p[3]][q]=r*x[22:29,:,p[2]][q]+np.sqrt(1-r*r)*x[22:29,:,p[3]][q]
  for f in ('LEDD','chronological'):
   a=D.loc[seed,k,f]
   assert digest(z)==a.sha
   starts,active,_=monitor(z,seed) if f=='LEDD' else Rolling(seed).run(z,'chronological')
   assert list(starts)==json.loads(a.times) and active==a.active
   if a.t>=0 and k!='hold':
    for tgt,pred in zip([a.recent,a.cumulative],starts[a.t]): assert list(pred)==json.loads(tgt)
 print(c,'passed',flush=True)
