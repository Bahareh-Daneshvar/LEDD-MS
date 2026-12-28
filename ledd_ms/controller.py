import numpy as np
from . import reference as c
def stability(buf,seed,L=25):
 z=np.vstack(buf);d=z.shape[1];scale=np.maximum(z.std(0),1e-8);blocks=z.reshape(-1,L,d);n=len(blocks);half=n//2
 def stat(a,b):
  w=np.mean(np.abs(np.sort(a,axis=0)-np.sort(b,axis=0)).mean(0)/scale);co=c.corr_fro_score(c.safe_corr_matrix(a),c.safe_corr_matrix(b));return np.array([w,co])
 vals=[stat(blocks[:half].reshape(-1,d),blocks[half:].reshape(-1,d))];r=np.random.default_rng(seed)
 for _ in range(99):
  i=r.permutation(n)
  # Same unordered split as the observation. Reuse its exact value.
  # Both statistics are invariant to within-half order and half exchange.
  if np.all(i[:half]<half) or np.all(i[:half]>=half):
   vals.append(vals[0])
  else:
   vals.append(stat(blocks[i[:half]].reshape(-1,d),blocks[i[half:]].reshape(-1,d)))
 v=np.array(vals);s=(v/np.maximum(np.median(v,axis=0),1e-8)).mean(1);return float(np.mean(s>=s[0]))
