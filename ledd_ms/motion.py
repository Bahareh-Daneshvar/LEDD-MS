"""Read-only movement summaries for the LEDD-MS trace. Never call from the detector."""
from itertools import combinations
import numpy as np

def bank_spread(bank):
    if bank is None:return None
    a=bank.raw[:,1];a=a[np.isfinite(a)]
    if len(a)<2:return None
    s=float(np.ptp(np.quantile(a,[.25,.75])))
    return s if np.isfinite(s) and s>0 else None

def _quiet(rows,r):
    j=[v[r]['J'] for v in rows]
    if any(k is None or k<1 or k>300 for k in j):return None
    return bool(max(j[:4])<=7 and min(j[4:])>7)

def _trend(rows,r):
    v=[b[r]['channels']['M']['raw'] for b in rows]
    if any(x is None for x in v) or not np.isfinite(v).all():return None
    slope=float(np.median([(v[j]-v[i])/(j-i) for i,j in combinations(range(4),2)]))
    return dict(prior_slope=slope,delta_M=float(np.mean(v[4:])-np.mean(v[:4])))

def geometry(values,sd):
    """Scaled mean vectors. Whole-block deletion ranges are sensitivity, not confidence intervals."""
    sd=np.asarray(sd,float);v=np.asarray(values,float)
    if sd.ndim!=1 or v.shape!=(6,len(sd)):raise ValueError('Need six complete aligned feature vectors')
    z=dict(status='unavailable_scale',retained_fraction=None,orthogonal_fraction=None,
           previous_norm=None,axis_perturbation=None,retained_range=None,orthogonal_range=None)
    if not len(sd) or not np.isfinite(sd).all() or np.any(sd<=0) or not np.isfinite(v).all():return z
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        a=v[:4].mean(0)/sd;b=v[4:].mean(0)/sd
        # Baseline plus four deletions from the past and two from the current pair.
        pre=np.vstack((a,(4*a-v[:4]/sd)/3,a,a))
        post=np.vstack((np.tile(b,(5,1)),v[4:]/sd))
        norms=np.linalg.norm(pre,axis=1)
        pert=float(np.linalg.norm(pre[1:5]-a,axis=1).max())
        if not np.isfinite(norms).all() or not np.isfinite(pert):return z
        z.update(previous_norm=float(norms[0]),axis_perturbation=pert)
        if norms.min()<=1.e-6 or norms[0]<=pert:
            z['status']='unstable_previous_axis'
            return z
        s=np.sum(pre*post,axis=1)/norms**2
        r=np.linalg.norm(post-s[:,None]*pre,axis=1)/norms
        if not np.isfinite(s).all() or not np.isfinite(r).all():return z
    z.update(status='descriptive',retained_fraction=float(s[0]),orthogonal_fraction=float(r[0]),
             retained_range=[float(s.min()),float(s.max())],orthogonal_range=[float(r.min()),float(r.max())])
    return z

def describe(history,sd,m_iqr):
    rows=list(history)[-6:];row=rows[-1]
    ended=len(rows)>1 and rows[-2]['active'] and not row['active']
    phase=('opening' if row['started'] else 'renewal' if row['refreshed'] else
           'closing' if ended else 'continuing' if row['active'] else 'inactive')
    z=dict(phase=phase,available=False,required=6,seen=len(rows))
    if len(rows)<6 or any(y['t']!=x['t']+1 for x,y in zip(rows,rows[1:])):return z
    def common(r):return all(x[r]['source']==rows[0][r]['source'] for x in rows)
    if not common('H'):return z
    same=common('R')
    z.update(available=True,shared_throughout=all(t['shared'] for t in rows),current_comparable=same,
             H_exit=_quiet(rows,'H'),R_exit=_quiet(rows,'R') if same else None,
             H=_trend(rows,'H'),R=_trend(rows,'R') if same else None,prior_slope_H_iqr=None)
    if z['H'] is not None and m_iqr is not None and m_iqr>0:
        val=z['H']['prior_slope']/m_iqr
        if np.isfinite(val):z['prior_slope_H_iqr']=float(val)
    if not all([f['axis'] for f in v['features']]==list(range(len(sd))) for v in rows):
        raise ValueError('Feature order changed')
    z['geometry']=geometry([[f['mean_vs_H'] for f in v['features']] for v in rows],sd)
    return z
