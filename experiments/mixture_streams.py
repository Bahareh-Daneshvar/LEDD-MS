"""Six controlled mixture families used for the matched-view comparison."""
import numpy as np
from scipy.signal import lfilter

CONTEXTS=('asymmetric','three','t5','AR65','overlap','minority')
def history(ctx,seed):
    g=np.random.default_rng(seed);n=35*250
    weights={'three':[.42,.30,.28],'minority':[.85,.15]}.get(ctx,[.59,.41])
    groups=g.choice(len(weights),size=n,p=weights)
    x=g.normal(size=(n,8))
    if ctx=='t5':x=x*np.sqrt(3/g.chisquare(5,(n,1)))
    if ctx=='AR65':
        x[1:]*=np.sqrt(1-.65**2);x=lfilter([1],[1,-.65],x,axis=0)
    if ctx=='three':x[:,:2]+=np.array([[-3.,-2.],[3.,-2.],[0.,3.4]])[groups]
    else:
        sep=.85 if ctx=='overlap' else 3.1
        x[:,0]=np.where(groups==0,-sep,sep)+x[:,0]*np.where(groups==0,.9,1.1)
        x[:,1]=np.where(groups==0,-.35,.45)+x[:,1]*np.where(groups==0,1.15,.85)
    perm=g.permutation(8);x=x[:,perm].reshape(35,250,8)
    p=list(map(int,np.argsort(perm)[2:6]));q=groups.reshape(35,250);shifted=x.copy()
    for k,j in enumerate(p[:2]):shifted[16:,:,j]+=1.5*(-1)**(seed//(k+1))*(q[16:]==0)
    return shifted,x,q,p,len(weights)-1
def suffix(data,ctx,seed,b,kind):
    shifted,original,labels,p,last=data
    x=shifted[b:b+3].copy();mask=labels[b:b+3]==last;sign=(-1)**(seed//4)
    if kind=='mean':
        x[:,:,p[2]][mask]+=sign*(.60 if ctx in ['repeat','dim'] else .80)
        gt=p[2:3]
    elif kind=='two':
        for k,j in enumerate(p[2:4]):x[:,:,j][mask]+=(-1)**k*sign*1.5
        gt=p[2:4]
    elif kind in ['relation','medium','strong']:
        rho=sign*(.6 if kind=='medium' else .90)
        x[:,:,p[3]][mask]=rho*x[:,:,p[2]][mask]+np.sqrt(1-rho**2)*x[:,:,p[3]][mask]
        gt=p[2:4]
    elif kind=='return':x=original[b:b+3].copy();gt=p[:2];last=0
    else:gt=[]
    target=[] if kind=='return' else p[:2]+gt
    return x,gt,target,last,sign
