"""Supplement a missing readout at the existing four-block Rolling alarms only."""
from extension import ROOT, Rolling, component, digest, pd, np, json, threadpool_limits
M=250
def generate(k,gap_index,r):
    seed=8126000+k*10000+gap_index*1000+r
    gap=(8,16)[gap_index]; b=14+gap
    gen=np.random.default_rng(seed);d=(10,12)[k]
    z=gen.normal(size=(38,M,d))
    if k==0:
        original=z.copy();hold=z.copy();hold[14:,:,:3]*=1.8
        switch=hold.copy();switch[b:,:,4]=.65*hold[b:,:,3]+np.sqrt(1-.65**2)*hold[b:,:,4]
        target=[3,4]
    else:
        s=np.sqrt(5/gen.chisquare(7,size=(38,M,1)))
        original=z*s;hold=original.copy();hold[14:,:,:2]+=.85
        switch=hold.copy();u=gen.normal(size=(38-b,M,1))
        switch[b:,:,2:6]=(np.sqrt(.65)*z[b:,:,2:6]+np.sqrt(.35)*u*np.array([1,-1,1,-1]))*s[b:]
        target=[2,3,4,5]
    perm=gen.permutation(d)
    paths={tag:np.ascontiguousarray(arr[:,:,perm]) for tag,arr in [('natural',original),('hold',hold),('switch',switch)]}
    assert np.array_equal(paths['natural'][:14],paths['hold'][:14])
    assert np.array_equal(paths['hold'][:b],paths['switch'][:b])
    return seed,gap,b,paths,np.argsort(perm)[target].tolist()
def score():
    d=pd.read_csv(ROOT/'reference/t9_paths.csv.gz').query('panel=="additional" and method=="RollingH"').set_index('seed')
    out=[]
    for k in (0,1):
        for g in (0,1):
            for j in range(30):
                sd,_,b,paths,gt=generate(k,g,j)
                a=d.loc[sd];x=paths['switch'][:b+3]
                assert digest(x)==a.sha and gt==json.loads(a.target)
                t=int(a.t)
                r=[];h=[];u=json.loads(a.union)
                if t>=0:
                    assert b<=t<=b+2
                    m=Rolling(sd)
                    r=component(m,x,t);h=m.cumulative(x,t)
                    assert list(h)==json.loads(a['hist'])
                out.append(dict(seed=sd,case=k,t=t,sha=a.sha,cur=json.dumps(list(map(int,r))),hist=json.dumps(list(map(int,h))),both=int(set(r[:len(gt)])==set(gt) and set(h[:len(u)])==set(u))))
    z=pd.DataFrame(out)
    (ROOT/'build').mkdir(exist_ok=True)
    z.to_csv(ROOT/'build/extra_readout.csv',index=False)
    print('Paths, hits, exact dual',len(z),sum(z.t>=0),z.both.sum())
    print(z.groupby('case').both.sum())
if __name__=='__main__':
    with threadpool_limits(limits=1): score()
