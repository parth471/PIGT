"""One CPU pass per fold, shared design, three independent direct Ridge solutions."""
import time
import numpy as np
from threadpoolctl import threadpool_limits
from . import phase8 as p


def fit(f):
    start=time.perf_counter()
    path=p.OUT/f
    file=path/'ridge_direct.npy'
    if file.with_suffix('.json').exists():
        p.check(p.read(file.with_suffix('.json'))['sha256']==p.digest(file),'direct ridge')
        return
    d=p.dataset(f,'train')
    xx=np.zeros((99,99))
    xy=np.zeros((99,27))
    for day in p.origins(d):
        item=p.frames(d,[day])[0]
        x=p.ff.flat(p.ff.encode(item,d.stats)[0])
        x=np.column_stack([x,np.ones(len(x))])
        labels=[]
        for h in p.H[1:]:
            y=d.raw[int((day-p.START).astype(int))+h,d.ids]
            p.check(np.isfinite(y).all(),'ridge label')
            labels.append(p.ff.labels(dict(y=y),d.stats))
        xx+=x.T@x
        xy+=x.T@np.hstack(labels).astype(float)
    coef=np.linalg.solve(xx+np.diag([1.]*98+[0.]),xy)
    np.save(path/'ridge_coefficients.npy',coef)
    export(f,int(xx[-1,-1]),start)


def export(f,rows,start):
    path=p.OUT/f
    file=path/'ridge_direct.npy'
    p.check(not file.exists(),'existing direct output')
    coef=np.load(path/'ridge_coefficients.npy')
    d=p.dataset(f,'outer_evaluation')
    days=p.origins(d)
    source=np.load(path/'ridge.npy','r')
    p.check(p.digest(path/'ridge.npy')==p.read(path/'ridge.json')['sha256'],'T1 source')
    tmp=file.with_suffix('.part')
    a=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=source.shape)
    a[:,0]=source[:,0]
    for i,day in enumerate(days):
        item=p.frames(d,[day])[0]
        for j,w in enumerate(np.hsplit(coef,3),1):
            a[i,j]=p.predict('ridge',w,None,[item],d.stats)[0]
    a.flush()
    del a
    tmp.replace(file)
    p.write(file.with_suffix('.json'),dict(fold=f,model='ridge_direct',train_rows=rows,
            sha256=p.digest(file),weights=p.digest(path/'ridge_coefficients.npy'),seconds=time.perf_counter()-start,
            t1='ridge.npy lead 1',alpha=1,origins=len(days)))
    p.log(f,'direct ridge complete',time.perf_counter()-start)


if __name__=='__main__':
    with threadpool_limits(2):
        for fold in p.FOLDS:
            fit(fold)

