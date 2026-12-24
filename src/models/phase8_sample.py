"""Check one retrospective seven-step forecast against an exported sample."""
import argparse
import numpy as np
from . import phase8 as p


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--create',action='store_true')
    parser.add_argument('--cpu',action='store_true')
    parser.add_argument('--record',action='store_true')
    args=parser.parse_args()
    if args.cpu:
        p.DEVICE='cpu'
    p.seed_all(2)
    folder=p.OUT/'F1'
    file=p.OUT/'sample.npz'
    d=p.dataset('F1','outer_evaluation')
    dates=p.origins(d)[:2]
    if args.create:
        p.check(not file.exists(),'existing fixture')
        np.savez_compressed(file,issues=dates,x=np.stack([item['x'] for item in p.frames(d,dates)]),
            nodes=d.nodes,valid_dates=dates[:,None]+p.H,expected=np.load(folder/'pigt_v3.npy','r')[:2])
    sample=np.load(file)
    np.testing.assert_array_equal(sample['issues'],dates)
    np.testing.assert_array_equal(sample['nodes'],d.nodes)
    items=[dict(x=x.copy(),nodes=d.nodes) for x in sample['x']]
    model,graph=p.load(d,'pigt_v3')
    errors=[]
    for h in range(1,8):
        y=p.predict('pigt_v3',model,graph,items,d.stats)
        if h in p.H:
            diff=y.astype(float)-sample['expected'][:,p.H.index(h)]
            diff[:,:,6]=(diff[:,:,6]+180)%360-180
            errors.append(abs(diff).max((0,1)))
        p.advance(items,y,dates+h)
    print('Max absolute differences per lead and target',np.array(errors))
    passed=bool(np.all(np.array(errors)<=p.TOL))
    if args.record:
        p.write(p.OUT/('sample_'+p.DEVICE+'.json'),dict(device=p.DEVICE,passed=passed,
                tolerance=p.TOL.tolist(),max_abs=np.array(errors).tolist(),sample_sha256=p.digest(file)))
    p.check(passed,'sample mismatch, investigate platform drift')


if __name__=='__main__':
    main()

