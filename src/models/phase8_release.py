"""Build an explicit publication allowlist, external transfer map and size estimate.
Never stages content or modifies the Git index.
"""
import csv
import json
import subprocess
from pathlib import Path
import zlib
from .phase8_evaluate import ROOT as O, sha

D=O/'evaluation_7'
BASE='8c0ebc7ae92499d1e0a0f99f71fe41429675b693'
ALLOW=O/'publication_allowlist.txt'
TRANSFER=O/'transfer_manifest.csv'
INVENTORY=O/'artifact_inventory.csv'
ROOT_FILES="""IMPLEMENTATION_PLAN.md PROGRESS.md FINAL_REPORT.md EXECUTIVE_SUMMARY.md PHASE9_HANDOFF.md
queue.json origins.csv replay.csv verification_summary.json reproducibility_manifest.json
training_summary.csv environment_cuda.txt environment_cpu.txt transfer_manifest.csv
artifact_inventory.csv publication_allowlist.txt""".split()


def publication():
    paths=[O/k for k in ROOT_FILES]
    paths+=list(Path('src/models').glob('phase8*.py'))
    paths+=[Path('scripts/phase8_monitor/sitecustomize.py'),Path('tests/test_phase8.py')]
    paths+=[D/name for name in """aggregate.csv targets.csv flags.csv diagnostics.csv physical_ranges.csv
          winners.csv paired.csv primary_t7.csv strategy_comparison.csv metadata.json inference_cost.csv ridge_shared_t1.csv
          portability.json errors.png paired_t7.png skill.png errors.pdf paired_t7.pdf skill.pdf""".split()]
    paths+=[O/'pilot'/k for k in ('REPORT.md','verification.json','check_pilot.py','telemetry/sitecustomize.py')]
    for job in json.loads((O/'queue.json').read_text()):
        paths.append(O/'train'/job['fold']/job['model']/str(job['h'])/'complete.json')
    for f in ('F1','F2','F3'):
        paths.extend((O/f).glob('*.json'))
    return sorted(set(paths))


def tier(path):
    s=path.as_posix()
    if 'resume' in path.name or '/pilot/' in s or '/smoke/' in s or '/history/' in s:
        return 'archive'
    if path.name in ['best.pt','graph.npz','scaler.json','nodes.npy','config.json','frozen.json',
                     'history.json','complete.json','sample.npz','expected.npz','ridge_coefficients.npy']:
        return 'inference'
    if path.suffix=='.py' or path in (O/'config.json',O/'queue.json'):
        return 'code'
    if '/phase5/' in s or '/phase6/' in s or path.suffix in ('.npy','.npz','.bits'):
        return 'reproduction'
    return 'evidence'


def build():
    paths=publication()
    ALLOW.write_text(''.join(x.as_posix()+'\n' for x in paths))
    # Manifests themselves are integrity roots. Avoid recursive digests.
    files={Path(r['path']) for r in csv.DictReader(INVENTORY.open())}
    files.update(paths)
    tracked=set(subprocess.check_output(['git','ls-files'],text=True).splitlines())
    with TRANSFER.open('w',newline='') as out:
        w=csv.writer(out)
        w.writerow(['path','distribution','purpose','bytes','sha256'])
        for file in sorted(files-{INVENTORY,TRANSFER}):
            if file in paths:
                distribution='publish'
            elif file.as_posix() in tracked:
                distribution='base_checkout'
            else:
                distribution='external'
            w.writerow([file.as_posix(),distribution,tier(file),file.stat().st_size,sha(file)])


def check():
    paths=[Path(s) for s in ALLOW.read_text().splitlines()]
    assert paths==publication()
    git=lambda *args:subprocess.check_output(['git',*args],text=True).strip()
    assert git('rev-parse','HEAD')==BASE and git('branch','--show-current')=='parth_phase8'
    names=[p.as_posix() for p in paths]
    result=subprocess.run(['git','check-ignore','--stdin'],input='\n'.join(names)+'\n',text=True,capture_output=True)
    assert result.returncode==1 and not result.stdout,result.stdout
    assert not git('ls-files','--',*names)
    assert not git('diff','--cached','--name-only')
    raw=packed=0
    for file in paths:
        assert file.suffix in {'.py','.csv','.json','.png','.pdf','.md','.txt'}
        assert file.is_file() and file.resolve().is_relative_to(Path.cwd())
        assert not file.is_symlink() and file.stat().st_size<5000000
        data=file.read_bytes()
        if file.suffix not in ('.png','.pdf'):
            text=data.decode('utf-8-sig')
            assert not any(k in text for k in ['PRIVATE '+'KEY-----','gh'+'p_', '://'+'user:', 'C:' + chr(92) + 'Users' + chr(92)])
        raw+=len(data)
        packed+=len(zlib.compress(data))
    for row in csv.DictReader(TRANSFER.open()):
        file=Path(row['path'])
        assert file.stat().st_size==int(row['bytes']) and sha(file)==row['sha256'],file
    print('allowlist files, working bytes, estimated deflated bytes:',len(paths),raw,packed)


if __name__=='__main__':
    import sys
    if '--inference' in sys.argv:
        rows=[r for r in csv.DictReader(TRANSFER.open()) if r['purpose'] in ('code','inference')]
        for r in rows:
            file=Path(r['path'])
            assert file.stat().st_size==int(r['bytes']) and sha(file)==r['sha256'],file
        print('Inference and code records verified',len(rows))
    elif '--build' in sys.argv:
        build()
    else:
        check()



