"""Verify or copy only explicitly listed Phase 8 research files. Python 3.10+."""
import argparse
import csv
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/phase8_multiday_forecasting'


def checked_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(name)
    return path


def verify(path, row):
    if path.stat().st_size != int(row['bytes']):
        raise ValueError(f'Wrong size for {path}')
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    if h.hexdigest() != row['sha256']:
        raise ValueError(f'Wrong hash for {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT)
    parser.add_argument('--copy-to', type=Path, help='External drive or restore root. Omit to verify only.')
    parser.add_argument('--with-archive', action='store_true', help='Include optional historical files.')
    parser.add_argument('--inference', action='store_true', help='Verify only the 91 inference assets.')
    args = parser.parse_args()
    if args.inference and (args.with_archive or args.copy_to):
        parser.error('Use --inference by itself after extraction.')
    source = args.source.resolve()
    target = args.copy_to.resolve() if args.copy_to else None
    if target == source:
        parser.error('Choose a separate destination.')
    manifest = 'transfer_manifest.csv' if args.inference else 'research_transfer.csv'
    with (OUT / manifest).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if args.inference:
        rows = [r for r in rows if r['distribution']=='external' and r['purpose']=='inference']
        expected = 91
    else:
        rows = [r for r in rows if args.with_archive or r['purpose']=='reproduction']
        expected = 262 if args.with_archive else 147
    if len(rows) != expected or len({r['path'] for r in rows}) != expected:
        raise ValueError('Unexpected inventory')
    if target:
        target.mkdir(exist_ok=True, parents=True)
        required = sum(int(r['bytes']) for r in rows if not checked_path(target, r['path']).exists())
        if shutil.disk_usage(target).free < required:
            raise OSError('Insufficient destination space')
    for row in rows:
        src = checked_path(source, row['path'])
        verify(src, row)
        if target:
            dst = checked_path(target, row['path'])
            dst.parent.mkdir(exist_ok=True, parents=True)
            if not dst.exists():
                with src.open('rb') as inp, dst.open('xb') as out:
                    shutil.copyfileobj(inp, out, 1024 * 1024)
            verify(dst, row)
    print('Verified', len(rows), 'files,', sum(int(r['bytes']) for r in rows), 'bytes')


if __name__ == '__main__':
    main()
