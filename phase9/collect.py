from datetime import datetime, timedelta, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import tempfile
from .gfs import fetch

CACHE = Path(os.getenv("PIGT_WEATHER",Path(tempfile.gettempdir())/"pigt9weather"))
ENDS = "0114 0204 0225 0317 0421 0526 0623 0721 0824 1009 1129 1222".split()


def cycles(end):
    first = datetime.strptime("2024"+end,"%Y%m%d").replace(tzinfo=timezone.utc)-timedelta(days=6)
    return [first+timedelta(hours=i*6) for i in range(28)]


def acquire(t):
    try:
        fetch(t,CACHE,download_only=True)
        return True
    except Exception as exc:
        print(t,type(exc).__name__,getattr(exc,"code",""),flush=True)
        return False


if __name__=="__main__":
    import sys
    groups = [(end,cycles(end)) for end in ENDS]
    if len(sys.argv)>1:
        last = datetime.fromisoformat(sys.argv[1]).replace(tzinfo=timezone.utc)
        groups = [(sys.argv[1],[last-timedelta(days=6)+timedelta(hours=i*6) for i in range(28)])]
    incomplete = False
    with ThreadPoolExecutor(5) as pool:
        jobs = [[pool.submit(acquire,t) for t in times] for end,times in groups]
        for (end,_),row in zip(groups,jobs):
            count = sum(j.result() for j in row)
            print(end,count,flush=True)
            incomplete |= count!=28
    raise SystemExit(int(incomplete))
