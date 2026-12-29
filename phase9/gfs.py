"""Public NOAA GFS zero-hour analyses. Cache only selected GRIB messages."""
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
from contextlib import contextmanager
from http.client import IncompleteRead
import time
import shutil
import numpy as np


@contextmanager
def exclusive(root):
    marker = root/"acquiring.lock"
    marker.touch(exist_ok=False)
    try:
        yield
    finally:
        marker.unlink()


def fetch(t, cache, *, download_only=False):
    for attempt in range(3):
        try:
            return _fetch(t,cache,download_only)
        except (OSError,IncompleteRead):
            if attempt==2:
                raise
            time.sleep(2**attempt)


def _fetch(t,cache,download_only):
    if t.tzinfo != timezone.utc or t.hour % 6 or t.minute or t.second or t.microsecond:
        raise ValueError("Expected UTC synoptic time")

    url = t.strftime("https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.%Y%m%d/%H/atmos/gfs.t%Hz.pgrb2.0p25.f000")
    root = Path(cache)/t.strftime("%Y%m%d%H")
    root.mkdir(parents=True, exist_ok=True)
    metadata = root/"source.json"
    if not metadata.exists():
        with exclusive(root):
            if not metadata.exists():
                acquire(root,url,metadata)
    info = json.loads(metadata.read_text())
    if download_only:
        for k in ("u10","v10","msl"):
            if info[k]["url"]!=url or hashlib.sha256((root/k).read_bytes()).hexdigest()!=info[k]["sha256"]:
                raise ValueError("Cache mismatch")
        return info
    return decode(t,root,url,info)


def acquire(root,url,metadata):
    if shutil.disk_usage(root).free < 2_000_000_000 or len(list(root.parent.glob("??????????"))) > 420:
        raise ValueError("Cache budget exhausted")
    with urlopen(url+".idx",timeout=45) as r:
        rows = [line.decode().split(":") for line in r]
    info = {}
    for key,tag in zip(("u10","v10","msl"),("UGRD:10 m above ground","VGRD:10 m above ground","PRMSL:mean sea level")):
        i, = [i for i,row in enumerate(rows) if ":".join(row[3:5])==tag]
        start,end = int(rows[i][1]),int(rows[i+1][1])-1
        if not 0<end-start<4000000:
            raise ValueError("Range budget exceeded")
        with urlopen(Request(url,headers={"Range":f"bytes={start}-{end}"}),timeout=60) as r:
            if r.status!=206 or not r.headers["Content-Range"].startswith(f"bytes {start}-{end}/"):
                raise ValueError("Incorrect range")
            data = r.read(end-start+2)
            if len(data)!=end-start+1:
                raise IncompleteRead(data,end-start+1-len(data))
            info[key] = dict(url=url, index=url+".idx", byte_range=[start,end], product="gfs.0p25.f000", etag=r.headers.get("ETag"), sha256=hashlib.sha256(data).hexdigest(),
                             modified=parsedate_to_datetime(r.headers["Last-Modified"]).isoformat(),
                             received=datetime.now(timezone.utc).isoformat())
            (root/key).write_bytes(data)
    if not all(v["etag"] for v in info.values()) or len({v["etag"] for v in info.values()})!=1:
        raise ValueError("Revision changed")
    tmp = root/"pending.json"
    tmp.write_text(json.dumps(info))
    tmp.replace(metadata)


def decode(t,root,url,info):
    import eccodes as ec
    values = []
    for key,name,unit in zip(("u10","v10","msl"),("10u","10v","prmsl"),("m s**-1","m s**-1","Pa")):
        data = (root/key).read_bytes()
        if info[key]["url"]!=url or hashlib.sha256(data).hexdigest()!=info[key]["sha256"]:
            raise ValueError("Cache mismatch")
        g = ec.codes_new_from_message(data)
        try:
            fields = [ec.codes_get(g,k) for k in ("shortName","units","dataDate","dataTime","endStep","Ni","Nj","latitudeOfFirstGridPointInDegrees","longitudeOfFirstGridPointInDegrees","numberOfMissing")]
            if fields != [name,unit,int(t.strftime("%Y%m%d")),t.hour*100,0,1440,721,90,0,0]:
                raise ValueError(fields)
            geometry = [ec.codes_get(g,k) for k in ("iDirectionIncrementInDegrees",
                        "jDirectionIncrementInDegrees","scanningMode","validityDate","validityTime")]
            if geometry != [.25,.25,0,fields[2],fields[3]]:
                raise ValueError("Unexpected grid or valid time")
            region = ec.codes_get_values(g).reshape(721,1440)[280:321,320:361]
            if not np.isfinite(region).all():
                raise ValueError("Nonfinite GFS input")
            values.append(region.copy())
        finally:
            ec.codes_release(g)
    return np.stack(values),info
