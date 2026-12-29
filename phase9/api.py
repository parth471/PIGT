"""Single-worker, loopback-only historical service."""
import asyncio
import json
import psutil
import torch
from fastapi.responses import JSONResponse
from . import demo
from .status import clock, availability
from .engine import PIN, MODELS
import logging
import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from .engine import Engine, p

app = FastAPI(title="PIGT historical replay")
device = os.environ.get("PIGT_DEVICE", "cuda")
compact = os.environ.get("PIGT_HISTORY","demo" if demo.FOLDER.is_dir() else "full")
if compact not in ("demo","full"):
    raise ValueError("Invalid PIGT_HISTORY")
lock = Lock()
p.seed_all(2)
Fold = Literal["F1","F2","F3"]
Model = Literal["pigt_v3","stgcn","ridge"]


@lru_cache(3)
def engine(fold):
    return Engine(fold, device)


@lru_cache(3)
def origins(fold):
    if compact=="demo":
        return demo.DATES[fold]
    path = engine(fold).verify(p.OUT/fold/"dates.npy")
    return (np.load(path)[:,0]-1).astype(str).tolist()


@lru_cache(8)
def replay(fold, model, issue):
    e = engine(fold)
    data = demo.history(e,issue) if compact=="demo" else e.historical([issue])
    return e.forecast(model, **data)


@app.middleware("http")
async def limits(request, call_next):
    start = perf_counter()
    try:
        if len(request.url.query)>512:
            return JSONResponse({"detail":"Query too long"},414)
        if request.url.path in ("/forecast","/diagnostics","/provenance","/origins"):
            params = request.query_params
            keys = {"fold"} if request.url.path=="/origins" else {"fold","issue","lead","model"}
            if request.url.path=="/forecast":
                keys.update(("target","view"))
            if (set(params)-keys or len(params.multi_items())!=len(params)
                    or params.get("lead","1") not in ("1","3","5","7")
                    or ("issue" in params and len(params["issue"])!=10)):
                return JSONResponse({"detail":"Invalid query parameters"},422)
        response = await asyncio.wait_for(call_next(request),timeout=60)
    except asyncio.TimeoutError:
        response = JSONResponse({"detail":"Service deadline exceeded"},504)
    except Exception:
        response = JSONResponse({"detail":"Service unavailable"},503)
    logging.getLogger("uvicorn.error").info(json.dumps(dict(
        endpoint=request.scope.get("route").path if hasattr(request.scope.get("route"),"path") else "static",
        status=response.status_code,seconds=round(perf_counter()-start,4))))
    return response


@app.get("/registry")
def registry():
    return dict(models=MODELS if device=="cuda" else ["ridge"],manifest=PIN,folds=p.FOLDS,
                scope="historical",production=[],leads=p.H)


@app.get("/sources")
@app.get("/freshness")
@app.get("/ingestion")
@app.get("/status")
def status():
    return availability()


@app.get("/health")
def health():
    return dict(scope="historical", device=device, rss_bytes=psutil.Process().memory_info().rss,
                disk_free=psutil.disk_usage(".").free, busy=lock.locked(),
                cuda_allocated=torch.cuda.memory_allocated() if device=="cuda" else None,
                cache=replay.cache_info()._asdict())


@app.get("/origins")
def available(fold: Fold):
    if not lock.acquire(timeout=5):
        raise HTTPException(503,"Worker busy")
    try:
        return dict(history=compact,issues=origins(fold), targets=p.TARGETS, units=p.UNITS, models=registry()["models"])
    finally:
        lock.release()


@app.get("/forecast")
def forecast(fold: Fold, model: Model, issue: date, lead: int, target: str,
             view: Literal["raw","adjusted"]="raw"):
    start = perf_counter()
    if device!="cuda" and model!="ridge":
        raise HTTPException(409,"CPU neural inference is diagnostic only")
    if not lock.acquire(timeout=5):
        raise HTTPException(503,"Worker busy")
    try:
        day = issue.isoformat()
        if lead not in p.H or target not in p.TARGETS or day not in origins(fold):
            raise HTTPException(422, "Unsupported historical selection")
        try:
            result = replay(fold, model, day)
        except (ValueError, RuntimeError, AssertionError) as exc:
            logging.exception("Replay failed")
            raise HTTPException(503, "Replay failed validation or inference") from exc
        if result["status"]=="abstain":
            raise HTTPException(409,"Forecast failed physical checks")
        if result[view] is None:
            raise HTTPException(409, "Adjusted preview withheld")
        i, j = p.H.index(lead), p.TARGETS.index(target)
        coords = engine(fold).graph["static"][:,1:]
        values = result[view][0,i,:,j]
        logging.getLogger("uvicorn.error").info(json.dumps(dict(model=model,fold=fold,
            day=day,seconds=perf_counter()-start,flags=result["before"])))
        return dict(history=compact,timeline=clock(day,lead),scope="historical", fold=fold, model=model, issue=day, lead=lead,
                    valid=str(result["valid_dates"][0,i]), target=target, unit=p.UNITS[j],
                    view=view, checkpoint=result["checkpoints"][lead], device=result["device"],
                    graph=result["graph"], scaler=result["scaler"], manifest=result["manifest"],
                    status=result["status"], all_leads_raw=result["before"],
                    all_leads_preview=result["after"], nodes=result["nodes"].tolist(),
                    lat_lon=coords.tolist(), values=values.tolist())
    finally:
        lock.release()


@app.get("/provenance")
@app.get("/diagnostics")
def metadata(fold: Fold, model: Model, issue: date, lead: int):
    result = forecast(fold,model,issue,lead,"sst","raw")
    return {k:v for k,v in result.items() if k not in ("values","nodes","lat_lon","target","unit")}


dist = Path(__file__).parent / "web/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True))
