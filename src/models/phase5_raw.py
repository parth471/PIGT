"""Raw UTC alignment for the Phase 5 B cache. No historical dataset dependencies."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data/phase5/B"
OUT = ROOT / "results/phase5_temporal_generalization"
START = np.datetime64("2022-11-01")
DAYS = 792
CALM = 1e-6
UNITS = ["degrees_C", "1e-3", "m s-1", "m s-1", "m", "m s-1", "degrees", "hPa",
         "m", "degrees_north", "degrees_east", "1", "1"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def stencil(ds, points):
    """Positive-weight contributors in original source index order."""
    axes = []
    for name, x in zip(("latitude", "longitude"), points.T):
        values = ds[name].values.astype(float)
        order = np.argsort(values)
        grid = values[order]
        check((np.diff(grid) > 0).all() and grid[0] <= x.min() <= x.max() <= grid[-1], name)
        hi = np.searchsorted(grid, x).clip(1, len(grid)-1)
        frac = (x-grid[hi-1]) / (grid[hi]-grid[hi-1])
        axes.append([(order[hi-1], 1-frac), (order[hi], frac)])
    return np.array([(i, j, a*b) for i, a in axes[0] for j, b in axes[1]])


def interpolate(values, weights):
    out = np.zeros((*values.shape[:-2], weights.shape[-1]), dtype=float)
    for i, j, w in weights:
        out += np.where(w > 0, values[..., i.astype(int), j.astype(int)] * w, 0)
    return out


def direction(u, v):
    angle = (180 + np.degrees(np.arctan2(u, v))) % 360
    return np.where(np.hypot(u, v) >= CALM, angle, np.nan)


def wind(u, v, weights):
    check(u.shape == v.shape and u.shape[1] == 4, "Expected four wind slots")
    x, y = interpolate(u, weights), interpolate(v, weights)
    speed = np.hypot(x, y).mean(1)
    a, b = x.mean(1), y.mean(1)
    check(not np.any(np.hypot(a, b) > speed + 1e-8), "Invalid wind magnitude")
    # A is calculated only for paired diagnostics and training support.
    p, q = u.astype(float).mean(1), v.astype(float).mean(1)
    return (speed, direction(a, b), interpolate(np.hypot(p, q), weights),
            interpolate(direction(p, q), weights),
            np.isfinite(x+y).sum(1))


def align(times, interval):
    expected = START + np.arange(DAYS * (24 // interval)) * np.timedelta64(interval, "h")
    check(np.all(times[1:] > times[:-1]), "Duplicate or unordered timestamps")
    inside = times[(times >= START) & (times < START + DAYS)]
    check(np.isin(inside, expected).all(), "Off-schedule timestamp")
    ids = np.searchsorted(times, expected)
    return np.where(times[ids.clip(max=len(times)-1)] == expected, ids, -1)


def build_raw(folder):
    physics = "copernicus_physics/"
    specs = {
        "bath": (physics+"bathymetry.nc", 0, {"deptho": "m"}),
        "sst": (physics+"thetao_bob.nc", 24, {"thetao": UNITS[0]}),
        "salt": (physics+"so_bob.nc", 24, {"so": UNITS[1]}),
        "flow": (physics+"currents_bob.nc", 24, {"uo": UNITS[2], "vo": UNITS[3]}),
        "wave": ("copernicus_wave/vhm0_bob.nc", 3, {"VHM0": "m"}),
        "era": ("era5/era5_bob.nc", 6, {"u10": "m s**-1", "v10": "m s**-1", "msl": "Pa"}),
    }
    sources, arrays, metadata, indices = {}, {}, {}, {}
    with ExitStack() as stack:
        for key, (file, step, units) in specs.items():
            path = ROOT / "data/raw" / file
            ds = stack.enter_context(xr.open_dataset(path, cache=False))
            sources[key] = ds
            metadata[key] = dict(file=file, sha256=digest(path), units=units, interval_hours=step)
            for name, unit in units.items():
                check(ds[name].attrs["units"] == unit, name)
            if not step:
                continue
            time = ds["valid_time" if key == "era" else "time"].values
            ids = indices[key] = align(time, step)
            metadata[key]["missing_slots"] = int((ids < 0).sum())
            arrays[key+"_timestamps"] = time
            arrays[key+"_source_index"] = ids
            if step == 24:
                check(ds.sizes["depth"] == 1 and np.isclose(ds.depth.item(), .494025), "depth")
                for axis in ("latitude", "longitude"):
                    np.testing.assert_array_equal(ds[axis], sources["bath"][axis])
        bath = sources["bath"]
        depth = bath.deptho.values
        nodes = np.flatnonzero(np.isfinite(depth) & (depth > 0))
        i, j = np.unravel_index(nodes, depth.shape)
        coords = np.column_stack([bath.latitude.values[i], bath.longitude.values[j]]).astype(float)
        static = np.column_stack([depth[i, j], coords])
        wave, era = (stencil(sources[k], coords) for k in ("wave", "era"))
        np.savez(folder/"sources.npz", **arrays, wave=wave, era=era, static=static, nodes=nodes)
        shape = (DAYS, len(nodes))
        def mapped(name, dtype, channels):
            return np.lib.format.open_memmap(folder/(name+".npy"), "w+", dtype, shape+ (channels,))
        daily = mapped("daily", "f4", 8)
        counts = mapped("samples", "u1", 8)
        legacy = mapped("reference_A", "f4", 2)
        with (folder/"source_missing.bits").open("wb") as masks:
            for start in range(0, DAYS, 8):
                stop = min(start+8, DAYS)
                rows = slice(start, stop)
                def read(key, name):
                    var = sources[key][name]
                    slots = 24 // specs[key][1]
                    lookup = indices[key][start*slots:stop*slots]
                    valid = lookup[lookup >= 0]
                    block = np.full((len(lookup), *var.shape[-2:]), np.nan, dtype="f4")
                    if len(valid):
                        block[lookup >= 0] = var[valid[0]:valid[-1]+1].values.reshape(-1, *var.shape[-2:])
                    np.packbits(~np.isfinite(block)).tofile(masks)
                    return block.reshape(stop-start, slots, *block.shape[-2:])

                for c, (key, name) in enumerate([("sst","thetao"), ("salt","so"),
                                                 ("flow","uo"), ("flow","vo")]):
                    daily[rows,:,c] = read(key, name)[:,0,i,j]
                counts[rows,:,:4] = np.isfinite(daily[rows,:,:4])
                h = interpolate(read("wave", "VHM0"), wave)
                daily[rows,:,4] = h.mean(1)
                counts[rows,:,4] = np.isfinite(h).sum(1)
                speed, angle, old_speed, old_angle, n = wind(read("era","u10"), read("era","v10"), era)
                daily[rows,:,5] = speed
                daily[rows,:,6] = angle.astype("f4") % 360
                counts[rows,:,5:7] = n[...,None]
                legacy[rows,:,0], legacy[rows,:,1] = old_speed, old_angle
                p = interpolate(read("era","msl"), era)
                daily[rows,:,7] = p.mean(1)/100
                counts[rows,:,7] = np.isfinite(p).sum(1)
                check(not np.any(daily[rows,:,4:6] < 0) and not np.any(daily[rows,:,7] <= 0)
                      and not np.isinf(daily[rows]).any(), "Invalid physical fields")
        for data in (daily, counts, legacy):
            data.flush()
    return metadata
