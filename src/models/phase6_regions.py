"""Physical partitions on the retained grid, independent of forecasts."""
import numpy as np
from .phase5_queue import require

RULES = dict(domain="all retained", shallow="depth_m <= 200", deeper="depth_m > 200",
             south="latitude < 15", north="latitude >= 15",
             west="longitude < 85", east="longitude >= 85")


def regions(static):
    d,y,x = static.T
    require(np.isfinite(static).all() and (d>0).all() and (np.abs(y)<90).all(),
            "Invalid wet cell")
    area = np.cos(np.deg2rad(y)) * (6371.0088*np.deg2rad(1/12))**2
    masks = dict(zip(RULES,[np.ones(len(d),bool),d<=200,d>200,y<15,y>=15,x<85,x>=85]))
    for a,b in [("shallow","deeper"),("south","north"),("west","east")]:
        require((masks[a]^masks[b]).all(),"Partition gap")
    return area,masks


def describe(static,area,masks):
    for name,keep in masks.items():
        d,y,x = static[keep].T
        yield [name,keep.sum(),100*keep.mean(),area[keep].sum(),100*area[keep].sum()/area.sum(),
               y.min(),y.max(),x.min(),x.max(),*np.quantile(d,[0,.25,.5,.75,1]),d.mean()]


def summarize(mask,area):
    """One row per fold, region, event and threshold setting. 255 means unknown."""
    yes = mask==1
    valid = mask!=255
    active = yes.any(1)
    bounds = np.flatnonzero(np.diff(np.r_[False,active,False])).reshape(-1,2)
    extent = (yes*area).sum(1)
    denom = (valid*area).sum()
    nodes = yes.any(0)
    return [valid.sum(),yes.sum(),active.sum(),nodes.sum(),area[nodes].sum(),
            extent.sum(),extent.max(),100*yes.sum()/valid.sum() if valid.any() else None,
            100*extent.sum()/denom if denom else None,len(bounds),
            max((j-i for i,j in bounds),default=0),len(np.unique(np.flatnonzero(active)//7))]
