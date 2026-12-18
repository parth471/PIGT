"""Node-local thresholds from observed training targets and shared event masks."""
import numpy as np
from .phase5_queue import require

LEVELS = {"primary":[.05,.95],"broad":[.1,.9],"strict":[.025,.975]}
FIELDS = ["sst","salinity","current_speed","swh","wind_speed","pressure"]
EVENTS = dict(high_sst="sst > upper",low_salinity="salinity < lower",
              high_salinity="salinity > upper",strong_current="hypot(u,v) > upper",
              high_waves="swh > upper",strong_wind="wind_speed > upper",
              low_pressure="pressure < lower",direction_strong="valid direction and strong wind at >=0.5 m/s",
              direction_calm="valid direction and 1e-6 <= wind_speed < 0.5 m/s",
              direction_other="valid direction and wind_speed >= 0.5 m/s and not strong",
              compound="strong_wind AND high_waves AND low_pressure at same node and date")
MIN_TRAIN = 300


def fields(a):
    a = np.asarray(a,dtype=float)
    return np.stack([a[...,0],a[...,1],np.hypot(a[...,2],a[...,3]),
                     a[...,4],a[...,5],a[...,7]],axis=-1)


def fit(raw,dates,ids,tile=256,minimum=MIN_TRAIN):
    require(len(np.unique(dates))==len(dates) and min(dates)>=0 and max(dates)<len(raw),
            "Training dates")
    cut = np.empty((len(LEVELS),2,len(ids),len(FIELDS)))
    count = np.empty((len(ids),len(FIELDS)),dtype=np.int32)
    for i in range(0,len(ids),tile):
        s = slice(i,i+tile)
        x = fields(raw[np.ix_(dates,ids[s])])
        x[~np.isfinite(x)] = np.nan
        count[s] = np.isfinite(x).sum(0)
        require((count[s]>=minimum).all(),"Insufficient training labels")
        cut[:,:,s] = np.nanquantile(x,list(LEVELS.values()),axis=0,method="linear")
    return cut,count


def classify(y,valid,cut):
    """Return day x retained node x event. Never turn missing data into controls."""
    obs = np.where(valid,y,np.nan)
    values = fields(obs)
    lower,upper = cut
    known = np.isfinite(values)&np.isfinite(lower)&np.isfinite(upper)
    high,low = values>upper,values<lower
    speed = values[...,4]
    angle = known[...,4]&np.isfinite(obs[...,6])&(speed>=1e-6)
    noncalm = speed>=.5
    wind = high[...,4]
    labels = [high[...,0],low[...,1],high[...,1],high[...,2],high[...,3],wind,low[...,5],
              noncalm&wind,~noncalm,noncalm&~wind,wind&high[...,3]&low[...,5]]
    support = [known[...,j] for j in (0,1,1,2,3,4,5)]+[angle]*3+[known[...,3:6].all(-1)]
    return np.stack([np.where(ok,label,255).astype("u1") for ok,label in zip(support,labels)],-1)

