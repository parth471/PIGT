"""Paired window bootstrap and compact evaluation tables."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("phase9/evidence")


def summarize():
    a = pd.read_csv(OUT/"atmosphere.csv")
    s = pd.read_csv(OUT/"skill.csv")
    assert len(s)==12*2*4*8 and not s.isna().any().any()
    assert not s.duplicated(["day","target","source","h"]).any()
    for df,keys,name in [(a,["season","region","target"],"seasonal"),
                         (s,["source","h","target"],"targets"),
                         (s,["season","source","h","target"],"seasonal_targets")]:
        group = df.assign(mse=df.rmse**2).groupby(keys)
        table = group[["bias","mae","mse"]].mean()
        table["rmse"] = np.sqrt(table.pop("mse"))
        if "preview_mae" in df:
            table["preview_mae"] = group.preview_mae.mean()
            table["persistence_mae"] = group.persistence_mae.mean()
        table.to_csv(OUT/(name+".csv"))
    rng = np.random.default_rng(202412)
    idx = (rng.integers(0,3,size=(10000,4,3))+np.arange(4)[None,:,None]*3).reshape(-1,12)
    rows = []
    seasons = []
    for h in (1,3,5,7):
        for exclude in (False,True):
            block = s[(s.h==h)&((s.target!="salinity") | (not exclude))]
            def matrix(source,col):
                return block[block.source==source].pivot(index="day",columns="target",values=col).sort_index().values
            base = matrix("ERA5","persistence_mae")
            assert np.array_equal(base,matrix("GFS","persistence_mae"))
            era,gfs = [matrix(src,"mae") for src in ("ERA5","GFS")]
            def skill(x,index):
                return 100*(1-(x[index].mean(axis=-2)/base[index].mean(axis=-2)).mean(axis=-1))
            delta = skill(gfs,idx)-skill(era,idx)
            low,high = np.percentile(delta,[2.5,97.5])
            whole = np.arange(12)
            key = dict(h=h,targets=7 if exclude else 8)
            rows.append(dict(**key,era=skill(era,whole),gfs=skill(gfs,whole),
                             delta=skill(gfs,whole)-skill(era,whole),low=low,high=high,
                             gfs_preview=skill(matrix("GFS","preview_mae"),whole),
                             era_preview=skill(matrix("ERA5","preview_mae"),whole)))
            for season,sub in block.groupby("season"):
                chosen = np.flatnonzero(np.isin(sorted(block.day.unique()),sub.day.unique()))
                assert len(chosen)==3
                seasons.append(dict(**key,season=season,era=skill(era,chosen),gfs=skill(gfs,chosen)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT/"aggregate.csv",index=False)
    pd.DataFrame(seasons).to_csv(OUT/"seasonal_skill.csv",index=False)
    print(table.round(3).to_string(index=False))
    print(pd.read_csv(OUT/"seasonal.csv").query("region=='all'").round(3).to_string(index=False))
    print(pd.read_csv(OUT/"physical.csv").groupby("source")[["negative_swh","negative_wind"]].sum())
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="400" font-family="sans-serif">',
           '<rect width="100%" height="100%" fill="#f2f7fa"/>',
           '<text x="24" y="34" font-size="20">GFS minus ERA5 skill against persistence (percentage points)</text>']
    scale = 280/max(abs(table.low).max(),abs(table.high).max())
    for i,row in table.iterrows():
        y = 70+35*i
        color = "#036758" if row.targets==8 else "#6c4698"
        svg.append(f'<text x="24" y="{y+5}">T+{int(row.h)} · {int(row.targets)} fields</text>'
                   f'<path d="M{435+scale*row.low} {y} H{435+scale*row.high}" stroke="{color}" stroke-width="3"/>'
                   f'<circle cx="{435+scale*row.delta}" cy="{y}" r="6" fill="{color}"/>')
    svg.append('<path d="M435 50 V340" stroke="#456" stroke-dasharray="4 4"/>')
    for tick in [-1,0,1]:
        svg.append(f'<text x="{435+tick*270}" y="358" text-anchor="middle">{tick*270/scale:.1f}</text>')
    svg.append('<text x="24" y="387">Exploratory 95% paired intervals · 12 weeks · seven fields excludes salinity</text></svg>')
    (OUT/"skill.svg").write_text("\n".join(svg),encoding="utf-8")


if __name__=="__main__":
    summarize()
