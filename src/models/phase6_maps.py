"""Descriptive cell maps. Use the original grid without smoothing."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap
from .phase6_spatial import DATA, DEST, nodes, TARGETS, MODELS, FOLDS, p

MAPS = DEST/"preliminary_maps"
LABELS = ["SST (°C)","Salinity (10⁻³)","East current (m/s)","North current (m/s)",
          "Wave height (m)","Wind speed (m/s)","Direction (°)","Pressure (hPa)"]


def grid(ids,values):
    out = np.full(121*121,np.nan)
    out[ids] = values
    return out.reshape(121,121)


def draw():
    MAPS.mkdir(exist_ok=True)
    ids = np.load(DATA/"nodes.npy")
    wet = np.load(p.a.CACHE/"sources.npz")["nodes"]
    static = np.load(DATA/"static.npy")
    bg = np.zeros(121*121)
    bg[wet] = 1
    bg[ids] = 2
    colors = ["#645952","#ced6db","#fff6dd"]
    extent = [80-1/24,90+1/24,10-1/24,20+1/24]
    opts = dict(origin="lower",extent=extent,interpolation="none",aspect=1/np.cos(np.deg2rad(15)))

    def panel(number,title,labels,arrays,signed=False,shared=False,categorical=False):
        n = len(labels)
        cols = {2:2,3:3,5:3,8:4,6:3}[n]
        rows = (n+cols-1)//cols
        fig,axes = plt.subplots(rows,cols,figsize=(cols*4.3,rows*4.2+1.1),squeeze=False)
        fig.subplots_adjust(left=.05,right=.96,top=1-.68/(rows*4.2+1.1),
                            bottom=.73/(rows*4.2+1.1),wspace=.36,hspace=.33)
        fig.suptitle("Descriptive  |  "+title,fontsize=14,weight="bold",y=.97)
        for i,ax in enumerate(axes.flat):
            if i>=n:
                ax.axis("off")
                continue
            ax.imshow(bg.reshape(121,121),cmap=ListedColormap(colors),vmin=0,vmax=2,**opts)
            vals = arrays[i]
            scale = arrays if shared else vals
            hi = 1 if categorical else max(float(np.nanpercentile(np.abs(scale),99)),1e-10)
            cmap = "RdBu" if signed else "viridis"
            if categorical:
                hi,cmap = 1,ListedColormap(["#2c7392","#eda948"])
            coverage = number==1 and i==1
            if coverage:
                cmap = ListedColormap(["#146379"])
            im = ax.imshow(grid(ids,vals),vmin=-hi if signed else 0,vmax=hi,cmap=cmap,**opts)
            if not categorical and not coverage:
                cb = fig.colorbar(im,ax=ax,shrink=.78,pad=.025,extend="both" if signed else "max")
                cb.ax.tick_params(labelsize=8)
            ax.set_title(labels[i],fontsize=10)
            ax.set_xticks([80,85,90],["80°E","85°E","90°E"])
            ax.set_yticks([10,15,20],["10°N","15°N","20°N"])
            ax.tick_params(labelsize=8)
        handles = [Patch(color=c,label=l) for c,l in zip(colors,
                   ["Land / non-wet","Excluded water","Retained, undefined"])]
        fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False)
        fig.savefig(MAPS/f"{number:02}.png",dpi=170)
        plt.close(fig)

    cand = nodes("pooled",-1)
    st = nodes("pooled",4)
    d,y,x = static.T
    panel(1,"Retained ocean grid",["Bathymetry (m)","12,225 retained cells (teal)"],
          [d,np.ones_like(d)])
    panel(2,"Frozen regions | blue / gold",["Shallow / deeper","South / north","West / east"],
          [d>200,y>=15,x>=85],categorical=True)
    panel(3,"PIGT v3 annual MAE",LABELS,cand[...,0].T)
    panel(4,"PIGT v3 annual MAE skill (%)",TARGETS,cand[...,3].T,True,True)
    panel(5,"STGCN minus PIGT annual MAE | blue favors PIGT",LABELS,
          (st[...,0]-cand[...,0]).T,True)
    for number,k in [(6,1),(7,0)]:
        panel(number,LABELS[k]+" | baseline minus PIGT MAE",MODELS[:-1],
              [nodes("pooled",i)[:,k,0]-cand[:,k,0] for i in range(5)],True,True)
    panel(8,"Annual circular wind-direction MAE (°)",MODELS,
          [nodes("pooled",i)[:,6,0] for i in range(6)],False,True)
    panel(9,"Local mean target skill (%) | all eight above, seven below",list(FOLDS)*2,
          [nodes(f,-1)[:,idx,3].mean(1) for idx in (list(range(8)),[0,2,3,4,5,6,7])
           for f in FOLDS],True,True)


if __name__=="__main__":
    draw()
