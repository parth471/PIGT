"""Publication panels and portable long tables for Milestone 6."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as md
import numpy as np
import pandas as pd

NAMES = ["Persistence","Ridge","GRU","DLinear","STGCN","PIGT v3"]
COLORS = ["#697687","#a37212","#347aaa","#885699","#008474","#c33e24"]
LABELS = ["SST (°C)","Salinity (10⁻³)","East current (m/s)","North current (m/s)",
          "Wave height (m)","Wind speed (m/s)","Direction (°)","Pressure (hPa)"]
TITLES = [
    "Eight-target skill across 2024",
    "Physical errors by target  •  pooled 2024",
    "Equal-fold and pooled skill",
    "PIGT v3 advantage  •  paired 95% intervals",
    "Daily normalized MAE  •  trailing seven days within fold",
    "How salinity changes pooled skill",
    "Fold ranges and equal-fold means",
    "Measured computation across three folds",
    "Block sensitivity  •  pooled interval widths"]
SOURCES = ["aggregate_skill","model_metrics","aggregate_skill","bootstrap_intervals",
           "daily_errors","salinity_sensitivity","fold_stability","computational_efficiency",
           "bootstrap_intervals"]


def figures(data,folder):
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
        "axes.edgecolor":"#b6c6d0","axes.titleweight":"bold","text.color":"#183249",
        "axes.axisbelow":True,"grid.color":"#dbe3e9","pdf.fonttype":42,"svg.fonttype":"none",
        "svg.hashsalt":"phase5"})
    def panel(i,n=1,k=1,size=(8,4)):
        fig,axes = plt.subplots(n,k,figsize=size,layout="constrained",squeeze=False)
        fig.suptitle(TITLES[i-1],fontsize=14,weight="bold")
        for ax in axes.flat:
            ax.grid(axis="y",lw=.65)
        return fig,axes.ravel()

    def export(fig,i):
        for ext in ("png","svg","pdf"):
            meta = {"CreationDate":None} if ext=="pdf" else {"Date":None} if ext=="svg" else {}
            fig.savefig(folder/f"figure_{i:02}.{ext}",dpi=320,metadata=meta)
        plt.close(fig)

    a = data["aggregate_skill"]
    folds = ["F1","F2","F3"]
    pool = a[a.scope=="pooled"]
    fig,(ax,) = panel(1)
    for m,c,label,marker in zip(pool.model,COLORS,NAMES,"os^DvP"):
        ax.plot(["Jan–Apr","May–Aug","Sep–Dec"],
                a[a.scope.isin(folds)&(a.model==m)].all_pct,marker=marker,
                label=label,color=c,lw=2)
    ax.legend(loc="center left",bbox_to_anchor=(1,.5),frameon=False)
    ax.set_ylabel("MAE skill (%)")
    export(fig,1)

    fig,axes = panel(2,2,4,(12,6))
    t = data["model_metrics"]
    for j,(ax,(_,g)) in enumerate(zip(axes,t[t.scope=="pooled"].groupby("target",sort=False))):
        ax.set_title(LABELS[j],fontsize=10)
        ax.grid(False)
        ax.grid(axis="x")
        ax.hlines(range(6),g.mae,g.rmse,color=COLORS,lw=2)
        for field,mark in [("mae","o"),("rmse","|")]:
            ax.scatter(g[field],range(6),c=COLORS,marker=mark,label=field.upper(),
                       s=80 if mark=="|" else 28)
        ax.set_yticks(range(6),NAMES if j%4==0 else [""]*6)
        ax.set_ylim(5.6,-.6)
        ax.locator_params(axis="x",nbins=4)
    axes[0].legend(loc="upper center",bbox_to_anchor=(.5,1.32),ncol=2,frameon=False)
    export(fig,2)

    for i,x,y,labels in [(3,a[a.scope=="macro"].all_pct,pool.all_pct,["Macro","Pooled"]),
                         (6,pool.all_pct,pool.without_pct,["Eight targets","Without salinity"])]:
        fig,(ax,) = panel(i)
        for offset,v,label,c in zip([-.19,.19],[x,y],labels,[COLORS[2],COLORS[-1]]):
            bars = ax.bar(np.arange(6)+offset,v,.37,label=label,color=c)
            ax.bar_label(bars,fmt="%.2f",fontsize=8,padding=3)
        ax.set_xticks(range(6),NAMES)
        ax.set_ylabel("MAE skill (%)")
        ax.set_ylim(0,14)
        ax.legend(frameon=False)
        export(fig,i)

    ci = data["bootstrap_intervals"]
    ci = ci[(ci.family=="skill")&(ci.scope=="pooled")]
    for i in [4,9]:
        fig,axes = panel(i,1,2,(10,4))
        for ax,(t,g) in zip(axes,ci.groupby("target",sort=False)):
            ax.set_title(t.replace("_"," ").capitalize()+" targets" if t=="all" else "Without salinity")
            ax.grid(False)
            ax.grid(axis="x")
            ax.set_yticks(range(5),NAMES[:-1])
            ax.invert_yaxis()
            g7 = g[g.block==7]
            if i==4:
                ax.axvline(0,c="#59656e",ls="--",lw=1)
                ax.hlines(range(5),g7.effect_lower,g7.effect_upper,color=COLORS[:-1],lw=2)
                ax.scatter(g7.effect,range(5),c=COLORS[:-1],zorder=3)
                ax.set_xlabel("PIGT minus baseline skill (pp)")
            else:
                for b,dy,c in [(7,-.18,COLORS[2]),(14,.18,COLORS[-1])]:
                    v = g[g.block==b]
                    ax.barh(np.arange(5)+dy,v.effect_upper-v.effect_lower,.35,
                            color=c,label=f"{b} days")
                ax.set_xlabel("95% interval width (pp)")
        if i==9:
            axes[-1].legend(loc="upper left",bbox_to_anchor=(1,1),frameon=False)
        export(fig,i)

    fig,axes = panel(5,3,2,(11,7))
    for ax,(m,g),label,c in zip(axes,data["daily_errors"].groupby("model",sort=False),NAMES,COLORS):
        ax.set_title(label,loc="left",fontsize=10,color=c)
        for _,v in g.groupby("fold"):
            dates = pd.to_datetime(v.date)
            ax.plot(dates,v.normalized_error_pct,c=c,lw=.5,alpha=.32)
            ax.plot(dates,v.normalized_error_pct.rolling(7,min_periods=1).mean(),c=c,lw=1.4)
        ax.axhline(100,c="#525f69",lw=.7,ls="--")
        ax.set_xlim(pd.Timestamp("2024-01-01"),pd.Timestamp("2024-12-31"))
        ax.xaxis.set_major_locator(md.MonthLocator(bymonth=range(1,13,2)))
        ax.xaxis.set_major_formatter(md.DateFormatter("%b"))
    top = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(0,top)
    fig.supylabel("Error / fold persistence MAE (%)",fontsize=10)
    export(fig,5)

    fig,axes = panel(7,1,2,(10,4))
    s = data["fold_stability"]
    for ax,t in zip(axes,["all","without_salinity"]):
        g = s[s.target==t]
        ax.set_title("Eight targets" if t=="all" else "Without salinity")
        ax.hlines(range(6),g.low,g.high,color=COLORS,lw=2)
        ax.scatter(g[folds].mean(axis=1),range(6),c=COLORS,zorder=3)
        ax.set_yticks(range(6),NAMES)
        ax.invert_yaxis()
        ax.set_xlabel("Skill (%)")
        ax.set_xlim(-.5,13)
    export(fig,7)

    fig,axes = panel(8,1,3,(11,4))
    comp = data["computational_efficiency"].groupby("model",sort=False)
    for ax,v,label in zip(axes,[comp.epoch_s.sum(min_count=1)/60,comp.outer_window_s.sum(),
                              comp.allocated_MiB.max()],["Epochs incl. validation (min)",
                              "Outer export window (s)","Peak GPU allocation (MiB)"]):
        ax.barh(range(6),v,color=COLORS)
        for j,x in enumerate(v):
            ax.text(0 if pd.isna(x) else x,j,"  —" if pd.isna(x) else f"  {x:.1f}",va="center")
        ax.set_xlim(0,v.max()*1.4)
        ax.set_yticks(range(6),NAMES if ax==axes[0] else [""]*6)
        ax.invert_yaxis()
        ax.set_title(label,fontsize=10)
    export(fig,8)


def render(df,latex=False):
    if latex and "restored_epoch" in df and "parameters" in df:
        return "\n".join(render(df.iloc[:,[0,1,*cols]],True)
                         for cols in (range(2,8),range(8,12),range(12,len(df.columns))))
    if latex and "effect_excludes_zero" in df:
        df = df.rename(columns={"effect_excludes_zero":"excl. 0","effect_lower":"lower",
                                "effect_upper":"upper","effect_se":"SE"})
    def fmt(v):
        if pd.isna(v):
            return "--"
        if isinstance(v,float):
            return f"{v:.5g}"
        return str(v)
    rows = [list(df.columns)]+[list(map(fmt,r)) for r in df.itertuples(index=False,name=None)]
    if latex:
        lines = [" & ".join(row).replace("_",r"\_")+r" \\" for row in rows]
        return "\n".join([r"\begingroup\scriptsize\setlength{\tabcolsep}{2pt}",
            r"\begin{longtable}{"+len(df.columns)*"l}",r"\toprule",lines[0],
            r"\midrule\endhead",*lines[1:],r"\bottomrule\end{longtable}\endgroup"])+"\n"
    rows.insert(1,["---"]*len(df.columns))
    return "\n".join("| "+" | ".join(row)+" |" for row in rows)+"\n"


def publish(data,out):
    figs,tables = out/"figures",out/"tables"
    figs.mkdir(exist_ok=True)
    tables.mkdir(exist_ok=True)
    figures(data,figs)
    index = ["# Temporal figures and tables","",
        "Figure 5 shows raw days in pale lines and trailing averages in solid lines. "
        "Dashes in Figure 8 denote unavailable or inapplicable measures.",""]
    for i,(title,key) in enumerate(zip(TITLES,SOURCES),1):
        links = " · ".join(f"[{ext}](figures/figure_{i:02}.{ext})" for ext in ("png","pdf","svg"))
        index.append(f"{i}. {title} — {links} · [{key}](tables/{key}.csv)")
    index += ["","## Tables","","LaTeX fragments use longtable and booktabs. Use landscape for wide tables. "
              "CSV retains full precision. Typeset values use five significant digits.",""]
    for key,df in data.items():
        df.to_csv(tables/(key+".csv"),index=False)
        for ext in ["tex","md"]:
            (tables/(key+"."+ext)).write_text(render(df,ext=="tex"),encoding="utf8")
        index.append("- "+key+" — "+" · ".join(f"[{ext}](tables/{key}.{ext})" for ext in ["csv","md","tex"]))
    (out/"figure_table_index.md").write_text("\n".join(index)+"\n",encoding="utf8")
