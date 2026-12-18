"""Phase 6 Milestone 6 figure and table builder from frozen saved outputs."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from . import phase6_spatial as s
from . import phase6_extremes as e
from . import phase6_resolution as h
from .phase5_queue import read,sha,require,ROOT

DEST=s.DEST
FIG=DEST/"figures"
TAB=DEST/"tables"
TAG="Descriptive unless explicitly labeled inference"
MODELCOLOR=dict(persistence="#667788",ridge="#d59500",gru="#2682ad",
                dlinear="#8756a0",stgcn="#00826e",pigt_v3="#c74332")
MODELNAME=dict(persistence="Persistence",ridge="Ridge",gru="GRU",
               dlinear="DLinear",stgcn="STGCN",pigt_v3="PIGT v3")
TARGETS=s.TARGETS
LABELS=["SST (°C)","Salinity (10⁻³)","East current (m/s)","North current (m/s)",
        "Wave height (m)","Wind speed (m/s)","Wind direction (°)","Pressure (hPa)"]
REGIONS=s.REGIONS
LEVELS=["shallow","deeper","south","north","west","east"]
OLD_INV=DEST/"statistical_analysis_inventory.json"
HI_INV=h.DEST/"reproducibility_inventory.json"


def verify():
    h.verify_original()
    inv=read(OLD_INV)
    for k in ("inputs","counts","outputs"):s.p.a.validate_files(inv[k])
    hi=read(HI_INV)
    s.p.a.validate_files(hi["original"]+hi["outputs"]+[hi["config"],hi["implementation"]])
    # Validate preserved Milestones 1-4 outputs and consumed analysis products.
    for name,keys in [("spatial_analysis_inventory.json",("arrays","outputs","inputs")),
                       ("extreme_analysis_inventory.json",("arrays","outputs","inputs"))]:
        prior=read(DEST/name)
        s.p.a.validate_files(sum((prior[k] for k in keys),[]))
    # Frozen protocol files and all stored source tables consumed downstream.
    for name in ("spatial_regions.csv","extreme_event_definitions.json","extreme_threshold_inventory.json",
                 "statistical_analysis_config.json","regional_bootstrap_intervals.csv",
                 "regional_significance.csv","aggregate_skill_significance.csv",
                 "extreme_bootstrap_intervals.csv","extreme_significance.csv","detection_significance.csv",
                 "statistical_sensitivity.csv","extreme_threshold_sensitivity.csv"):
        if not (DEST/name).is_file(): raise FileNotFoundError(DEST/name)
    return inv,hi


def source_tables():
    x=pd.read_csv(DEST/"regional_model_metrics.csv")
    agg=pd.read_csv(DEST/"regional_aggregate_skill.csv")
    sal=pd.read_csv(DEST/"regional_salinity_sensitivity.csv")
    compmet=pd.read_csv(DEST/"compound_event_metrics.csv")
    thr=pd.read_csv(DEST/"extreme_threshold_sensitivity.csv")
    regboot=pd.read_csv(DEST/"regional_bootstrap_intervals.csv")
    stat_sens=pd.read_csv(DEST/"statistical_sensitivity.csv")
    regsupport=pd.read_csv(DEST/"regional_support.csv")
    spatialmetrics=pd.read_csv(DEST/"spatial_model_metrics.csv")
    comp=pd.read_csv(DEST/"spatial_model_comparisons.csv")
    event=pd.read_csv(DEST/"extreme_event_model_metrics.csv")
    detect=pd.read_csv(DEST/"extreme_event_detection_metrics.csv")
    support=pd.read_csv(DEST/"event_support_summary.csv")
    primary=pd.read_csv(DEST/"aggregate_skill_significance.csv")
    sig=pd.read_csv(DEST/"regional_significance.csv")
    extsig=pd.read_csv(DEST/"extreme_significance.csv")
    detsig=pd.read_csv(DEST/"detection_significance.csv")
    hi=pd.read_csv(h.DEST/"high_resolution_significance.csv")
    sens=pd.read_csv(h.DEST/"resolution_comparison.csv")
    return locals()


def tables(src):
    d=src
    return {
      "geographic_support":d["regsupport"], "regional_eight_target_skill":d["agg"],
      "regional_seven_target_skill":d["sal"], "target_performance":d["spatialmetrics"],
      "geographic_win_coverage":d["comp"], "extreme_event_support":d["support"],
      "event_forecasting":d["event"], "event_detection":d["detect"],
      "compound_event_performance":d["compmet"],
      "primary_reliability":pd.concat([d["sig"],d["primary"],d["extsig"],d["detsig"]],ignore_index=True),
      "posthoc_high_resolution":d["hi"], "block_sensitivity":d["stat_sens"],
      "threshold_sensitivity":d["thr"],
      "scientific_limitations":pd.DataFrame([["Scope","Single-seed Tier B evaluation; no multi-seed uncertainty estimates"],["Training dependence","Overlapping expanding-window folds are not independent training experiments"],["Forecast use","Retrospective rather than operational forecasting"],["Temporal validation","No untouched post-2024 holdout"],["Cross-phase comparison","Configuration B preprocessing and spatial coverage differ from Phase 4"],["Aggregate conclusion","PIGT aggregate advantage depends on salinity inclusion; seven-target regional aggregate does not show universal superiority"],["Spatial inference","Grid cells and contiguous event episodes are dependent and not independent replicates"],["Event attribution","Distributional thresholds do not establish cyclones or marine heatwaves"]],columns=["limitation","disclosure"]),
      "phase7_priorities":pd.DataFrame([["Salinity","Assess spatial mechanisms and independent-period robustness"],["SST","Evaluate heat extremes with longer climatology and untouched dates"],["Currents","Improve shallow and strong-current reliability"],["Waves and wind","Address event-dependent wave, wind and direction errors"],["Pressure","Audit atmospheric field limitations"],["Validation","Use multiple seeds and an untouched later temporal period"],["Operational","Record issue-time input availability before operational claims"]],columns=["priority","recommended_research"])}

def csv_text(df):
    return df.to_csv(index=False,na_rep="NA",float_format="%.10g")


def markdown(df):
    view=df.copy()
    view=view.replace({np.nan:"NA"})
    cols=list(view.columns)
    rows=[cols]+[[str(x) for x in row] for row in view.itertuples(index=False,name=None)]
    widths=[max(len(str(row[i])) for row in rows) for i in range(len(cols))]
    def line(row):
        return "| "+" | ".join(str(v) for v in row)+" |"
    return "\n".join([line(rows[0]),line(["-"*max(3,w) for w in widths]),
                       *[line(x) for x in rows[1:]]])+"\n"


def _tex_escape(value):
    mapping={"\\":r"\textbackslash{}","&":r"\&","%":r"\%","$":r"\$","#":r"\#","_":r"\_","{":r"\{","}":r"\}"}
    return "".join(mapping.get(ch,ch) for ch in str(value))


def latex(df):
    short=df.copy()
    if len(short)>250:
        short=short.head(250)
        note="\n% Preview truncated to 250 rows. Full data are in companion CSV and Markdown.\n"
    else: note=""
    cols=len(short.columns)
    spec="l"*cols
    rows=[list(short.columns)]+[["--" if pd.isna(x) else f"{x:.5g}" if isinstance(x,(float,np.floating)) else str(x) for x in row] for row in short.itertuples(index=False,name=None)]
    vals=[" & ".join(_tex_escape(x) for x in row)+r" \\" for row in rows]
    return "\n".join([r"\begingroup\scriptsize",r"\begin{longtable}{"+spec+"}",r"\toprule",vals[0],r"\midrule\endhead",*vals[1:],r"\bottomrule\end{longtable}",r"\endgroup"])+note

def write_tables(data):
    TAB.mkdir(exist_ok=True)
    for name,df in data.items():
        if name=="table_manifest":continue
        for ext,content in [("csv",csv_text(df)),("md",markdown(df)),("tex",latex(df))]:
            (TAB/(name+"."+ext)).write_text(content,encoding="utf8")
    return sorted(TAB.glob("*"))


FIGURE_NAMES = [
'01_domain_coverage','02_geographic_partitions','03_regional_skill','04_target_error_maps',
'05_salinity_sst_maps','06_salinity_sensitivity','07_regional_confidence_intervals',
'08_extreme_skill','09_detection_csi','10_compound_exposure','11_threshold_sensitivity',
'12_shallow_current','13_spatial_temporal_consistency','14_bootstrap_resolution_POSTHOC']

def _save(fig,name):
    FIG.mkdir(parents=True,exist_ok=True)
    paths=[]
    for ext in ('png','pdf','svg'):
        f=FIG/f'{name}.{ext}'
        fig.savefig(f,dpi=350,bbox_inches='tight',facecolor='white')
        paths.append(f)
    plt.close(fig)
    return paths

def _map(ax, vals, title, cmap='coolwarm',vmin=None,vmax=None):
    # Grid coordinates are retained at native resolution; missing cells stay blank.
    st=np.load('data/phase6/spatial/static.npy',mmap_mode='r')
    nodes=np.load('data/phase6/spatial/nodes.npy',mmap_mode='r')
    z=np.full((121,121),np.nan,dtype=float)
    for i,n in enumerate(nodes):
        lat,lon=st[i,1],st[i,2]
        iy=int(round((lat-10)*12)); ix=int(round((lon-80)*12))
        if 0<=iy<121 and 0<=ix<121:z[iy,ix]=vals[i]
    im=ax.imshow(z,origin='lower',extent=(80-1/24,90+1/24,10-1/24,20+1/24),
      interpolation='none',cmap=cmap,vmin=vmin,vmax=vmax,aspect='equal')
    unit='Depth (m)' if 'Bathymetry' in title else ('MAE difference (native target units)' if 'difference' in title or 'improvement' in title else 'Partition indicator')
    for key,u in [('SST','?C'),('Salinity','10??'),('current','m/s'),('wave','m'),('wind','m/s'),('direction','?'),('pressure','hPa')]:
        if key.lower() in title.lower() and ('difference' in title.lower() or 'improvement' in title.lower()): unit=f'MAE difference ({u})'
    ax.figure.colorbar(im,ax=ax,fraction=.046,pad=.03,label=unit)
    ax.set(xlim=(80,90),ylim=(10,20),xlabel='Longitude (?E)',ylabel='Latitude (?N)',title=title)

def generate_figures(src):
    out=[]; colors=[MODELCOLOR[x] for x in s.MODELS]
    st=np.load('data/phase6/spatial/static.npy',mmap_mode='r'); nodes=np.load('data/phase6/spatial/nodes.npy',mmap_mode='r')
    # domain bathymetry and node footprint
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    _map(axs[0],st[:,0],'Bathymetry at retained ocean nodes','viridis')
    axs[0].collections[0].colorbar if axs[0].collections else None
    axs[0].text(.02,.02,'Retained ocean nodes only; no coastline geometry',transform=axs[0].transAxes,fontsize=8)
    # Reconstruct wet support from frozen Phase 5 source metadata; retained nodes are a subset.
    spatial_sources=np.load('data/phase5/B/sources.npz',allow_pickle=False); wet_ids=spatial_sources['nodes']; retained=set(map(int,nodes))
    coverage=np.zeros(121*121,dtype=np.uint8)
    coverage[wet_ids]=1
    coverage[np.array([int(i) for i in wet_ids if int(i) in retained],dtype=int)]=2
    coverage=coverage.reshape(121,121)
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    axs[1].imshow(coverage,origin='lower',extent=(80-1/24,90+1/24,10-1/24,20+1/24),interpolation='none',cmap=ListedColormap(['#d9d9d9','#e69f00','#0072b2']),norm=BoundaryNorm([-.5,.5,1.5,2.5],3),aspect='equal')
    axs[1].set(xlim=(80,90),ylim=(10,20),xlabel='Longitude (?E)',ylabel='Latitude (?N)',title='Ocean and retained-node support')
    axs[1].legend(handles=[Patch(color='#0072b2',label='Retained ocean nodes'),Patch(color='#e69f00',label='Excluded wet cells'),Patch(color='#d9d9d9',label='Non-water cells')],loc='lower left',fontsize=8,frameon=True)
    axs[1].text(.02,.98,'Source wet mask from frozen Phase 5 spatial metadata',transform=axs[1].transAxes,va='top',fontsize=7)
    out+=_save(fig,'01_domain_coverage')
    # frozen partitions, boundaries by physical criteria
    fig,axs=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    for ax,(title,v) in zip(axs.flat,[('Shallow: depth ?200 m',st[:,0]<=200),('Deeper: depth >200 m',st[:,0]>200),('South: <15?N',st[:,1]<15),('North: ?15?N',st[:,1]>=15),('West: <85?E',st[:,2]<85),('East: ?85?E',st[:,2]>=85)]):_map(ax,v.astype(float),title,'viridis',0,1)
    out+=_save(fig,'02_geographic_partitions')
    # 3. aggregate region/model, pooled rows
    agg=src['agg']; q=agg[(agg.scope=='pooled')&(agg.weight=='cosine')]
    fig,ax=plt.subplots(figsize=(11,5)); regs=list(dict.fromkeys(q.region)); xx=np.arange(len(regs)); width=.13
    for j,m in enumerate(s.MODELS):
        z=q[q.model==m].set_index('region').reindex(regs); ax.bar(xx+(j-2.5)*width,z.all_pct,width,label=MODELNAME[m],color=MODELCOLOR[m])
    ax.set(xticks=xx,xticklabels=regs,ylabel='Persistence-relative aggregate skill (%)',title='Regional eight-target aggregate skill (pooled)');ax.axhline(0,color='black',lw=.7);ax.legend(ncol=3,frameon=False)
    out+=_save(fig,'03_regional_skill')
    # maps
    pp=np.load('data/phase6/spatial/pooled_pigt_v3.npy',mmap_mode='r'); ss=np.load('data/phase6/spatial/pooled_stgcn.npy',mmap_mode='r')
    fig,axs=plt.subplots(2,4,figsize=(14,7),constrained_layout=True)
    for k,ax in enumerate(axs.flat):
        # columns 0/1 of node metric arrays are MAE/RMSE; difference PIGT minus STGCN
        v=pp[:,k,0]-ss[:,k,0]; lim=np.nanpercentile(np.abs(v),98)
        _map(ax,v,f'{LABELS[k]}: PIGT ? STGCN MAE','coolwarm',-lim,lim)
    out+=_save(fig,'04_target_error_maps')
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
    for ax,k,name in zip(axs,[1,0],['Salinity','SST']):
        # Improvement positive means STGCN error minus PIGT error.
        _map(ax,ss[:,k,0]-pp[:,k,0],f'{name}: STGCN ? PIGT MAE improvement','viridis')
    out+=_save(fig,'05_salinity_sst_maps')
    # six salinity sensitivity
    sens=pd.read_csv(DEST/'regional_salinity_sensitivity.csv'); sens=sens[(sens.scope=='pooled')&(sens.weight=='cosine')]
    fig,ax=plt.subplots(figsize=(9,4.5)); rr=list(dict.fromkeys(sens.region)); x=np.arange(len(rr));w=.36
    for j,col in enumerate(['all_pct','without_pct']):
        vals=sens[sens.model=='pigt_v3'].set_index('region').reindex(rr)[col]
        ax.bar(x+(j-.5)*w,vals,w,label=['Eight targets','Excluding salinity'][j],color=['#377eb8','#e69f00'][j])
    ax.set(xticks=x,xticklabels=rr,ylabel='Persistence-relative aggregate skill (%)',title='Geographic advantage with and without salinity');ax.legend(frameon=False)
    out+=_save(fig,'06_salinity_sensitivity')
    # forest PIGT vs STGCN primary marginal CI, label significance separately
    ci=pd.read_csv(DEST/'aggregate_skill_significance.csv'); ci=ci[(ci.scope=='pooled')&(ci.weight=='cosine')&(ci.baseline=='stgcn')]
    ci=ci[ci.endpoint.isin(['all','without_salinity'])].copy(); ci['label']=ci.region+' | '+ci.endpoint.replace({'all':'8 targets','without_salinity':'7 targets'})
    fig,ax=plt.subplots(figsize=(9,6)); y=np.arange(len(ci)); ax.errorbar(ci.effect,y,xerr=[ci.effect-ci.lower,ci.upper-ci.effect],fmt='o',color='#333333',capsize=3)
    ax.axvline(0,color='#999999',lw=1);ax.set(yticks=y,yticklabels=ci.label,xlabel='PIGT ? STGCN aggregate skill (percentage points)',title='Marginal 95% CIs; Holm decisions reported separately')
    for yi,(_,row) in zip(y,ci.iterrows()): ax.text(ax.get_xlim()[1],yi,str(row.decision),va='center',fontsize=7)
    out+=_save(fig,'07_regional_confidence_intervals')
    # event skill heatmap from pooled event rows
    ev=pd.read_csv(DEST/'extreme_event_model_metrics.csv'); ev=ev[(ev.scope=='pooled')&(ev.level=='primary')&(ev.weight=='cosine')&(ev.condition=='event')&(ev.region=='domain')]
    fig,ax=plt.subplots(figsize=(11,5)); piv=ev.pivot_table(index='event',columns='model',values='skill_pct'); piv=piv.reindex(columns=s.MODELS)
    im=ax.imshow(piv.to_numpy(),aspect='auto',cmap='coolwarm',vmin=-50,vmax=50);ax.set(xticks=np.arange(len(piv.columns)),xticklabels=[MODELNAME[x] for x in piv.columns],yticks=np.arange(len(piv.index)),yticklabels=piv.index,title='Event-conditioned persistence-relative skill (domain, pooled)',xlabel='Model',ylabel='Frozen event category');fig.colorbar(im,ax=ax,label='Skill (%)');out+=_save(fig,'08_extreme_skill')
    det=pd.read_csv(DEST/'extreme_event_detection_metrics.csv');det=det[(det.scope=='pooled')&(det.level=='primary')&(det.weight=='cosine')&(det.region=='domain')]
    fig,ax=plt.subplots(figsize=(11,5));pv=det.pivot_table(index='event',columns='model',values='csi');pv=pv.reindex(columns=s.MODELS);im=ax.imshow(pv.to_numpy(),aspect='auto',vmin=0,vmax=1,cmap='viridis');ax.set(xticks=np.arange(len(pv.columns)),xticklabels=[MODELNAME[x] for x in pv.columns],yticks=np.arange(len(pv.index)),yticklabels=pv.index,title='Event detection critical success index (pooled)',xlabel='Model',ylabel='Frozen event definition');fig.colorbar(im,ax=ax,label='CSI');out+=_save(fig,'09_detection_csi')
    comp=pd.read_csv(DEST/'compound_event_metrics.csv'); comp=comp[(comp.scope=='pooled')&(comp.level=='primary')&(comp.weight=='cosine')&(comp.region=='domain')&(comp.event=='compound')&(comp.condition=='event')&(comp.target=='wind_speed')]
    sup=pd.read_csv(DEST/'event_support_summary.csv'); cs=sup[(sup.fold=='F1')&(sup.region=='domain')&(sup.event=='compound')]
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True);z=comp.groupby('model').mae.mean().reindex(s.MODELS);axs[0].bar(range(len(z)),z,color=colors);axs[0].set(xticks=range(len(z)),xticklabels=[MODELNAME[x] for x in z.index],ylabel='Wind speed MAE (m/s)',title='Compound-event wind-speed error')
    if len(cs):axs[1].bar(cs.fold,cs.event_node_days,color='#377eb8');axs[1].set(ylabel='Compound-event node-days',title='Temporal exposure (pooled)')
    out+=_save(fig,'10_compound_exposure')
    th=pd.read_csv(DEST/'extreme_threshold_sensitivity.csv');th=th[(th.scope=='pooled')&(th.weight=='cosine')&(th.region=='domain')&(th.model=='pigt_v3')]
    fig,ax=plt.subplots(figsize=(12,5));pv=th.pivot_table(index='event',columns='level',values='mae_event');pv=pv.reindex(columns=['broad','primary','strict']);im=ax.imshow(pv.to_numpy(),aspect='auto',cmap='coolwarm',vmin=-50,vmax=50);ax.set(xticks=range(len(pv.columns)),xticklabels=pv.columns,yticks=range(len(pv.index)),yticklabels=pv.index,title='Frozen threshold sensitivity: PIGT event-conditioned MAE',xlabel='Threshold configuration',ylabel='Event');fig.colorbar(im,ax=ax,label='MAE (native target units)');out+=_save(fig,'11_threshold_sensitivity')
    curr=pd.read_csv(DEST/'regional_model_metrics.csv');curr=curr[(curr.scope=='pooled')&(curr.weight=='cosine')&(curr.region=='shallow')&(curr.target.isin(['u_current','v_current']))]
    fig,ax=plt.subplots(figsize=(10,4.5));z=curr.groupby(['model','target']).mae.mean().unstack(0).reindex(index=['u_current','v_current']);z.plot(kind='bar',ax=ax,color=colors);ax.set(ylabel='Node-mean MAE (m/s)',title='Shallow-water current component errors',xlabel='Target');ax.legend(title='Model',frameon=False);out+=_save(fig,'12_shallow_current')
    stab=pd.read_csv(DEST/'spatial_fold_stability.csv'); stab=stab[(stab.region=='domain')&(stab.baseline=='stgcn')]
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for target in ['sst','salinity','u_current','v_current','swh','wind_speed','wind_direction','pressure']:
        z=stab[stab.target==target]
        if len(z): axs[0].plot(['F1','F2','F3'],z[['F1','F2','F3']].iloc[0].to_numpy(),marker='o',label=target)
    axs[0].set(title='PIGT advantage over STGCN by fold',ylabel='Area-weighted win fraction',xlabel='Temporal fold');axs[0].legend(ncol=2,fontsize=7,frameon=False)
    delta=np.load('data/phase6/spatial/pooled_delta_stgcn.npy',mmap_mode='r');_map(axs[1],delta[:,0,0],'PIGT ? STGCN MAE difference: SST','coolwarm')
    out+=_save(fig,'13_spatial_temporal_consistency')
    # post hoc 5k vs 50k
    res=pd.read_csv(h.DEST/'resolution_comparison.csv');res=res[res.analysis.str.contains('post hoc',case=False,na=False)]
    fig,ax=plt.subplots(figsize=(10,4.5)); summary=res.groupby('family').agg(new_PIGT=('new_PIGT','sum'),lost=('lost','sum'));summary[['new_PIGT','lost']].plot(kind='bar',stacked=True,ax=ax,color=['#009e73','#d55e00']);ax.set(title='POST HOC: Holm decisions newly resolved at 50,000 draws',ylabel='Hypotheses',xlabel='Original frozen family');ax.legend(['New PIGT rejections','PIGT rejections no longer supported'],frameon=False)
    out+=_save(fig,'14_bootstrap_resolution_POSTHOC')
    return out








def build():
    verify()
    data=source_tables()
    made_figs=generate_figures(data)
    made_tables=write_tables(tables(data))
    lines=["# Phase 6 Milestone 6 figure and table index","",
      "All figures are descriptive unless their panel explicitly reports preregistered inference. Geographic panels plot retained nodes at native grid locations; no error interpolation or coastline geometry is used.",
      "The original 5,000-repetition intervals and Holm decisions are preregistered results. Marginal confidence intervals do not encode the Holm decision. Every 50,000-repetition panel/table is explicitly post hoc and is not confirmatory.",""]
    captions=["Study domain bathymetry and retained-node coverage (depth in metres; coverage panel separates retained ocean, excluded wet cells and non-water cells).",
      "Frozen depth, latitude and longitude partitions.","Pooled area-weighted eight-target aggregate persistence-relative skill.",
      "PIGT minus STGCN node-level MAE by target; negative values favor PIGT.","STGCN minus PIGT MAE for salinity and SST; positive values favor PIGT.",
      "Eight-target aggregate skill compared with the aggregate excluding salinity.","Marginal 95% intervals for pooled regional aggregate skill difference; Holm-adjusted decision is not encoded by interval overlap.",
      "Pooled event-conditioned skill across model/event combinations.","Pooled event detection CSI; missing/undefined entries remain blank.",
      "Compound-event wind-speed error and event exposure; distributional events are not independently attributed cyclones.",
      "PIGT event MAE across broad, primary and strict frozen thresholds.","Shallow-water current component errors in m/s.","Fold-wise win-area consistency and a descriptive spatial SST difference map.",
      "POST HOC comparison of decision outcomes between 5,000 and 50,000 bootstrap repetitions; not a preregistered confirmatory result."]
    lines += [f"## Figures\n"]
    for i,(name,cap) in enumerate(zip(FIGURE_NAMES,captions),1):
        lines += [f"{i}. **{name.replace('_',' ').title()}.** {cap} Files: `{name}` in PNG, PDF and SVG."]
    lines += ["","## Tables","","Each table is exported as CSV, Markdown and LaTeX under `tables/`."]
    for f in made_tables:
        if f.suffix=='.csv':lines.append(f"- `{f.stem}`")
    lines += ["","## Scientific safeguards","","- Spatial maps and regional differences are descriptive; cells and episodes are not treated as independent samples.",
      "- Original preregistered 5,000-repetition findings remain primary. The Holm-family resolution limitation is disclosed in the statistical report.",
      "- 50,000-repetition analyses are labeled post hoc and sensitivity-only.",
      "- No universal PIGT superiority claim is made. Salinity influences aggregate comparisons; wind direction remains difficult.",
      "- Retrospective, single-seed evaluation; no ensembles, multi-seed uncertainty or untouched post-2024 temporal holdout.",
      "- Phase 4 comparisons are not attributed solely to temporal generalization because preprocessing and spatial coverage differ.",""]
    (DEST/'figure_table_index.md').write_text("\n".join(lines),encoding='utf8')
    summary="""# Phase 6 Milestone 6 summary

Generated 14 publication figures in PNG (350 dpi), PDF and SVG, plus 15 publication tables in CSV, Markdown and LaTeX. All values come from frozen Phase 6 numerical outputs; no training, bootstrap inference, or hypothesis testing was rerun.

Primary inference uses the preregistered 5,000-repetition analysis. The separate 50,000-repetition resolution figures and tables are marked post hoc. Geographic displays use retained node coordinates without interpolation or fabricated shoreline geometry.

PIGT's pooled eight-target result is not universal: salinity exclusion and target/regional heterogeneity materially affect conclusions. Single-seed retrospective scope, overlapping expanding-window folds, no ensemble, no multi-seed uncertainty, and no untouched post-2024 holdout remain limitations. See `figure_table_index.md` and the preceding milestone reports for scientific detail.
"""
    (DEST/'visualization_summary.md').write_text(summary,encoding='utf8')
    # inventory hashes all generated outputs but excludes this inventory itself.
    files=made_figs+made_tables+[DEST/'figure_table_index.md',DEST/'visualization_summary.md']
    inv={"source":"existing saved Phase 6 outputs only","verified_before_generation":True,
      "bootstrap_inference_rerun":False,"figures":len(FIGURE_NAMES),"figure_formats":["png","pdf","svg"],
      "raster_dpi":350,"tables":len(made_tables)//3,"table_formats":["csv","md","tex"],
      "outputs":[{"path":str(f.relative_to(ROOT)),"bytes":f.stat().st_size,"sha256":sha(f)} for f in sorted(files)],
      "posthoc_label":"50,000-repetition results are sensitivity-only and post hoc"}
    (DEST/'visualization_inventory.json').write_text(json.dumps(inv,indent=2),encoding='utf8')
    (DEST/'MILESTONE_6_SUMMARY.md').write_text(summary+"\n## Verification\n\nAll source inventories were verified before generation. Figure/table checksums and byte sizes are recorded in `visualization_inventory.json`. Automated regression tests validate artifact formats, deterministic table serialization and numerical source agreement.\n",encoding='utf8')
    return inv

if __name__ == '__main__':
    print(json.dumps(build(),indent=2))

