"""Generate and verify the seven-strategy publication panels from CSV files."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from . import phase8_evaluate as e
D=e.ROOT/'evaluation_7'
os.environ['MPLCONFIGDIR']=str((e.ROOT/'mpl').resolve())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

colors={'persistence':'#596276','ridge':'#8b53a2','stgcn':'#007c76','pigt_v3':'#cf481d'}
labels={'persistence':'Persistence','ridge':'Ridge','stgcn':'STGCN','pigt_v3':'PIGT v3'}
metrics=['SST (°C)','Salinity (10⁻³)','Eastward current (m/s)','Northward current (m/s)',
         'Significant wave height (m)','Wind speed (m/s)','Wind direction (°)','Pressure (hPa)']
style={'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
       'axes.edgecolor':'#bdcbd3','axes.titlelocation':'left','axes.titleweight':'bold',
       'axes.titlepad':9,'axes.labelcolor':'#304157','text.color':'#192d40',
       'xtick.color':'#445566','ytick.color':'#445566','ytick.major.size':0,
       'axes.axisbelow':True,'grid.color':'#dce4e8','pdf.fonttype':42}


def save(fig,name,check):
    from io import BytesIO
    from PIL import Image
    buf=BytesIO()
    fig.savefig(buf,format='png',dpi=180)
    file=D/(name+'.png')
    if check:
        buf.seek(0)
        np.testing.assert_array_equal(np.asarray(Image.open(file)),np.asarray(Image.open(buf)))
    else:
        file.write_bytes(buf.getvalue())
        fig.savefig(D/(name+'.pdf'),metadata={'CreationDate':None})
    plt.close(fig)


@plt.rc_context(style)
def main_figures(check=False):
    for key,fields,title,file in [
        ('aggregate',['all_pct','without_pct'],'Forecast skill relative to persistence','skill'),
        ('targets',e.N,'Mean absolute error across forecast horizons','errors')]:
        t=pd.read_csv(D/(key+'.csv')).query("scope=='macro'")
        height=5.3 if key=='aggregate' else 13.4
        fig,axs=plt.subplots(len(fields)//2,2,figsize=(11,height),squeeze=False)
        for ax,field in zip(axs.flat,fields):
            for m in colors:
                for direct in ([False] if m=='persistence' else [False,True]):
                    model=m+('_direct' if direct else '')
                    part=t[t.model==model].sort_values('lead')
                    y=part[field] if key=='aggregate' else part[part.target==field].mae
                    line,=ax.plot(e.H,y,marker='o' if direct else 's',markersize=5,
                         color=colors[m],linewidth=2 if direct else 1.5,
                         markerfacecolor=colors[m] if direct else 'white',
                         linestyle='--' if (not direct and m!='persistence') else '-')
                    np.testing.assert_array_equal(line.get_ydata(),y)
                    np.testing.assert_array_equal(line.get_xdata(),[1,3,5,7])
            if key=='aggregate':
                ax.set_title('All eight targets' if field=='all_pct' else 'Excluding salinity')
                ax.set_ylabel('MAE skill (%)')
            else:
                ax.set_title(metrics[e.N.index(field)])
            ax.grid(axis='y')
            ax.set_xticks(e.H,['T+1','T+3','T+5','T+7'])
            ax.margins(y=.12,x=.07)
        handles=[Line2D([],[],color=c,label=labels[m],lw=2.5) for m,c in colors.items()]
        handles+=[Line2D([],[],ls=ls,marker=shape,color='#263b50',label=name) for ls,shape,name in
                  [('-','o','Direct'),('--','s','Recursive')]]
        fig.text(.065,1-.36/height,title,weight='bold',size=17)
        fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.055,1-.45/height),ncol=6,frameon=False)
        fig.text(.065,.19/height,'348 common issue dates   /   Equal fold weights   /   Direct and recursive methods share the same T+1 forecasts.',size=9)
        fig.subplots_adjust(left=.085,right=.975,top=1-1.25/height,bottom=.65/height,hspace=.43,wspace=.24)
        save(fig,file,check)


@plt.rc_context(style)
def forest(check=False):
    data=pd.read_csv(D/'paired.csv').query("block==14 and lead==7 and model=='pigt_v3_direct'")
    fig,axes=plt.subplots(1,2,figsize=(11,5.2),sharey=True)
    order=['persistence','ridge','ridge_direct','stgcn','stgcn_direct','pigt_v3']
    for ax,target in zip(axes,['all','without_salinity']):
        g=data[data.target==target].set_index('reference').loc[order]
        ax.axvline(0,color='#263b50',lw=1)
        for i,(m,row) in enumerate(g.iterrows()):
            c=colors[m.removesuffix('_direct')]
            ax.plot([row.lower95,row.upper95],[i,i],lw=2,color=c)
            ax.plot(row.delta_pp,i,'o',color=c,ms=6)
            np.testing.assert_allclose(ax.lines[-2].get_xdata(),[row.lower95,row.upper95])
            assert ax.lines[-1].get_xdata()[0]==row.delta_pp
        ax.set_title('All eight targets' if target=='all' else 'Excluding salinity')
        ax.set_xlabel('Skill difference (percentage points)')
        ax.set_yticks(range(6),['Persistence','Recursive Ridge','Direct Ridge','Recursive STGCN','Direct STGCN','Recursive PIGT'])
        ax.grid(axis='x')
        ax.margins(y=.14,x=.1)
    axes[0].invert_yaxis()
    fig.text(.045,.91,'T+7   /   Direct PIGT v3 minus each comparator',size=17,weight='bold')
    fig.text(.045,.82,'Positive values favor direct PIGT. Bars show paired 95% intervals over issue dates.')
    fig.text(.045,.046,'10,000 moving-block draws   /   14-day blocks   /   Three expanding folds   /   Seed 42',size=9)
    fig.subplots_adjust(left=.18,right=.965,top=.69,bottom=.18,wspace=.12)
    save(fig,'paired_t7',check)


if __name__=='__main__':
    main_figures(True)
    forest()
    forest(True)
    print('Plot coordinates and rendered pixels verified.')

