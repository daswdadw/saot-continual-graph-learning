"""Scientific figures from verified raw results; no paper numbers substituted."""
import numpy as np


def render(folder,rows,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures=folder/'figures';figures.mkdir(exist_ok=True)
    for row in rows:
        if row['method'] not in ('saot','trace') or row['variant']!='full':continue
        matrix=np.loadtxt(folder/row['job']/'performance_matrix.csv',delimiter=',')
        fig,ax=plt.subplots(figsize=(6,5));im=ax.imshow(matrix*100,vmin=0,vmax=100,cmap='viridis')
        ax.set(title=f'{row["method"]} {row["dataset"]} {row["scenario"]} seed {row["seed"]}',xlabel='Evaluation task',ylabel='Training stage')
        fig.colorbar(im,ax=ax,label='Accuracy (%)');fig.tight_layout()
        fig.savefig(figures/(row['job']+'_matrix.png'),dpi=180);plt.close(fig)
    for parameter,group in [('alpha','alpha'),('beta','beta'),('buffer','buffer')]:
        for dataset in sorted({r['dataset'] for r in rows}):
            for scenario in ('class','task'):
                selected=[r for r in rows if r['method']=='saot' and r['dataset']==dataset and r['scenario']==scenario and group in r['groups'].split(';')]
                if not selected:continue
                xs=sorted({r[parameter] for r in selected})
                fig,axes=plt.subplots(1,2,figsize=(10,4))
                for ax,metric in zip(axes,('AP','AF')):
                    vals=[[r[metric]*100 for r in selected if r[parameter]==x] for x in xs]
                    ax.errorbar(xs,[np.mean(v) for v in vals],yerr=[np.std(v,ddof=1) if len(v)>1 else 0 for v in vals],marker='o')
                    ax.set(xlabel=parameter,ylabel=metric+' (%)',title=f'{dataset} {scenario}')
                    ax.grid(alpha=.25)
                fig.tight_layout();fig.savefig(figures/f'{dataset}_{scenario}_{parameter}.png',dpi=180);plt.close(fig)
    for dataset in ('arxiv','reddit'):
        selected=[r for r in summary if r['dataset']==dataset and r['scenario']=='class' and r['variant']=='full']
        if not selected:continue
        fig,ax=plt.subplots(figsize=(7,5))
        for row in selected:
            ax.scatter(row['seconds_per_task_mean'],row['AP_mean']*100)
            ax.annotate(row['method'],(row['seconds_per_task_mean'],row['AP_mean']*100))
        ax.set(xlabel='Training seconds per task',ylabel='AP (%)',title=dataset+' (adapted upstream protocol)')
        ax.grid(alpha=.25);fig.tight_layout();fig.savefig(figures/f'{dataset}_runtime.png',dpi=180);plt.close(fig)
