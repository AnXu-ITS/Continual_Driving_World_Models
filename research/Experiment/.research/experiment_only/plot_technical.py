"""Technical analysis plots of already-frozen estimates; no inferential recalculation."""
import os,json,sys,hashlib
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2]
os.environ['MPLCONFIGDIR']=str(ROOT/'.research/experiment_only/mplconfig')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
def main(path):
    path=Path(path).resolve();assert path.is_relative_to(ROOT)
    data=json.loads(path.read_text(encoding='utf-8'));out=path.parent/'figures';out.mkdir(exist_ok=True)
    control=json.loads((ROOT/'.research/WORKFLOW_CONTROL.json').read_text(encoding='utf-8'))
    assert control['writing_authorized'] is False and control['mode']=='experiments_only'
    status='DEV WORKFLOW FIXTURE' if 'workflow_test_fixture' in path.parts else data['status'];groups=['E2small','E1','E2large'];labels=['0.25 MB','1 MB','4 MB'];files=[]
    def save(fig,name,scope):
        fig.canvas.draw()
        for ext in ('png','svg','pdf'):
            p=out/f'{name}.{ext}';fig.savefig(p,dpi=150);files.append({'file':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'scope':scope})
        plt.close(fig)
    for metric,label in [('delta_E_m','FIFO − Reservoir gap error (m)'),('delta_S_pp','Reservoir − FIFO success (percentage points)')]:
        fig,ax=plt.subplots(figsize=(6.6,4.6));fig.subplots_adjust(left=.16,bottom=.16,top=.84,right=.97)
        for i,g in enumerate(groups):
            if g not in data['primary']:continue
            r=data['primary'][g][metric];vals=r['per_seed'];ci=r['CI95_seed_bundle_percentile']
            ax.scatter([i+(j-(len(vals)-1)/2)*.035 for j in range(len(vals))],vals,color='.55',s=24,zorder=2)
            if ci:ax.vlines(i,ci[0],ci[1],color='#24618b',lw=2);ax.hlines(ci,[i-.07]*2,[i+.07]*2,color='#24618b')
            ax.scatter([i],[r['mean']],color='#24618b',marker='D',s=48,zorder=3)
        ax.axhline(0,color='.45',lw=.7);ax.set_xticks(range(3),labels);ax.set_ylabel(label);ax.set_xlim(-.5,2.5)
        fig.suptitle(f'{status}: M1 old-domain paired effects',fontsize=12)
        fig.text(.16,.02,'Dots: paired seed bundles. Diamond: mean. Lines: frozen 95% bootstrap CI.',fontsize=8)
        save(fig,metric,'Frozen primary effects; no new statistical calculation')
    colors={'frozen':'#777777','sequential':'#b78543','fifo':'#4678a0','reservoir':'#75946d'}
    for group in groups:
        rs=[r for r in data['recovery_summary'] if r['group']==group]
        if not rs:continue
        orders=sorted({r['order'] for r in rs});nrows=(len(orders)+1)//2
        fig,axes=plt.subplots(nrows,2,figsize=(9,3.5*nrows),squeeze=False,sharex=True,sharey=True)
        fig.subplots_adjust(left=.1,right=.97,bottom=.24,top=.85,wspace=.16,hspace=.3)
        for ax,order in zip(axes.flat,orders):
            for arm in colors:
                rr=sorted([r for r in rs if r['order']==order and r['arm']==arm],key=lambda r:r['return_update'])
                if not rr:continue
                x=[r['return_update'] for r in rr];y=[r['E_gap']['mean'] for r in rr]
                ax.plot(x,y,color=colors[arm],marker='o',ms=3,label=arm)
                if all(r['E_gap']['CI95_seed_bundle_percentile'] is not None for r in rr):
                    ax.fill_between(x,[r['E_gap']['CI95_seed_bundle_percentile'][0] for r in rr],[r['E_gap']['CI95_seed_bundle_percentile'][1] for r in rr],color=colors[arm],alpha=.12)
            ax.set_title(order);ax.set_xlabel('Return-phase updates');ax.set_ylabel('Old-domain gap MAE (m)');ax.set_xticks(sorted({r['return_update'] for r in rs}));ax.grid(alpha=.15)
        handles,labs=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labs,loc='lower center',ncol=4,frameon=False)
        fig.suptitle(f'{status}: {group} return curves (updates, not driving time)',fontsize=12)
        save(fig,f'recovery_{group}','Frozen prediction recovery points; bands from precomputed seed-bundle intervals')
    costs=defaultdict(float)
    for r in data['resources']:costs[(r['group'],r['arm'])]+=r.get('update_wall_seconds',0)
    if costs:
        keys=sorted(costs);fig,ax=plt.subplots(figsize=(8,5));fig.subplots_adjust(left=.27,bottom=.12,top=.86,right=.96)
        ax.barh(range(len(keys)),[costs[k]/3600 for k in keys],color='#647e92');ax.set_yticks(range(len(keys)),[f'{g}: {a}' for g,a in keys]);ax.set_xlabel('Measured update wall time (hours; summed completed units)');fig.suptitle(f'{status}: measured compute ledger',fontsize=12)
        save(fig,'update_resources','Descriptive sum of executed update costs; no energy estimate or independent-n inflation')
    (out/'figure_manifest.json').write_text(json.dumps({'status':status,'source_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'matplotlib':matplotlib.__version__,'figures':files,'review':'technical plots; not a manuscript figure package','all_estimates_from_evidence_json':True},indent=2),encoding='utf-8')
if __name__=='__main__':main(sys.argv[1])
