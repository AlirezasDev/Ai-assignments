"""Inspect frozen Q functions on a common slice of the Large observation space."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from agents import state_key
from models import load_agent
from traffic_env import CAPACITIES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', nargs='+', type=Path, required=True)
    p.add_argument('--rates', nargs=4, type=float, default=[.65,.12,.65,.12], metavar='RATE')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not all(0 <= r <= 1 for r in a.rates): p.error('Rates must be in [0,1]')
    if (a.output/'policy_values.csv').exists(): p.error('Use a new output directory')
    labels = [x.stem for x in a.models]
    if len(set(labels)) != len(labels): p.error('Use models with distinct filenames')
    cap = CAPACITIES['large']; n = cap+1
    rows, effects, panels = [], [], []
    for path in a.models:
        mode, algorithm, values = load_agent(path)
        if mode != 'large': p.error(f'{path}: use a Large model')
        keys = None
        if algorithm == 'tabular':
            with np.load(path,allow_pickle=False) as f: keys = set(map(tuple,f['keys']))
        delta = np.empty((2,n,n)); policy = np.empty((2,n,n),dtype=int)
        seen = np.zeros((2,n,n),dtype=bool)
        for phase in (0,1):
            for ns in range(n):
                for ew in range(n):
                    obs = np.array([ns/cap,ew/cap,ns/cap,ew/cap,*a.rates,phase],dtype=np.float32)
                    q = np.asarray(values(obs),dtype=float)
                    if q.shape != (2,) or not np.isfinite(q).all(): raise ValueError(f'Invalid Q values: {path}')
                    d = q[1]-q[0]; delta[phase,ew,ns] = d
                    action = 2 if np.isclose(q[0],q[1],rtol=0,atol=1e-6) else int(np.argmax(q))
                    policy[phase,ew,ns] = action
                    if keys is not None: seen[phase,ew,ns] = state_key(obs,'large') in keys
                    rows.append(dict(model=path.stem,algorithm=algorithm,ns_per_lane=ns,ew_per_lane=ew,phase=phase,
                        rate_N=a.rates[0],rate_E=a.rates[1],rate_S=a.rates[2],rate_W=a.rates[3],
                        q_keep=q[0],q_switch=q[1],q_gap=d,decision=('Keep','Switch','Tie')[action],
                        visited_key=int(seen[phase,ew,ns]) if keys is not None else ''))
        for ns in range(n):
            for ew in range(n):
                effects.append(dict(model=path.stem,algorithm=algorithm,ns_per_lane=ns,ew_per_lane=ew,
                    gap_NS=delta[0,ew,ns],gap_EW=delta[1,ew,ns],phase_effect=delta[1,ew,ns]-delta[0,ew,ns]))
        panels.append((path.stem,algorithm,delta,policy,seen))
    a.output.mkdir(parents=True,exist_ok=True)
    for name,data in [('policy_values.csv',rows),('phase_effect.csv',effects)]:
        with (a.output/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0])); w.writeheader(); w.writerows(data)
    (a.output/'config.json').write_text(json.dumps({'models':[str(x) for x in a.models],'rates':a.rates,'capacity':cap,'tie_tolerance':1e-6},indent=2))
    colors=['#2878b5','#df8334','#c7c7c7']; cmap=ListedColormap(colors); norm=BoundaryNorm([-.5,.5,1.5,2.5],3)
    fig,axes=plt.subplots(len(panels),2,figsize=(8,3.3*len(panels)),squeeze=False,layout='constrained')
    for row,(label,algorithm,delta,policy,seen) in enumerate(panels):
        for phase,ax in enumerate(axes[row]):
            ax.imshow(policy[phase],origin='lower',cmap=cmap,norm=norm,interpolation='nearest')
            if algorithm=='tabular':
                ys,xs=np.where(~seen[phase]); ax.scatter(xs,ys,s=6,c='black',marker='.',alpha=.8)
            ax.set(title=f'{label} | green {("NS","EW")[phase]}',xlabel='NS cars per lane',ylabel='EW cars per lane',xticks=range(0,n,3),yticks=range(0,n,3))
    fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['Keep','Switch','Tie'])]+[plt.Line2D([],[],marker='.',color='black',linestyle='',label='Unseen table key')],loc='outside upper center',ncols=4)
    fig.savefig(a.output/'policy_map.png',dpi=140); plt.close(fig)
    limit=max(1e-6,max(float(np.abs(x[2]).max()) for x in panels))
    fig,axes=plt.subplots(len(panels),2,figsize=(8,3.3*len(panels)),squeeze=False,layout='constrained')
    for row,(label,algorithm,delta,policy,seen) in enumerate(panels):
        for phase,ax in enumerate(axes[row]):
            im=ax.imshow(delta[phase],origin='lower',cmap='RdBu_r',vmin=-limit,vmax=limit,interpolation='nearest')
            ax.set(title=f'{label} | green {("NS","EW")[phase]}',xlabel='NS cars per lane',ylabel='EW cars per lane',xticks=range(0,n,3),yticks=range(0,n,3))
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Q(Switch) - Q(Keep)',shrink=.75)
    fig.savefig(a.output/'q_gap_map.png',dpi=140); plt.close(fig)
    print(f'Saved {a.output}')

if __name__=='__main__': main()
