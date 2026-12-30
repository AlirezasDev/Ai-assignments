"""Compare saved Large controllers in the same scripted rush-hour rollout."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from traffic_env import TrafficEnv, fixed_policy, heuristic_policy
from agents import state_key, greedy_action
from models import load_agent


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--high',type=float,default=.65); p.add_argument('--low',type=float,default=.12)
    p.add_argument('--block',type=int,default=30); p.add_argument('--episodes',type=int,default=8)
    p.add_argument('--seed',type=int,default=8123)
    p.add_argument('--switch-cost',type=float,default=.2); p.add_argument('--drop-cost',type=float,default=1.)
    a=p.parse_args()
    if not 0<=a.low<a.high<=1 or min(a.block,a.episodes)<1 or a.seed<0 or any(not np.isfinite(x) or x<0 for x in (a.switch_cost,a.drop_cost)):
        p.error('Invalid challenge parameters')
    if (a.output/'summary.csv').exists(): p.error('Use a new output directory')
    a.output.mkdir(parents=True,exist_ok=True)
    policies=[('fixed',lambda o,t,r:fixed_policy(o,t),None),('heuristic',lambda o,t,r:heuristic_policy(o,t),None)]
    for path in a.models:
        mode,name,values=load_agent(path)
        if mode!='large': p.error(f'{path}: use a Large model')
        label=path.stem
        if label in {x[0] for x in policies}: p.error('Use models with distinct filenames')
        keys=None
        if name=='tabular':
            with np.load(path,allow_pickle=False) as f: keys=set(map(tuple,f['keys']))
        policies.append((label,lambda o,t,r,v=values:greedy_action(v(o),r),keys))
    rows=[]
    for label,policy,keys in policies:
        for ep in range(a.episodes):
            env=TrafficEnv('large',horizon=3*a.block,rate_change=0.,switch_cost=a.switch_cost,drop_cost=a.drop_cost)
            env.reset(np.random.SeedSequence([a.seed,ep,0]))
            rng=np.random.default_rng(np.random.SeedSequence([a.seed,ep,1]))
            # Start with a backlog in NS, then flip the dominant arrival direction.
            env.queues[:]=[8,1,8,1]
            for tick in range(env.horizon):
                ns_busy=(tick//a.block)%2==0
                env.rates[:]=[a.high,a.low,a.high,a.low] if ns_busy else [a.low,a.high,a.low,a.high]
                obs=env.observe(); phase=env.phase; action=policy(obs,tick,rng)
                unseen=int(state_key(obs,'large') not in keys) if keys is not None else None
                _,reward,_,_,info=env.step(action)
                rows.append(dict(controller=label,episode=ep,tick=tick,ns_busy=int(ns_busy),phase_before=phase,action=action,
                                 queue_N_before=int(round(obs[0]*env.capacity)),queue_E_before=int(round(obs[1]*env.capacity)),queue_S_before=int(round(obs[2]*env.capacity)),queue_W_before=int(round(obs[3]*env.capacity)),
                                 rate_N=float(obs[4]),rate_E=float(obs[5]),rate_S=float(obs[6]),rate_W=float(obs[7]),
                                 queue_N=int(env.queues[0]),queue_E=int(env.queues[1]),queue_S=int(env.queues[2]),queue_W=int(env.queues[3]),
                                 queue_NS=int(env.queues[[0,2]].sum()),queue_EW=int(env.queues[[1,3]].sum()),queue_total=info.queue_total,
                                 reward=reward,dropped=info.dropped,served=info.served,unseen=unseen))
    write_csv(a.output/'trace.csv',rows)
    summary=[]
    for label,_,keys in policies:
        group=[r for r in rows if r['controller']==label]
        summary.append(dict(controller=label,reward_per_step=np.mean([r['reward'] for r in group]),mean_queue=np.mean([r['queue_total'] for r in group]),
                            dropped_per_episode=sum(r['dropped'] for r in group)/a.episodes,served_per_episode=sum(r['served'] for r in group)/a.episodes,
                            switches_per_episode=sum(r['action'] for r in group)/a.episodes,unseen_rate=np.mean([r['unseen'] for r in group]) if keys is not None else None))
    write_csv(a.output/'summary.csv',summary)
    cfg=vars(a).copy(); cfg['models']=[str(x) for x in a.models]; cfg['output']=str(a.output)
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2))
    def bands(ax):
        ax.axvspan(a.block,2*a.block,color='#f2dfbd',alpha=.5,label='EW rush')
        for x in (a.block,2*a.block): ax.axvline(x,ls=':',color='gray')
    fig,ax=plt.subplots(figsize=(9,4.5)); bands(ax)
    for label,_,_ in policies:
        group=[r for r in rows if r['controller']==label]
        y=np.array([r['queue_total'] for r in group]).reshape(a.episodes,-1).mean(0)
        ax.plot(y,label=label)
    ax.set(xlabel='Tick (NS rush → EW rush → NS rush)',ylabel='Mean total queued cars',title='Response to changing rush-hour direction'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(a.output/'queue_response.png',dpi=150); plt.close(fig)
    # Per-controller lane response, averaged over the same arrival realizations.
    for label,_,_ in policies:
        group=[r for r in rows if r['controller']==label]
        fig,ax=plt.subplots(figsize=(8,3.8)); bands(ax)
        for key in ('queue_NS','queue_EW'):
            ax.plot(np.array([r[key] for r in group]).reshape(a.episodes,-1).mean(0),label=key)
        ax.set(xlabel='Tick',ylabel='Mean queued cars',title=label); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(a.output/f'{label}_directions.png',dpi=140); plt.close(fig)
    print(f'Saved {a.output}')

if __name__=='__main__': main()
