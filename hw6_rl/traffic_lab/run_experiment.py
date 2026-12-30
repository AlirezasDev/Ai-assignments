"""Traffic RL: train from experience and periodically evaluate the frozen greedy policy."""
from __future__ import annotations
import argparse, csv, json, platform, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from agents import TabularQ, LinearQ, KEY_COUNTS, greedy_action, epsilon_at, train_step, evaluate_episode
from traffic_env import TrafficEnv, fixed_policy, heuristic_policy, CAPACITIES, FIXED_ARRIVAL, MIXED_ARRIVAL_RANGE, RATE_CHANGE_PROB
from models import save_agent

ALGORITHMS = ('tabular','linear-basic','linear-improved','dqn','dqn-linear')


def make_env(mode, args, scenario='mixed'):
    return TrafficEnv(mode, scenario=scenario, switch_cost=args.switch_cost, drop_cost=args.drop_cost, fixed_arrival=args.fixed_arrival, arrival_low=args.arrival_low, arrival_high=args.arrival_high, rate_change=args.rate_change)


def greedy(values, rng):
    q = np.asarray(values)
    if not np.isfinite(q).all():
        raise FloatingPointError('Non-finite Q values: check implementation or learning rate.')
    return greedy_action(q, rng)


def evaluation_seeds(seed, ep, final_test=False):
    # Separate namespaces prevent overlap even if the numeric seeds coincide.
    namespace = 102 if final_test else 100
    return (np.random.SeedSequence([seed, namespace, ep]),
            np.random.SeedSequence([seed, namespace+1, ep]))


def evaluate(policy, mode, seed, args, agent=None, *, final_test=False):
    totals = []
    episodes = args.test_episodes if final_test else args.eval_episodes
    for ep in range(episodes):
        env = make_env(mode,args)
        env_seed, policy_seed = evaluation_seeds(seed, ep, final_test)
        obs = env.reset(seed=env_seed)
        rng = np.random.default_rng(policy_seed)
        totals.append(evaluate_episode(env,obs,policy,rng,args.gamma,agent))
    result = dict(zip(('reward_per_step','discounted_return','mean_queue','dropped_per_episode','switches_per_episode','served_per_episode','unseen_rate','unupdated_action_rate'), np.mean(totals,axis=0)))
    if not isinstance(agent,TabularQ):
        result['unseen_rate']=result['unupdated_action_rate']=None
    return result


def baseline_policies(mode,args):
    yield 'random', lambda o,t,rng:int(rng.integers(2)), 0.
    yield 'fixed', lambda o,t,rng:fixed_policy(o,t), 0.
    cap=CAPACITIES[mode]
    yield 'heuristic', lambda o,t,rng:heuristic_policy(o,t,cap,1 if mode=='small' else 4), 0.


def train(name,mode,seed,args):
    rng=np.random.default_rng(np.random.SeedSequence([seed,10]))
    env=make_env(mode,args)
    if name=='tabular': agent=TabularQ(mode,args.tabular_alpha,args.gamma,rng)
    elif name.startswith('linear'): agent=LinearQ(args.linear_alpha,args.gamma,rng,name=='linear-improved')
    else:
        from dqn import DQNAgent
        agent=DQNAgent(seed,args.gamma,lr=args.dqn_lr,nonlinear=(name=='dqn'))
    obs=env.reset(seed=np.random.SeedSequence([seed,0,0])); ep=elapsed=0
    rows=[]; train_seconds=0.
    policy=lambda o,t,rng:greedy(agent.values(o),rng)
    def row(step, final_test=False):
        tab=isinstance(agent,TabularQ)
        return dict(mode=mode,algorithm=name,seed=seed,steps=step,
                    **evaluate(policy,mode,args.test_seed if final_test else seed,args,agent,final_test=final_test),
                    table_entries=len(agent.q) if tab else None,
                    visited_states=len(agent.visited) if tab else None,
                    updated_pairs=len(agent.updated) if tab else None,
                    coverage=len(agent.visited)/KEY_COUNTS[mode] if tab else None,
                    updates=agent.updates if name in ('dqn','dqn-linear') else step,
                    samples_processed=agent.samples if name in ('dqn','dqn-linear') else step,
                    train_seconds=train_seconds,planning_seconds=0.)
    for point in sorted({args.steps*i//args.checkpoints for i in range(args.checkpoints+1)}):
        start=time.perf_counter()
        while elapsed<point:
            eps=epsilon_at(elapsed,max(1,int(args.epsilon_decay_fraction*args.steps)),args.epsilon_start,args.epsilon_final)
            nxt,done=train_step(env,agent,obs,eps)
            elapsed+=1
            if done:
                ep+=1; obs=env.reset(seed=np.random.SeedSequence([seed,0,ep]))
            else: obs=nxt
        train_seconds+=time.perf_counter()-start
        rows.append(row(point))
    save_agent(args.output/f'{mode}_{name}_seed{seed}.npz',agent,mode,name)
    final_row = row(args.steps, final_test=True) if args.test_seed is not None else None
    return rows, final_row


def write_csv(path,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def summarize(rows):
    summary=[]
    keys=('mode','algorithm','steps')
    for key in sorted({tuple(r[k] for k in keys) for r in rows}):
        group=[r for r in rows if tuple(r[k] for k in keys)==key]
        row=dict(zip(keys,key)); row['seeds']=len(group)
        for m in ('reward_per_step','discounted_return','mean_queue','dropped_per_episode','switches_per_episode','served_per_episode','coverage','unseen_rate','unupdated_action_rate','table_entries','visited_states','updated_pairs','updates','samples_processed','train_seconds','planning_seconds'):
            vals=[r[m] for r in group if r[m] is not None]
            row[m]=float(np.mean(vals)) if vals else None
            if m in ('reward_per_step','mean_queue','dropped_per_episode','switches_per_episode'):
                row[m+'_std']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        summary.append(row)
    return summary


def save_results(rows,out):
    write_csv(out/'scores.csv',rows)
    summary=summarize(rows)
    write_csv(out/'summary.csv',summary)
    for metric in ('reward_per_step','mean_queue','dropped_per_episode','coverage','unseen_rate'):
        for mode in sorted({r['mode'] for r in summary}):
            fig,ax=plt.subplots(figsize=(7,4.2))
            plotted=False
            for name in sorted({r['algorithm'] for r in summary}):
                group=[r for r in summary if r['mode']==mode and r['algorithm']==name and r[metric] is not None]
                if not group: continue
                if name in ALGORITHMS:
                    ax.plot([r['steps'] for r in group],[r[metric] for r in group],marker='o',label=name)
                else: ax.axhline(group[0][metric],ls='--',label=name,alpha=.7)
                plotted=True
            if plotted:
                ax.set(title=f'{mode} | greedy evaluation',xlabel='Training interactions',ylabel=metric); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/f'{mode}_{metric}.png',dpi=140)
            plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('all','small','medium','large'),default='all')
    p.add_argument('--algorithm',choices=('all',*ALGORITHMS),default='all')
    p.add_argument('--steps',type=int,default=40000); p.add_argument('--seeds',type=int,default=1); p.add_argument('--seed',type=int,default=0); p.add_argument('--checkpoints',type=int,default=10)
    p.add_argument('--eval-episodes',type=int,default=16); p.add_argument('--output',type=Path,default=Path('results'))
    p.add_argument('--test-seed',type=int,default=None,help='Enable independent final evaluation with this seed (after selecting settings).')
    p.add_argument('--test-episodes',type=int,default=32,help='Number of episodes for independent final evaluation.')
    p.add_argument('--tabular-alpha',type=float,default=.15); p.add_argument('--linear-alpha',type=float,default=.003)
    p.add_argument('--dqn-lr',type=float,default=.0005); p.add_argument('--gamma',type=float,default=.95)
    p.add_argument('--epsilon-start',type=float,default=1.); p.add_argument('--epsilon-final',type=float,default=.05); p.add_argument('--epsilon-decay-fraction',type=float,default=.8)
    p.add_argument('--switch-cost',type=float,default=.2); p.add_argument('--drop-cost',type=float,default=1.)
    p.add_argument('--fixed-arrival',type=float,default=FIXED_ARRIVAL)
    p.add_argument('--arrival-low',type=float,default=MIXED_ARRIVAL_RANGE[0]); p.add_argument('--arrival-high',type=float,default=MIXED_ARRIVAL_RANGE[1])
    p.add_argument('--rate-change',type=float,default=RATE_CHANGE_PROB)
    p.add_argument('--baselines-only',action='store_true'); p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    if args.mode in ('small','medium') and args.algorithm not in ('all','tabular') and not args.baselines_only: p.error('Linear and DQN are only available in large mode')
    if args.smoke: args.steps,args.seeds,args.eval_episodes,args.checkpoints=600,1,2,3
    if min(args.steps,args.seeds,args.eval_episodes,args.checkpoints,args.test_episodes)<1 or args.seed<0 or (args.test_seed is not None and args.test_seed<0) or not 0<=args.epsilon_final<=args.epsilon_start<=1 or not 0<args.epsilon_decay_fraction<=1 or not 0<=args.gamma<1 or not 0<args.tabular_alpha<=1 or any(not np.isfinite(x) or x<=0 for x in (args.linear_alpha,args.dqn_lr)) or any(not np.isfinite(x) or x<0 for x in (args.switch_cost,args.drop_cost)) or not 0<=args.fixed_arrival<=1 or not 0<=args.arrival_low<=args.arrival_high<=1 or not 0<=args.rate_change<=1: p.error('Invalid settings')
    args.output.mkdir(parents=True,exist_ok=True)
    if any((args.output/name).exists() for name in ('scores.csv','summary.csv','test_scores.csv','test_summary.csv')): p.error('Choose a new output directory to avoid overwriting results')
    config=vars(args).copy(); config['output']=str(args.output); config.update(python=platform.python_version(),numpy=np.__version__,seed_scheme='SeedSequence([base_seed, namespace, episode]); base_seed is run seed or test seed',dqn={'lr':args.dqn_lr,'batch':32,'warmup':500,'update_interval':4,'target_interval':500,'bootstrap':'standard'})
    config['evaluation_namespaces']={'training':0,'checkpoint_environment':100,'checkpoint_policy':101,'test_environment':102,'test_policy':103}
    if not args.baselines_only and args.mode in ('all','large') and args.algorithm in ('all','dqn','dqn-linear'):
        import torch
        config['torch']=torch.__version__
    (args.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    rows=[]; test_rows=[]
    for mode in ('small','medium','large') if args.mode=='all' else (args.mode,):
        baselines=list(baseline_policies(mode,args))
        for seed in range(args.seed,args.seed+args.seeds):
            for name,policy,planning in baselines:
                row=dict(mode=mode,algorithm=name,seed=seed,steps=0,**evaluate(policy,mode,seed,args),table_entries=None,visited_states=None,updated_pairs=None,coverage=None,updates=0,samples_processed=0,train_seconds=0.,planning_seconds=planning)
                rows.append(row)
                if args.test_seed is not None:
                    test_rows.append(dict(row,**evaluate(policy,mode,args.test_seed,args,final_test=True)))
            if args.baselines_only: continue
            names=ALGORITHMS if mode=='large' else ('tabular',)
            for name in names:
                if args.algorithm not in ('all',name): continue
                print(f'{mode} / {name} / seed {seed}',flush=True)
                history, final_row = train(name,mode,seed,args)
                rows.extend(history)
                if final_row is not None: test_rows.append(final_row)
    save_results(rows,args.output)
    if test_rows:
        test_metadata=dict(test_seed=args.test_seed,test_episodes=args.test_episodes)
        write_csv(args.output/'test_scores.csv',[dict(r,**test_metadata) for r in test_rows])
        write_csv(args.output/'test_summary.csv',[dict(r,**test_metadata) for r in summarize(test_rows)])
    print(f'Saved {args.output}')

if __name__=='__main__': main()
