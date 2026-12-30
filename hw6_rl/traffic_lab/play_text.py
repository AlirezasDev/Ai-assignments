"""Headless alternative to the GUI: log a 60-tick rollout."""
import argparse
import numpy as np
from traffic_env import TrafficEnv, heuristic_policy, fixed_policy
from models import load_agent

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=('small','medium','large'),default='large'); p.add_argument('--seed',type=int,default=2026); p.add_argument('--model'); p.add_argument('--human',action='store_true'); a=p.parse_args()
    if a.model: a.mode,_,values=load_agent(a.model)
    env=TrafficEnv(a.mode); o=env.reset(a.seed); rng=np.random.default_rng(a.seed); total=queues=drop=0
    for _ in range(env.horizon):
        print(env.render_text())
        if a.human:
            while (key:=input('Keep [k] / Switch [s]: ').strip().lower()) not in ('k','s'): pass
            action=int(key=='s')
        elif a.model:
            q=values(o); action=int(rng.choice(np.flatnonzero(q==q.max())))
        else: action=heuristic_policy(o,env.t,env.capacity,1 if a.mode=='small' else 4)
        o,r,_,_,info=env.step(action); total+=r; queues+=info.queue_total; drop+=info.dropped
        print(f'  action={action} reward={r:.2f} served={info.served} dropped={info.dropped}')
    print(f'Total reward={total:.2f}; mean queue={queues/env.horizon:.2f}; dropped={drop}')
