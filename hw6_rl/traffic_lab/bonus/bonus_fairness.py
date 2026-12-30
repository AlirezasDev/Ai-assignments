"""Optional fairness experiment. No main-lab file imports this module."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from agents import LinearQ, features, epsilon_at, greedy_action
from traffic_env import TrafficEnv, fixed_policy, heuristic_policy


def update_fifo(fifo, phase, action, arrivals, capacity, tick):
    """Mutate four FIFO lists of arrival timestamps; return served-car waits.
    Serve before arrivals. KEEP serves oldest car in each green lane; SWITCH
    serves none. Accept arrivals up to capacity, with timestamp tick+1.
    Wait of a served car is tick minus its timestamp.
    """
    served_waits = []
    if action == 0:
        green = (0, 2) if phase == 0 else (1, 3)
        for lane in green:
            if fifo[lane]:
                arrival_time = fifo[lane].pop(0)
                served_waits.append(int(tick - arrival_time))

    for lane in range(4):
        space = max(0, capacity - len(fifo[lane]))
        admitted = min(int(arrivals[lane]), space)
        for _ in range(admitted):
            fifo[lane].append(tick + 1)

    return served_waits


def wait_metrics(fifo, tick, threshold):
    """Return (oldest, overdue, excess, newly_overdue).
    oldest: four maximum lane ages (zero if empty); overdue: queued cars
    with age >= threshold; excess: sum(max(age-threshold,0)); newly_overdue:
    queued cars with age == threshold.
    """
    oldest = np.zeros(4, dtype=np.float64)
    overdue = 0
    excess = 0
    newly_overdue = 0
    for lane, queue in enumerate(fifo):
        if queue:
            oldest[lane] = float(tick - queue[0])
            for arrival_time in queue:
                age = tick - arrival_time
                if age >= threshold:
                    overdue += 1
                    excess += age - threshold
                if age == threshold:
                    newly_overdue += 1
    return oldest, int(overdue), int(excess), int(newly_overdue)


def waiting_features(obs, oldest, threshold):
    """Return two features in [0,1] using lane ages and current phase.
    At least one must respond to a long wait on red. No future information.
    """
    phase = int(round(float(obs[8])))
    green = (0, 2) if phase == 0 else (1, 3)
    red = (1, 3) if phase == 0 else (0, 2)
    red_max = float(max(oldest[red[0]], oldest[red[1]]))
    green_max = float(max(oldest[green[0]], oldest[green[1]]))
    scale = float(max(threshold, 1))
    red_urgency = red_max / (red_max + scale)
    green_urgency = green_max / (green_max + scale)
    return np.array([red_urgency, green_urgency], dtype=np.float64)


def waiting_penalty(oldest, overdue, excess, threshold):
    """Return finite nonnegative scalar, zero if nobody is overdue.
    Design a penalty for long waits. The runner applies beta separately.
    """
    if overdue <= 0:
        return 0.0
    return float(overdue + excess / float(max(threshold, 1)))


class WaitingEnv(TrafficEnv):
    """Provided FIFO sidecar. Original traffic transition is unchanged."""
    def __init__(self, horizon, high, low, threshold):
        super().__init__('large',horizon=horizon,rate_change=0)
        self.high,self.low,self.threshold=high,low,threshold
        self.fifo=[[] for _ in range(4)]

    def _sample_rates(self):
        self.rates[:]=self.low
        self.rates[[0,2] if self.rng.integers(2)==0 else [1,3]]=self.high

    def reset(self,seed=None):
        self.fifo=[[] for _ in range(4)]
        return super().reset(seed)

    def transition(self,queues,phase,action,arrivals,capacity,switch_cost=.2,drop_cost=1.):
        q,p,r,info=TrafficEnv.transition(queues,phase,action,arrivals,capacity,switch_cost,drop_cost)
        self.departed=update_fifo(self.fifo,phase,action,arrivals,capacity,self.t)
        if [len(lane) for lane in self.fifo]!=q.tolist() or len(self.departed)!=info.served:
            raise AssertionError('FIFO must agree with the original simulator')
        return q,p,r,info

    def metrics(self):
        return wait_metrics(self.fifo,self.t,self.threshold)

    def augmented(self,obs):
        return np.concatenate([obs,self.metrics()[0]])


class FairLinearQ(LinearQ):
    """Provided adapter: same Q-learning, two extra features per action."""
    def __init__(self,alpha,gamma,rng,threshold):
        super().__init__(alpha,gamma,rng,improved=True)
        self.threshold=threshold
        self.w=np.zeros(36)

    def phi(self,obs,action):
        old=features(obs[:9],action,True).reshape(2,16)
        extra=np.zeros((2,2))
        extra[action]=waiting_features(obs[:9],obs[9:],self.threshold)
        return np.concatenate((old,extra),axis=1).ravel()

    def values(self,obs):
        return np.array([self.w@self.phi(obs,a) for a in (0,1)])

    def update(self,obs,action,reward,next_obs,terminated):
        f=self.phi(obs,action)
        target=reward if terminated else reward+self.gamma*np.max(self.values(next_obs))
        self.w+=self.alpha*(target-self.w@f)*f


def make_env(args):
    return WaitingEnv(args.horizon,args.high,args.low,args.threshold)


def train(args,kind,beta):
    rng=np.random.default_rng(np.random.SeedSequence([args.seed,70]))
    env=make_env(args)
    agent=FairLinearQ(args.alpha,args.gamma,rng,args.threshold) if kind=='fair' else LinearQ(args.alpha,args.gamma,rng,True)
    ep=0; obs=env.reset(np.random.SeedSequence([args.seed,71,ep]))
    for step in range(args.steps):
        inp=env.augmented(obs) if kind=='fair' else obs
        eps=epsilon_at(step,max(1,int(args.steps*args.decay_fraction)),args.epsilon_start,args.epsilon_final)
        action=agent.act(inp,eps)
        nxt,r,terminated,truncated,_=env.step(action)
        if beta:
            oldest,overdue,excess,_=env.metrics()
            r-=beta*waiting_penalty(oldest,overdue,excess,args.threshold)
        agent.update(inp,action,r,env.augmented(nxt) if kind=='fair' else nxt,terminated)
        if not np.isfinite(agent.w).all():
            raise FloatingPointError('Non-finite weights; check features, penalty and alpha')
        if terminated or truncated:
            ep+=1; obs=env.reset(np.random.SeedSequence([args.seed,71,ep]))
        else: obs=nxt
    return agent


def evaluate(args,policy,name,beta):
    rows=[]
    for ep in range(args.eval_episodes):
        env=make_env(args); obs=env.reset(np.random.SeedSequence([args.seed,72,ep]))
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,73,ep]))
        q=reward=dropped=served=switches=max_wait=overdue_ticks=crossed=low_max=0
        departed=[]
        for t in range(args.horizon):
            action=policy(env,obs,t,rng)
            obs,r,_,_,info=env.step(action)
            oldest,overdue,_,newly=env.metrics()
            max_wait=max(max_wait,float(max(oldest)),max(env.departed,default=0))
            low_max=max(low_max,float(max(oldest[env.rates==args.low])))
            departed.extend(env.departed)
            overdue_ticks+=overdue; crossed+=newly
            q+=info.queue_total; reward+=r; dropped+=info.dropped
            served+=info.served; switches+=info.switched
        rows.append(dict(algorithm=name,beta=beta,episode=ep,base_reward_per_step=reward/args.horizon,
                         mean_queue=q/args.horizon,dropped=dropped,served=served,switches=switches,
                         max_wait=max_wait,low_lane_max_wait=low_max,overdue_car_ticks=overdue_ticks,
                         cars_reaching_threshold=crossed,mean_served_wait=float(np.mean(departed)) if departed else float('nan'),
                         pending_at_end=int(env.queues.sum())))
    return rows


def check():
    settings = model_settings([0.1, 0.10000001])
    assert len({s['filename'] for s in settings}) == len(settings) == 5
    assert [s['beta'] for s in settings if s['algorithm']=='fair'] == [0.1, 0.10000001]
    fifo=[[1,3],[4],[],[2,3]]
    assert update_fifo(fifo,0,0,[1,1,1,1],2,5)==[4]
    assert fifo==[[3,6],[4,6],[6],[2,3]]
    assert update_fifo(fifo,0,1,[1,0,0,0],2,6)==[]
    assert fifo==[[3,6],[4,6],[6],[2,3]]
    oldest,overdue,excess,new=wait_metrics([[1,4],[],[3],[5]],7,3)
    np.testing.assert_array_equal(oldest,[6,0,4,2]); assert (overdue,excess,new)==(3,4,1)
    o=np.zeros(9); a=np.array([0.,40.,0.,40.]); b=np.zeros(4)
    f=np.asarray(waiting_features(o,a,20)); g=np.asarray(waiting_features(o,b,20))
    assert f.shape==g.shape==(2,) and np.all(np.isfinite(f)) and np.all((0<=f)&(f<=1))
    assert not np.allclose(f,g),'Features should react to red-lane waiting'
    assert waiting_penalty(b,0,0,20)==0
    assert np.isfinite(waiting_penalty(a,2,40,20)) and waiting_penalty(a,2,40,20)>0
    env=WaitingEnv(60,.7,.08,20); env.reset(0)
    for i in range(60): env.step(i%2)
    # Boundary regression: count a car only once when it first reaches
    # the threshold, including when it is served at that age next tick.
    for threshold, switch_tick, expected_crossings, expected_wait in (
            (3, 3, [0, 0, 0, 1, 0], 3),
            (3, 2, [0, 0, 0, 0], 2)):
        env = WaitingEnv(10, .7, .08, threshold)
        env.reset(0)
        env.rates[:] = [0, 1, 0, 0]  # exactly one arrival on red at tick 0
        crossings = []
        for tick in range(switch_tick + 2):
            env.step(int(tick == switch_tick))
            crossings.append(env.metrics()[3])
            env.rates[:] = 0  # no further arrivals
        assert crossings == expected_crossings, 'Threshold crossing must be counted once'
        assert env.departed == [expected_wait] and not any(env.fifo)
    print('Bonus checks passed (not a performance guarantee)')


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def model_settings(betas):
    """Stable unique filenames; exact beta is retained in the manifest and NPZ."""
    settings = [dict(setting_id=0, algorithm='linear-improved', beta=0.0,
                     filename='linear-improved_setting00.npz')]
    for i, beta in enumerate(betas, 1):
        for kind in ('reward-only', 'fair'):
            settings.append(dict(setting_id=i, algorithm=kind, beta=beta,
                                 filename=f'{kind}_setting{i:02d}.npz'))
    return settings


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true'); p.add_argument('--steps',type=int,default=40000)
    p.add_argument('--horizon',type=int,default=240); p.add_argument('--eval-episodes',type=int,default=16)
    p.add_argument('--high',type=float,default=.70); p.add_argument('--low',type=float,default=.08)
    p.add_argument('--threshold',type=int,default=20); p.add_argument('--beta',type=float,nargs='+',required=False,default=[.05,.15,.4])
    p.add_argument('--alpha',type=float,default=.003); p.add_argument('--gamma',type=float,default=.95)
    p.add_argument('--epsilon-start',type=float,default=1.); p.add_argument('--epsilon-final',type=float,default=.05)
    p.add_argument('--decay-fraction',type=float,default=.8); p.add_argument('--seed',type=int,default=0)
    p.add_argument('--dqn-model',type=Path); p.add_argument('--output',type=Path,default=Path('fairness_results'))
    args=p.parse_args()
    if args.check: check(); return
    if not (0<args.low<args.high<1 and args.high+args.low<1 and 0<args.threshold<args.horizon and min(args.steps,args.eval_episodes)>0 and args.seed>=0 and 0<args.alpha<=1 and 0<=args.gamma<1 and 0<=args.epsilon_final<=args.epsilon_start<=1 and 0<args.decay_fraction<=1 and all(np.isfinite(b) and b>0 for b in args.beta) and len(set(args.beta))==len(args.beta)):
        p.error('Invalid settings; use 0 < low < high, high+low < 1, positive beta and valid learning parameters.')
    check()
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    if (out/'scores.csv').exists(): p.error('Choose a new output directory')
    settings = model_settings(args.beta)
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config['model_settings'] = settings
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    rows=[]
    rows.extend(evaluate(args,lambda e,o,t,r:fixed_policy(o,t),'fixed',0))
    rows.extend(evaluate(args,lambda e,o,t,r:heuristic_policy(o,t,e.capacity),'heuristic',0))
    for setting in settings:
        kind,beta = setting['algorithm'],setting['beta']
        print(f'{kind} beta={beta}',flush=True)
        agent=train(args,kind,beta)
        np.savez_compressed(out/setting['filename'],w=agent.w,algorithm=kind,threshold=args.threshold,
                            beta=beta,setting_id=setting['setting_id'])
        rows.extend(evaluate(args,lambda e,o,t,r:greedy_action(agent.values(e.augmented(o) if kind=='fair' else o),r),kind,beta))
    if args.dqn_model:
        from models import load_agent
        mode,algorithm,values=load_agent(args.dqn_model)
        if (mode,algorithm)!=('large','dqn'): p.error('Provide a Large DQN checkpoint')
        rows.extend(evaluate(args,lambda e,o,t,r:greedy_action(values(o),r),'dqn-frozen',0))
    write_csv(out/'scores.csv',rows)
    summary=[]
    for name,b in dict.fromkeys((r['algorithm'],r['beta']) for r in rows):
        group=[r for r in rows if (r['algorithm'],r['beta'])==(name,b)]
        summary.append(dict(algorithm=name,beta=b,**{k:float(np.nanmean([r[k] for r in group])) for k in group[0] if k not in ('algorithm','beta','episode')}))
    write_csv(out/'summary.csv',summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5))
    for name in dict.fromkeys(r['algorithm'] for r in summary):
        group=[r for r in summary if r['algorithm']==name]
        ax.scatter([r['mean_queue'] for r in group],[r['overdue_car_ticks'] for r in group],label=name)
        for r in group:
            if r['beta']: ax.annotate(f"#{args.beta.index(r['beta'])+1}",(r['mean_queue'],r['overdue_car_ticks']),xytext=(4,4),textcoords='offset points',fontsize=8)
    ax.set(xlabel='Mean total queue (lower is better)',ylabel='Overdue car-ticks per episode (lower is better)',title='Congestion vs. long waits'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'tradeoff.png',dpi=150); plt.close(fig)
    print(f'Saved {out}')

if __name__=='__main__': main()
