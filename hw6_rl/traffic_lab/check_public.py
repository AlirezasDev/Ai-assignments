"""Provided checks and ordered TODO checks. --through 9 enables the tabular stage."""
import argparse
import tempfile
from pathlib import Path
import numpy as np
from agents import (TabularQ, LinearQ, greedy_action, epsilon_greedy, epsilon_at,
                    features, basic_features, extra_features, state_key, train_step,
                    evaluate_episode, KEY_COUNTS)
from traffic_env import TrafficEnv
from models import save_agent, load_agent


def provided():
    from demo import greedy_demo_action
    from run_experiment import evaluation_seeds
    rng=np.random.default_rng(2026)
    choices=[greedy_demo_action([0.,0.],rng) for _ in range(100)]
    assert set(choices)=={0,1}
    rng=np.random.default_rng(2026)
    assert choices==[greedy_demo_action([0.,0.],rng) for _ in range(100)]
    assert greedy_demo_action([-3.,-1.],rng)==1
    seeds=[tuple(s.generate_state(4)) for final in (False,True)
           for s in evaluation_seeds(0,0,final)]
    assert len(set(seeds))==4
    for mode in ('small','medium','large'):
        env=TrafficEnv(mode,horizon=1); o=env.reset(7); assert o.shape==(9,)
        _,_,term,trunc,_=env.step(0); assert trunc and not term
    q,p,r,info=TrafficEnv.transition([2,0,0,0],0,1,[1,0,0,0],2)
    assert p==1 and tuple(q)==(2,0,0,0) and info.served==0 and info.dropped==1 and np.isclose(r,-1.4)
    env=TrafficEnv('large',rate_change=1.); o=env.reset(8); nxt,*_=env.step(0)
    assert not np.array_equal(o[4:8],nxt[4:8])
    env=TrafficEnv('large',rate_change=0.,arrival_low=.3,arrival_high=.3); o=env.reset(8); nxt,*_=env.step(0)
    assert np.allclose(nxt[4:8],.3)
    from dqn import DQNAgent
    import torch
    a=DQNAgent(0); o=TrafficEnv().reset(0)
    assert a.values(o).shape==(2,) and np.isfinite(a.values(o)).all()
    before=[p.detach().clone() for p in a.online.parameters()]
    for _ in range(504): a.update(o,1,-1.,o,False)
    assert a.updates==2 and a.samples==64 and all(p.grad is None for p in a.target.parameters())
    assert any(not torch.equal(p,b) for p,b in zip(a.online.parameters(),before))
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'dqn.npz'; save_agent(path,a,'large','dqn'); m,n,v=load_agent(path)
        assert (m,n)==('large','dqn') and np.allclose(v(o),a.values(o),atol=1e-5)
    # The affine control has the same architecture dimensions and parameter count.
    b=DQNAgent(0,nonlinear=False)
    assert sum(p.numel() for p in b.online.parameters())==sum(p.numel() for p in a.online.parameters())==4930
    x=np.array([.2,.3,.4,.5,.1,.2,.3,.4,0.],dtype=np.float32)
    y=x.copy(); y[:4]=[.8,.7,.6,.5]
    def phase_effect(agent,z):
        z1=z.copy(); z1[8]=1
        return np.diff(agent.values(z1))[0]-np.diff(agent.values(z))[0]
    assert np.isclose(phase_effect(b,x),phase_effect(b,y),atol=1e-6)
    for _ in range(504): b.update(o,1,-1.,o,False)
    assert b.updates==2 and b.samples==64
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'linear.npz'; save_agent(path,b,'large','dqn-linear'); m,n,v=load_agent(path)
        assert (m,n)==('large','dqn-linear') and np.allclose(v(o),b.values(o),atol=1e-5)
    print('Provided checks passed')


def student(through):
    rng=np.random.default_rng(42); o=TrafficEnv('small').reset(7); nxt=o.copy(); nxt[0]=.5
    def run(n, fn):
        if n<=through:
            fn(); print(f'TODO {n:02d}: passed')
    def t1():
        assert greedy_action(np.array([-3.,-1.]),rng)==1
        assert {greedy_action(np.ones(2),rng) for _ in range(80)}=={0,1}
    def t2():
        assert epsilon_greedy(np.array([1.,4.]),0,rng)==1
        assert {epsilon_greedy(np.array([1.,4.]),1,rng) for _ in range(80)}=={0,1}
    def t3():
        assert np.allclose([epsilon_at(t,10,.9,.1) for t in (0,5,10,20)],[.9,.5,.1,.1])
    def t4():
        assert state_key(o,'small')==(0,0,0,0,0)
        assert state_key(nxt,'small')==(1,0,0,0,0)
        x=np.array([1.,.5,0.,.25,.1,.3,.5,1.,1.])
        assert state_key(x,'medium')==(12,6,0,3,1)
        assert state_key(x,'large')==(7,4,0,2,0,1,2,4,1)
        assert KEY_COUNTS['large']==5120000
    def t5():
        a=TabularQ('small',.1,.9,rng)
        assert np.all(a.values(o)==0) and len(a.q)==0
        a.q[state_key(o,'small')]=np.array([3.,2.]); assert np.allclose(a.values(o),[3,2])
    def t6():
        a=TabularQ('small',.1,.9,rng); a.q[state_key(nxt,'small')]=np.array([5.,-1.])
        assert np.isclose(a.target(-1,nxt,False),3.5) and a.target(-1,nxt,True)==-1
    def t7():
        a=TabularQ('small',.1,.9,rng); a.q[state_key(nxt,'small')]=np.array([5.,-1.])
        a.update(o,0,-1.,nxt,True); assert np.allclose(a.values(o),[-.1,0])
        a.update(o,1,-1.,nxt,False); assert np.allclose(a.values(o),[-.1,.35])
        assert len(a.visited)==1 and len(a.updated)==2
    def t8():
        class Probe:
            def act(self, obs, eps):
                assert eps==.25; return 0
            def update(self, obs, a, r, nxt, terminal):
                assert a==0 and not terminal; self.called=True
        a=Probe(); env=TrafficEnv('small',horizon=1,fixed_arrival=1.)
        obs=env.reset(3); new,done=train_step(env,a,obs,.25)
        assert done and a.called and np.allclose(new[:4],.5)
    def t9():
        env=TrafficEnv('small',horizon=2,fixed_arrival=1.); obs=env.reset(3)
        a=TabularQ('small',.1,.9,rng)
        result=evaluate_episode(env,obs,lambda s,t,r:0,rng,.9,a)
        # queues: [1,1,1,1] then [1,2,1,2], reward -.4 and -.6
        assert np.allclose(result,[-.5,-.94,5.,0.,0.,2.,1.,1.]) and not a.q and not a.visited
    def t10():
        x=np.array([.1,.2,.3,.4,.5,.6,.7,.8,1.]); f=basic_features(x)
        assert f.shape==(14,) and np.allclose(f,[1,.1,.2,.3,.4,.5,.6,.7,.8,1,.05,.12,.21,.32])
    def t11():
        a=o.copy(); a[:4]=[1,0,1,0]; b=a.copy(); b[8]=1
        c=o.copy(); c[:4]=[0,1,0,1]; d=c.copy(); d[8]=1
        fs=[extra_features(x) for x in (a,b,c,d)]
        assert all(f.shape==(2,) and np.isfinite(f).all() and np.max(np.abs(f))<=1+1e-8 for f in fs)
        assert np.any(np.abs((fs[0]-fs[1])-(fs[2]-fs[3]))>1e-8), 'Need phase/queue interaction'
    def t12():
        for improved in (False,True):
            n=16 if improved else 14
            f0,f1=features(nxt,0,improved),features(nxt,1,improved)
            assert f0.shape==f1.shape==(2*n,) and np.all(f0[n:]==0) and np.all(f1[:n]==0)
            assert np.allclose(f0[:n],f1[n:]) and np.allclose(f0[:14],basic_features(nxt))
    def t13():
        for improved in (False,True):
            a=LinearQ(.1,.9,rng,improved); a.w[:]=np.arange(len(a.w))*.1
            assert np.allclose(a.values(nxt),[a.w@features(nxt,i,improved) for i in range(2)])
    def t14():
        for improved in (False,True):
            a=LinearQ(.1,.9,rng,improved); f=features(o,1,improved)
            a.update(o,1,-1.,nxt,True); assert np.allclose(a.w,-.1*f)
            before=a.w.copy(); target=-1+.9*max(a.values(nxt)); delta=target-before@features(o,0,improved)
            a.update(o,0,-1.,nxt,False); assert np.allclose(a.w,before+.1*delta*features(o,0,improved))
    for n,f in enumerate((t1,t2,t3,t4,t5,t6,t7,t8,t9,t10,t11,t12,t13,t14),1): run(n,f)
    print(f'Student checks through TODO {through:02d} passed (not a performance guarantee)')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--provided',action='store_true'); p.add_argument('--through',type=int,choices=range(1,15),default=14); a=p.parse_args()
    provided()
    if not a.provided: student(a.through)
