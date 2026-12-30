"""Portable, non-pickle checkpoints used by the GUI. No student TODOs."""
from pathlib import Path
import numpy as np


def save_agent(path, agent, mode, algorithm):
    data = dict(mode=mode, algorithm=algorithm, version=2)
    if algorithm == 'tabular':
        data.update(keys=np.asarray(list(agent.q), dtype=int).reshape(-1, 9 if mode=='large' else 5),
                    q=np.asarray(list(agent.q.values())).reshape(-1,2))
    elif algorithm.startswith('linear'):
        data['w'] = agent.w
    elif algorithm in ('dqn','dqn-linear'):
        data.update({k:v.detach().numpy() for k,v in agent.online.state_dict().items()})
    else:
        raise ValueError(algorithm)
    np.savez_compressed(path, **data)


def load_agent(path):
    from agents import state_key, features
    with np.load(Path(path), allow_pickle=False) as f:
        mode, algorithm = str(f['mode']), str(f['algorithm'])
        if int(f['version']) != 2 or mode not in ('small','medium','large'):
            raise ValueError('Unsupported checkpoint')
        if algorithm == 'tabular':
            table = dict(zip(map(tuple,f['keys']), f['q']))
            values = lambda obs: table.get(state_key(obs, mode), np.zeros(2))
        elif algorithm in ('linear-basic','linear-improved'):
            w = f['w']
            values = lambda obs: np.array([w @ features(obs,a,algorithm=='linear-improved') for a in range(2)])
        elif algorithm in ('dqn','dqn-linear'):
            # NumPy inference, so demo/GUI do not require PyTorch.
            params = [(f[f'layers.{i}.weight'], f[f'layers.{i}.bias']) for i in (0,2,4)]
            def values(obs):
                x = np.asarray(obs, dtype=np.float32)
                for i,(w,b) in enumerate(params):
                    x = w @ x + b
                    if i < 2 and algorithm == 'dqn': x = np.maximum(x,0)
                return x
        else:
            raise ValueError('Unsupported algorithm')
    return mode, algorithm, values
