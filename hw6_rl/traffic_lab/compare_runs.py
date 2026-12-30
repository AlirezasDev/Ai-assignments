"""Overlay learning curves from different experiment directories."""
import argparse, csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',nargs='+',type=Path,required=True)
    p.add_argument('--mode',choices=('small','medium','large'),required=True)
    p.add_argument('--algorithm',required=True)
    p.add_argument('--metric',choices=('reward_per_step','mean_queue','dropped_per_episode','coverage','unseen_rate'),default='reward_per_step')
    p.add_argument('--output',type=Path,default=Path('comparison.png'))
    a=p.parse_args(); fig,ax=plt.subplots(figsize=(8,4.5))
    for path in a.runs:
        with (path/'summary.csv').open() as f:
            rows=sorted((r for r in csv.DictReader(f) if r['mode']==a.mode and r['algorithm']==a.algorithm and r[a.metric]),key=lambda r:int(r['steps']))
        if not rows: p.error(f'No matching results in {path}')
        ax.plot([int(r['steps']) for r in rows],[float(r[a.metric]) for r in rows],marker='o',label=path.name)
    ax.set(title=f'{a.mode} / {a.algorithm}',xlabel='Training interactions',ylabel=a.metric); ax.legend(); fig.tight_layout(); a.output.parent.mkdir(parents=True,exist_ok=True); fig.savefig(a.output,dpi=150); plt.close(fig)

if __name__=='__main__': main()
