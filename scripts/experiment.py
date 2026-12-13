"""Collect, train and compare from a single checked-in TOML config."""
import argparse
from pathlib import Path
import shutil
import sys
import tomllib
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from taklatoon.cli import collect
from taklatoon.models.ensemble import train_ensemble
from taklatoon.training.offline import TrainingConfig
from taklatoon.evaluation.runner import Budget, evaluate, tasks
from taklatoon.planning import PlannerConfig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/pilot.toml'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,help='Reuse a trained ensemble instead of collecting and training')
    args=parser.parse_args()
    with args.config.open('rb') as stream: cfg=tomllib.load(stream)
    expected={'collection','training','planner','adaptation','evaluation'}
    if set(cfg)!=expected: parser.error(f'Expected sections: {sorted(expected)}')
    budget=Budget(**cfg['adaptation']); plan=PlannerConfig(**cfg['planner'])
    ev=dict(cfg['evaluation']); methods=ev.pop('methods')
    task_list=tasks(**ev)
    train=dict(cfg['training']); size=train.pop('members'); train_config=TrainingConfig(**train)
    args.output.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(args.config,args.output/'config.toml')
    checkpoint=args.checkpoint
    if checkpoint is None:
        dirs={}
        for i,level in enumerate(cfg['collection']['levels']):
            # Stable ordering gives the same training seeds as the original pilot.
            start={'gap':100,'motion':300,'jump':500}[level]
            episodes=cfg['collection']['gap_episodes' if level=='gap' else 'other_episodes']
            for policy in ('random','scripted') if level=='gap' else ('scripted','random'):
                seed=start if (level=='gap' and policy=='random') or (level!='gap' and policy=='scripted') else start+100
                path=args.output/'data'/f'{level}-{policy}'
                max_steps=cfg['collection']['random_steps'] if policy=='random' or level=='gap' else 600
                collect(SimpleNamespace(level=level,layout='standard',policy=policy,randomize=True,preset='normal',
                    episodes=episodes,seed=seed,max_steps=max_steps,output=path))
                dirs[(level,policy)] = path
        order=[('gap','random'),('gap','scripted'),('jump','scripted'),('motion','scripted'),('jump','random'),('motion','random')]
        train_ensemble([dirs[k] for k in order if k in dirs],args.output/'training',train_config,size)
        checkpoint=args.output/'training'/'ensemble.pt'
    evaluate(checkpoint,args.output/'evaluation',task_list,methods,budget,plan)


if __name__=='__main__': main()
