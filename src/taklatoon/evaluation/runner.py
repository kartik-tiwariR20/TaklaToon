"""Matched evaluation, predictions recorded before real actions, repeatable replay."""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import time
import platform
import numpy as np
import torch
from taklatoon.config import EnvConfig, PhysicsParams
from taklatoon.env import TaklaToonEnv
from taklatoon.recording import TransitionRecorder
from taklatoon.models.ensemble import Ensemble
from taklatoon.models.analytical import AnalyticalModel
from taklatoon.planning.mpc import MPC, PlannerConfig, project
from taklatoon.training.adaptation import Adapter
from taklatoon.training.offline import write_json
from taklatoon.policies import scripted_action

METHODS = ('active','random','frozen','scripted-probe','analytical')


@dataclass(frozen=True)
class Budget:
    steps: int = 400
    probes: int = 60
    update_interval: int = 5
    gradient_steps: int = 2

    def __post_init__(self):
        if not 0<=self.probes<self.steps or min(self.update_interval,self.gradient_steps)<1:
            raise ValueError('Invalid interaction/update budget')


def tasks(levels=('gap',), seeds=3, configurations=3, seed=10000, layout="standard"):
    """Explicit extrapolation from normal-training randomization, not unseen layouts."""
    if not 1<=configurations<=20 or seeds<1:
        raise ValueError('Use 1–20 configurations and at least one seed')
    result=[]
    for level in levels:
        for i in range(configurations):
            # Hold out contrasting parameter combinations (outside normal randomization).
            g = 780+i*22 if i%2==0 else 1190+i*8
            j = 550+((i*17)%45)
            d = 2.8+((i*13)%15)/10
            physics = PhysicsParams(g,j,d)
            # Feasibility check exclusively belongs to the evaluator.
            env=TaklaToonEnv(config=EnvConfig(level=level,physics_override=physics,layout=layout))
            try:
                o,_=env.reset(seed=seed)
                for _ in range(600):
                    o,_,done,trunc,info=env.step(scripted_action(o,level))
                    if done or trunc: break
                if not info['success']:
                    raise ValueError(f'Reference cannot solve {level} configuration {i}')
            finally: env.close()
            for s in range(seeds):
                result.append({'id':f'{level}-{i}-{s}','level':level,'layout':layout,'physics':asdict(physics),'seed':seed+i*seeds+s})
    return result


def run_task(checkpoint, task, method, output, budget=None, planner_config=None, demo=False):
    budget, planner_config = budget or Budget(), planner_config or PlannerConfig()
    if method not in METHODS: raise ValueError('Unknown method')
    torch.set_num_threads(1)
    output=Path(output)
    model=AnalyticalModel() if method=='analytical' else Ensemble.load(checkpoint)
    planner=MPC(model,planner_config,task['seed'])
    adapter=Adapter(model,task['seed'],budget.update_interval,budget.gradient_steps) if method in ('active','random','scripted-probe') else None
    rng=np.random.default_rng(task['seed'])
    base=TaklaToonEnv(config=EnvConfig(level=task['level'],layout=task.get('layout','standard'),physics_override=PhysicsParams(**task['physics']),max_steps=budget.steps),render_mode='human' if demo else None)
    env=TransitionRecorder(base,output,method)
    failures=0; reward_sum=0.; success=False; errors=[]; planning=[]; updates=[]; action=0; used=0; phase_errors={'probe':[],'solve':[]}
    try:
        obs,_=env.reset(seed=task['seed'])
        if demo:
            import pygame
            renderer=base._renderer
            renderer.seed=task["seed"]
            renderer.show_physics=False
            renderer.record_path=str(output)
            clock=pygame.time.Clock()
        with (output/'predictions.jsonl').open('w') as log:
            for step in range(budget.steps):
                if demo:
                    if any(e.type==pygame.QUIT or (e.type==pygame.KEYDOWN and e.key==pygame.K_ESCAPE) for e in pygame.event.get()): break
                probe=step<budget.probes
                phase='probe' if probe else 'solve'
                start=time.perf_counter()
                if probe and method in ('random','scripted-probe','analytical','frozen'):
                    # Frozen gets identical random probe actions but no training.
                    if method in ('random','frozen'):
                        if step%5==0: action=int(rng.integers(6))
                    else: action=(2,0,3,0,1,0)[(step//10)%6]
                    if demo:
                        _,unc,paths=planner.rollout(obs,np.full((1,planner_config.horizon),action))
                        planner.last_paths=paths[:,0]; planner.last_disagreement=float(unc[0])
                else: action=planner.select(obs,probe=probe)
                elapsed=time.perf_counter()-start; planning.append(elapsed)
                with torch.no_grad():
                    state=torch.as_tensor(obs).expand(model.size,1,-1)
                    a=torch.tensor([action])
                    pred=project(state,model.predict(state,a),a)
                    mean=pred.mean(0)[0]; disagreement=float(pred[:,:,:4].var(0,unbiased=False).mean())
                if demo:
                    renderer.controller=f'{method.upper()} / {phase.upper()}'
                    renderer.agent_status=f'{step+1}/{budget.steps} actions | {failures} falls'
                    renderer.agent_paths=planner.last_paths
                    renderer.agent_error=errors[-1] if errors else None
                    renderer.agent_disagreement=disagreement
                # Prediction above is made before the real action; logged alongside observed target.
                target,reward,done,trunc,info=env.step(action)
                used=step+1; reward_sum+=reward
                error=float((mean[:4]-torch.as_tensor(target[:4])).square().mean())
                errors.append(error); phase_errors[phase].append(error)
                start=time.perf_counter()
                changed=adapter.observe(obs,action,target) if adapter else False
                if method=='analytical': model.observe(obs,action,target); changed=True
                update=time.perf_counter()-start if changed else 0.; updates.append(update)
                log.write(json.dumps({'step':used,'episode_id':env.episode_id,'phase':phase,'action':action,
                    'prediction':mean.tolist(),'observed':target.tolist(),'motion_mse':error,'disagreement':disagreement,
                    'planning_seconds':elapsed,'update_seconds':update,'updated':changed},allow_nan=False)+'\n')
                obs=target
                if demo: clock.tick(30)
                if info['success']:
                    success=True
                    if demo:
                        renderer.agent_error=error
                        renderer.agent_status=f'{used}/{budget.steps} actions | {failures} falls'
                        base.render()
                        until=time.monotonic()+2
                        while time.monotonic()<until:
                            if any(e.type==pygame.QUIT or (e.type==pygame.KEYDOWN and e.key==pygame.K_ESCAPE) for e in pygame.event.get()): break
                            clock.tick(30)
                    break
                if done or trunc:
                    failures+=int(info['event']=='fall')
                    if used<budget.steps:
                        obs,_=env.reset(seed=task['seed']); planner.previous=None
    finally: env.close()
    result={'task':task,'method':method,'success':success,'interactions':used,'steps_to_success':used if success else None,
        'failures':failures,'return':reward_sum,'prediction_mse':float(np.mean(errors)) if errors else None,
        'phase_mse':{k:float(np.mean(x)) if x else None for k,x in phase_errors.items()},
        'planning_seconds':sum(planning),'update_seconds':sum(updates),'planned_budget':asdict(budget),'planner':asdict(planner_config),
        'checkpoint':str(Path(checkpoint).resolve()) if method!='analytical' else None,
        'interrupted':used<budget.steps and not success}
    write_json(output/'result.json',result)
    return result


def evaluate(checkpoint, output, task_list, methods=METHODS, budget=None, planner_config=None):
    if not task_list or not methods or len(set(methods))!=len(methods) or not set(methods)<=set(METHODS):
        raise ValueError('Provide nonempty tasks and distinct known methods')
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    budget,planner_config=budget or Budget(),planner_config or PlannerConfig()
    manifest={'tasks':task_list,'methods':list(methods),'budget':asdict(budget),'planner':asdict(planner_config),
              'checkpoint':str(Path(checkpoint).resolve()),'checkpoint_sha256':hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
              'hardware':platform.machine(),'python':platform.python_version(),'torch':str(torch.__version__),'numpy':np.__version__,
              'offline_training':torch.load(checkpoint,map_location='cpu',weights_only=True).get('metadata',{}),
              'scope':'Explicit held-out physics configurations; layout recorded per task. Alternate layouts are not used by the default training pipeline.'}
    write_json(output/'manifest.json',manifest)
    rows=[]
    for task in task_list:
        for method in methods:
            result=run_task(checkpoint,task,method,output/task['id']/method,budget,planner_config)
            rows.append(result)
            print(f"{task['id']} {method}: success={result['success']} actions={result['interactions']} falls={result['failures']}",flush=True)
    summary={}
    for method in methods:
        group=[r for r in rows if r['method']==method]
        summary[method]={'runs':len(group),'success_rate':float(np.mean([r['success'] for r in group])),
                         'mean_budget_censored_steps':float(np.mean([r['interactions'] for r in group])),
                         'std_budget_censored_steps':float(np.std([r['interactions'] for r in group])),
                         'mean_prediction_mse':float(np.mean([r['prediction_mse'] for r in group])),
                         'mean_failures':float(np.mean([r['failures'] for r in group])),
                         'mean_planning_seconds':float(np.mean([r['planning_seconds'] for r in group])),
                         'mean_update_seconds':float(np.mean([r['update_seconds'] for r in group]))}
    write_json(output/'results.json',rows); write_json(output/'summary.json',summary)
    return summary
