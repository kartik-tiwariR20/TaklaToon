"""Free-running ensemble diagnostics on recorded action windows."""
import numpy as np
import torch
from taklatoon.planning.mpc import project


@torch.no_grad()
def rollout_metrics(model, data, indices, horizon=15):
    if horizon < 1: raise ValueError('horizon must be positive')
    chosen=np.zeros(len(data.actions),dtype=bool); chosen[indices]=True
    starts=np.arange(max(0,len(data.actions)-horizon+1))
    valid=np.ones(len(starts),dtype=bool)
    for t in range(horizon):
        valid &= chosen[starts+t] & (data.episode_ids[starts]==data.episode_ids[starts+t])
    starts=starts[valid]
    available=len(starts)
    if available>256: starts=starts[np.linspace(0,available-1,256,dtype=int)]
    result={'horizon':horizon,'windows':len(starts),'available_windows':available,'by_step':[]}
    if not len(starts): return result
    initial=torch.from_numpy(data.observations[starts]); raw=initial.expand(model.size,-1,-1).clone(); projected=raw.clone()
    for t in range(horizon):
        actions=torch.from_numpy(data.actions[starts+t]); target=torch.from_numpy(data.next_observations[starts+t])
        raw=model.predict(raw,actions); projected=project(projected,model.predict(projected,actions),actions)
        def mse(x):
            value=float((x[:,:4]-target[:,:4]).square().mean())
            return value if np.isfinite(value) else None
        result['by_step'].append({'step':t+1,'raw_mse':mse(raw.mean(0)), 'projected_mse':mse(projected.mean(0)),
            'persistence_mse':mse(initial)})
    return result
