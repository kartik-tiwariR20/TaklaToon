"""Receding-horizon control with public geometry and model-only rollouts."""
from dataclasses import dataclass
import numpy as np
import torch


@dataclass(frozen=True)
class PlannerConfig:
    horizon: int = 24
    candidates: int = 96
    method: str = 'shooting'
    iterations: int = 3
    block: int = 4

    def __post_init__(self):
        if min(self.horizon, self.candidates, self.iterations, self.block) < 1 or self.candidates < 6:
            raise ValueError('Invalid planner budget')
        if self.method not in ('shooting', 'cem'):
            raise ValueError('Unknown planner')


def project(before, after, action):
    """Public box/floor constraints, not a simulated lookahead.

    Correct penetrations and stationary grounded drift. Leave jump velocities
    and airborne acceleration to the learned predictor.
    """
    out = after.clone()
    x = out[..., 0].clamp(16/1200, 1184/1200)
    y = out[..., 1]
    vx = out[..., 2].clamp(-1, 1)
    vy = out[..., 3].clamp(-2, 1)
    floor = torch.full_like(y, -10.)
    for j in (9, 13, 17):
        l = before[..., 0]+before[..., j]
        r = before[..., 0]+before[..., j+1]
        top = before[..., 1]+before[..., j+2]+22/600
        overlap = (x+15/1200 > l) & (x-15/1200 < r) & (before[..., j+3] > .5)
        floor = torch.where(overlap & (before[..., 1] >= top-.015), torch.maximum(floor, top), floor)
    jump = (action >= 3) & (before[..., 7] < .5) & (before[...,4] > .5)
    standing = (before[...,4] > .5) & ~jump & ((before[...,1]-floor).abs() < .015)
    landing = (y <= floor) & (vy <= 0)
    grounded = standing | landing
    y = torch.where(grounded, floor, y)
    vy = torch.where(grounded, 0., vy)
    dx, dy = x-before[...,0], y-before[...,1]
    out[...,0], out[...,1], out[...,2], out[...,3] = x,y,vx,vy
    out[...,4] = grounded.float()
    out[...,5:7] = before[...,5:7]-torch.stack((dx,dy),-1)
    out[...,7] = (action >= 3).float()
    motion = (before[...,16] < .5)
    inside = (out[...,5].abs() <= 42/1200) & grounded & (vx.abs() < 35/300)
    out[...,8] = torch.where(motion & inside, (before[...,8]+1/6).clamp(max=1), 0.)
    for j in (9,13,17):
        out[...,j:j+3] = torch.where(before[...,j+3:j+4] > .5,
            before[...,j:j+3]-torch.stack((dx,dx,dy),-1), 0.)
    return out


class MPC:
    def __init__(self, model, config=None, seed=42, projection=True):
        self.model, self.config = model, config or PlannerConfig()
        self.rng = np.random.default_rng(seed)
        self.projection = projection
        self.previous = None
        self.last_paths = None
        self.last_disagreement = 0.

    @torch.no_grad()
    def rollout(self, observation, sequences):
        e, n = self.model.size, len(sequences)
        state = torch.as_tensor(observation, dtype=torch.float32).expand(e,n,-1).clone()
        actions = torch.as_tensor(sequences, dtype=torch.long)
        total = torch.zeros(e,n)
        alive = torch.ones(e,n,dtype=torch.bool)
        paths = []
        disagreement = torch.zeros(n)
        motion = observation[16] < .5
        for a in actions.T:
            pred = self.model.predict(state,a)
            if self.projection:
                pred = project(state,pred,a)
            pred = torch.nan_to_num(pred, nan=0., posinf=10., neginf=-10.)
            pred = torch.where(alive[...,None], pred, state)
            paths.append(pred[...,:2])
            progress = state[...,5].abs()-pred[...,5].abs()
            success = ((pred[...,8]>=.999) if motion else ((pred[...,5].abs()<=42/1200)&(pred[...,4]>.5)))
            fall = pred[...,1] < -80/600
            # Penalize going below a landing surface before clearing a gap.
            danger = (pred[...,1] < .22) & (pred[...,4]<.5)
            total += alive * (progress*25 - .008 + 12*success - 12*fall - .18*danger)
            disagreement += pred[...,:4].var(0,unbiased=False).div(torch.tensor([.02,.04,.3,.2]).square()).mean(-1)
            alive &= ~(success|fall)
            state = pred
        if motion:
            total -= alive * (state[...,2].abs() * torch.exp(-state[...,5].abs()*20)*.8)
        else:
            # A low airborne state near the gap is precarious even beyond the horizon.
            total -= alive * torch.relu(.28-state[...,1])*8
        disagreement /= len(paths)
        scores = total.mean(0)-.25*total.std(0,unbiased=False)
        return scores.numpy(), disagreement.numpy(), torch.stack(paths,dim=2).numpy()

    def select(self, observation, probe=False):
        cfg = self.config
        n,h = cfg.candidates,cfg.horizon
        blocks = (h+cfg.block-1)//cfg.block
        probs = np.full((blocks,6),1/6.)
        best_score, best = -np.inf,None
        for _ in range(cfg.iterations if cfg.method=='cem' else 1):
            seq = np.stack([self.rng.choice(6,n,p=p) for p in probs],axis=1)
            seq = np.repeat(seq,cfg.block,axis=1)[:,:h]
            # Always include sustained directions and representative delayed jumps.
            for a in range(6): seq[a] = a
            for i, t in enumerate(range(0,h,2),6):
                if i>=n: break
                seq[i] = 2
                seq[i,t] = 5
            if self.previous is not None and n>6:
                seq[-1] = np.r_[self.previous[1:],self.previous[-1]]
            goal, uncertainty, paths = self.rollout(observation,seq)
            score = .35*goal + np.minimum(uncertainty,5.) if probe else goal
            idx = int(np.argmax(score))
            if score[idx]>best_score:
                best_score, best = float(score[idx]),seq[idx].copy()
                self.last_paths = paths[:,idx].copy()
                self.last_disagreement = float(uncertainty[idx])
            if cfg.method=='cem':
                elite = seq[np.argsort(score)[-max(2,n//10):],::cfg.block]
                counts = np.stack([(elite==a).mean(0) for a in range(6)],axis=1)
                probs = .3*probs+.7*counts
        self.previous = best
        return int(best[0])
