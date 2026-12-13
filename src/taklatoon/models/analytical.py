"""Observation-only parameter fitting baseline for the known game family.

Estimates gravity, takeoff velocity and ground drag from observed transitions.
No hidden coefficients or simulator calls. Approximate box contacts.
"""
import numpy as np
import torch
from collections import deque


class AnalyticalModel:
    size = 2

    def __init__(self):
        self.gravity, self.jump, self.drag = 1000., 520., 5.
        self.samples = [deque(maxlen=128) for _ in range(3)]

    def observe(self, x, a, y):
        # In-flight velocity difference, excluding landing and takeoff.
        if x[4]<.5 and y[4]<.5 and x[1]>.05:
            g = (x[3]-y[3])*1200*30
            if 300<=g<=2200: self.samples[0].append(g)
        if x[4]>.5 and x[7]<.5 and a>=3 and y[4]<.5:
            j = y[3]*1200+self.gravity/30
            if 250<=j<=800: self.samples[1].append(j)
        if x[4]>.5 and y[4]>.5 and a==0 and abs(x[2])>.05 and 0<y[2]/x[2]<=1:
            d = -30*np.log(y[2]/x[2])
            if 0<=d<=15: self.samples[2].append(d)
        for i,key in enumerate(('gravity','jump','drag')):
            if self.samples[i]: setattr(self,key,float(np.median(self.samples[i])))

    def predict(self, before, actions):
        # Approximate four public fixed substeps, with box contacts handled by MPC projection.
        x,y,vx,vy = [before[...,i] for i in range(4)]
        grounded = before[...,4]>.5
        jump = grounded & (before[...,7]<.5) & (actions>=3)
        vx,vy = vx*300, torch.where(jump,self.jump,before[...,3]*1200)
        active_ground = grounded & ~jump
        direction = ((actions==2)|(actions==5)).float()-((actions==1)|(actions==4)).float()
        for _ in range(4):
            vx = ((vx+direction*torch.where(active_ground,1800.,990.)/120)*torch.where(active_ground,np.exp(-self.drag/120),1.)).clamp(-300,300)
            vy = torch.where(active_ground,0.,vy-self.gravity/120)
            x = x+vx/120/1200
            y = y+vy/120/600
        # Gravity begins after walking off an edge (projection marks airborne).
        result = before.clone()
        result[...,0],result[...,1],result[...,2],result[...,3] = x,y,vx/300,vy/1200
        return result
