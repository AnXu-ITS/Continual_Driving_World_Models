"""Deterministic 10 ms virtual plant. Mirrors allocation-free C target runtime.

This is a limited longitudinal interaction task, not a road-grade dynamics model
and not an exact copy of the old 200 ms toy/SUMO plant.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Initial:
    x: float = 0.
    v: float = 11.
    gap_trail: float = -8.
    v_trail: float = 12.5
    gap_lead: float = 28.
    v_lead: float = 12.5

class Plant:
    dt = .01
    def __init__(self, regime='N', initial=Initial(), max_ticks=600):
        if regime not in ['N','S','N_return']:
            raise ValueError('Declared development regimes only')
        self.regime, self.initial, self.max_ticks = regime, initial, max_ticks
        self.x,self.v=initial.x,initial.v
        self.xt,self.vt=initial.x-initial.gap_trail,initial.v_trail
        self.xl,self.vl=initial.x+initial.gap_lead,initial.v_lead
        self.lane,self.intent,self.actual=0.,0.,0.
        self.tick,self.dwell,self.done,self.termination=0,0,False,'running'

    def observe(self):
        return np.array([self.x,self.v,self.lane,self.x-self.xt,self.vt,
                         self.xl-self.x,self.vl,self.intent],dtype=np.float64)

    def step(self, approved):
        if not np.isfinite(approved) or abs(approved)>2:
            raise ValueError('Plant accepts bounded, finite approved commands only')
        self.actual+=float(np.clip(approved-self.actual,-.2,.2))
        if not self.done:
            self.intent=float(self.lane<1 and self.x-self.xt>-10)
            trail_a=float(np.clip(.5*(12.5-self.vt)-(2.0 if self.regime!='S' else .3)*self.intent,-2.,2.))
            lead_a=float(np.clip(.3*(12.5-self.vl),-2.,2.))
            self.v=float(np.clip(self.v+self.actual*self.dt,0,25)); self.x+=self.v*self.dt
            self.vt=float(np.clip(self.vt+trail_a*self.dt,0,25)); self.xt+=self.vt*self.dt
            self.vl=float(np.clip(self.vl+lead_a*self.dt,0,25)); self.xl+=self.vl*self.dt
            safe=(self.x-self.xt>=3 and self.xl-self.x>=3 and self.intent and .6*self.vt<=self.v<=1.5*self.vt)
            self.dwell=self.dwell+1 if safe else 0
            if self.dwell>=100:self.lane,self.done,self.termination=1.,True,'merged'
            if self.xl-self.x<=.5:self.done,self.termination=True,'contact'
            if self.tick+1>=self.max_ticks and not self.done:self.done,self.termination=True,'timeout'
        self.tick+=1
        return self.observe(),self.done,{'termination':self.termination,'requested':approved,'applied':self.actual}
