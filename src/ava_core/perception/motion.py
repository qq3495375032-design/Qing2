"""Low-resource directional-motion event branch; not a semantic object tracker."""
from __future__ import annotations
from collections import deque
from math import hypot
from typing import Any
import numpy as np
from ava_core.contracts.models import NormalizedBox
from ava_core.perception.triggers import TriggerResult

class MotionTrajectoryTrigger:
    def __init__(self,grid_rows:int=24,grid_cols:int=40,diff_threshold:float=.075,min_active_cells:int=2,
                 min_samples:int=3,min_displacement:float=.035,min_linearity:float=.62,max_gap_ms:int=1500,
                 cooldown_ms:int=350,max_active_fraction:float=.35,pad_cells:int=1):
        if grid_rows<2 or grid_cols<2 or min_samples<2 or max_gap_ms<=0: raise ValueError("invalid motion configuration")
        self.grid_rows,self.grid_cols=grid_rows,grid_cols; self.diff_threshold=diff_threshold; self.min_active_cells=min_active_cells
        self.min_samples,self.min_displacement=min_samples,min_displacement; self.min_linearity=min_linearity
        self.max_gap_ms,self.cooldown_ms=max_gap_ms,cooldown_ms; self.max_active_fraction=max_active_fraction; self.pad_cells=pad_cells; self.reset()
    @property
    def policy_id(self): return "motion_trajectory"
    def config_dict(self)->dict[str,Any]:
        return {"policy_id":self.policy_id,"grid_rows":self.grid_rows,"grid_cols":self.grid_cols,"diff_threshold":self.diff_threshold,
            "min_active_cells":self.min_active_cells,"min_samples":self.min_samples,"min_displacement":self.min_displacement,
            "min_linearity":self.min_linearity,"max_gap_ms":self.max_gap_ms,"cooldown_ms":self.cooldown_ms,"max_active_fraction":self.max_active_fraction}
    def reset(self): self.prev=None; self.history=deque(maxlen=self.min_samples); self.last_active=None; self.last_emit=None; self.track_id=0
    def _grid(self,image):
        a=image.astype(np.float32)/255.; gray=.299*a[:,:,0]+.587*a[:,:,1]+.114*a[:,:,2]; h,w=gray.shape
        re=np.linspace(0,h,self.grid_rows+1,dtype=int); ce=np.linspace(0,w,self.grid_cols+1,dtype=int)
        return np.array([[gray[re[r]:max(re[r]+1,re[r+1]),ce[c]:max(ce[c]+1,ce[c+1])].mean()
            for c in range(self.grid_cols)] for r in range(self.grid_rows)],dtype=np.float32)
    def evaluate(self,loaded,attention=None):
        ts=loaded.frame.timestamp_relative_ms; cur=self._grid(loaded.image)
        if self.prev is None: self.prev=cur; return TriggerResult(False,0.,reason="motion_reference_initialized")
        diff=np.abs(cur-self.prev); self.prev=cur; active=diff>=self.diff_threshold; coords=np.argwhere(active); fraction=len(coords)/active.size
        if len(coords)<self.min_active_cells or fraction>self.max_active_fraction:
            if self.last_active is not None and ts-self.last_active>self.max_gap_ms: self.history.clear(); self.track_id+=1; self.last_active=None
            return TriggerResult(False,float(diff.max()),reason="motion_below_threshold_or_global")
        if self.last_active is not None and ts-self.last_active>self.max_gap_ms: self.history.clear(); self.track_id+=1; self.last_emit=None
        cx=float(coords[:,1].mean())/self.grid_cols; cy=float(coords[:,0].mean())/self.grid_rows
        self.history.append((ts,cx,cy)); self.last_active=ts
        if len(self.history)<self.min_samples: return TriggerResult(False,float(diff[active].mean()),reason="motion_track_building",metadata={"track_id":self.track_id})
        p=list(self.history); path=sum(hypot(p[i][1]-p[i-1][1],p[i][2]-p[i-1][2]) for i in range(1,len(p)))
        net=hypot(p[-1][1]-p[0][1],p[-1][2]-p[0][2]); linear=net/path if path else 0.
        if net<self.min_displacement or linear<self.min_linearity: return TriggerResult(False,linear,reason="motion_not_directional",metadata={"track_id":self.track_id,"linearity":linear})
        if self.last_emit is not None and ts-self.last_emit<self.cooldown_ms: return TriggerResult(False,linear,reason="motion_cooldown")
        ys,xs=coords[:,0],coords[:,1]; r0=max(0,int(ys.min())-self.pad_cells); c0=max(0,int(xs.min())-self.pad_cells)
        r1=min(self.grid_rows,int(ys.max())+1+self.pad_cells); c1=min(self.grid_cols,int(xs.max())+1+self.pad_cells)
        box=NormalizedBox(x1=c0/self.grid_cols,y1=r0/self.grid_rows,x2=c1/self.grid_cols,y2=r1/self.grid_rows,region_id=f"motion_{self.track_id}")
        self.last_emit=ts
        return TriggerResult(True,round(linear,6),event_type="motion_trajectory_event",reason="directional_motion",
            region=box,regions=[box],region_ids=[box.region_id],attribution_candidates=["motion_trajectory"],
            metadata={"track_id":self.track_id,"linearity":round(linear,6),"net_displacement":round(net,6)})
