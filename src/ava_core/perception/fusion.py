"""Experimental pluggable fusion layer (feature branch only)."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any
from ava_core.contracts.models import NormalizedBox
from ava_core.perception.triggers import TriggerResult

class SceneProfile(str, Enum):
    UI_STATEFUL = "ui_stateful"
    FIXED_CAMERA_OUTDOOR = "fixed_camera_outdoor"
    HANDHELD_MOVING = "handheld_moving"

DEFAULT_BRANCHES = {
    SceneProfile.UI_STATEFUL: {"hybrid_attention_v1": True, "motion_trajectory": False, "protected_micro_roi": True},
    SceneProfile.FIXED_CAMERA_OUTDOOR: {"hybrid_attention_v1": True, "motion_trajectory": True, "protected_micro_roi": True},
    SceneProfile.HANDHELD_MOVING: {"hybrid_attention_v1": True, "motion_trajectory": True, "protected_micro_roi": True},
}

@dataclass(frozen=True)
class Candidate:
    branch: str
    event_type: str
    box: NormalizedBox
    score: float
    timestamp_ms: int
    source_key: str
    protected: bool = False
    global_shift: bool = False

@dataclass(frozen=True)
class BudgetResult:
    selected: tuple[Candidate, ...]
    suppressed: tuple[Candidate, ...]
    full_frame_fallback: bool
    pixel_ratio: float
    protected_area_ratio: float
    audit: tuple[dict[str, Any], ...]

def _union_pixels(boxes, width, height):
    import numpy as np
    mask = np.zeros((height, width), dtype=bool)
    for b in boxes:
        x1=max(0,min(width-1,int(round(b.x1*width)))); x2=max(x1+1,min(width,int(round(b.x2*width))))
        y1=max(0,min(height-1,int(round(b.y1*height)))); y2=max(y1+1,min(height,int(round(b.y2*height))))
        mask[y1:y2,x1:x2]=True
    return int(mask.sum())

class ROIBudgetGuard:
    def __init__(self, max_rois=3, budget_ratio=.85, protected_area_cap=.15, global_width=320, cooldown_ms=500, breakthrough=.75):
        if max_rois < 1 or not 0 < budget_ratio <= 1 or not 0 <= protected_area_cap <= 1:
            raise ValueError("invalid ROI budget settings")
        self.max_rois=max_rois; self.budget_ratio=budget_ratio; self.protected_area_cap=protected_area_cap
        self.global_width=global_width; self.cooldown_ms=cooldown_ms; self.breakthrough=breakthrough; self.reset()
    def reset(self): self.last_served={}
    def config_dict(self):
        return {"max_rois":self.max_rois,"budget_ratio":self.budget_ratio,"protected_area_cap":self.protected_area_cap,
                "global_width":self.global_width,"cooldown_ms":self.cooldown_ms,"breakthrough":self.breakthrough}
    def select(self, candidates, width, height):
        from ava_core.perception.protected_roi import union_area
        protected=[c for c in candidates if c.protected]; ordinary=[c for c in candidates if not c.protected]
        p_area=union_area([c.box for c in protected])
        if p_area > self.protected_area_cap: raise ValueError("protected ROI area cap exceeded")
        thumb_w=min(width,self.global_width); thumb_h=max(1,round(height*thumb_w/width)); global_px=thumb_w*thumb_h
        budget=int(width*height*self.budget_ratio); selected=sorted(protected,key=lambda c:(-c.score,c.source_key)); audit=[]
        eligible=[]
        for c in ordinary:
            key=(c.branch,c.event_type,c.source_key); last=self.last_served.get(key)
            if last is not None and c.timestamp_ms-last < self.cooldown_ms and c.score < self.breakthrough:
                audit.append({"source_key":c.source_key,"decision":"suppressed_cooldown"}); continue
            eligible.append(c)
        eligible.sort(key=lambda c:(-c.score,c.branch,c.source_key))
        if self.max_rois == 1:
            if eligible:
                leader=eligible[0]
                peripheral=next((c for c in eligible[1:] if c.box.iou(leader.box)<.35),None)
                if peripheral and self.last_served.get((leader.branch,leader.event_type,leader.source_key),0) % 2:
                    selected.append(peripheral)
                else: selected.append(leader)
        elif eligible:
            leader=eligible[0]; selected.append(leader)
            peripheral=next((c for c in eligible[1:] if c.box.iou(leader.box)<.35),None)
            if peripheral: selected.append(peripheral)
            selected.extend(c for c in eligible[1:] if c is not peripheral and c.box.iou(leader.box)<.35)
            selected=selected[:len(protected)+self.max_rois]
        def total(): return global_px+_union_pixels([c.box for c in selected],width,height)
        while total()>budget and any(not c.protected for c in selected):
            i=next(i for i in range(len(selected)-1,-1,-1) if not selected[i].protected)
            audit.append({"source_key":selected[i].source_key,"decision":"suppressed_budget"}); selected.pop(i)
        fallback=total()>budget or total()>=width*height
        if fallback: selected=[]; ratio=1.; audit.append({"decision":"full_frame_fallback"})
        else: ratio=total()/float(width*height)
        for c in selected:
            if not c.protected: self.last_served[(c.branch,c.event_type,c.source_key)]=c.timestamp_ms
            audit.append({"source_key":c.source_key,"decision":"selected"})
        suppressed=tuple(c for c in candidates if c not in selected)
        for c in suppressed:
            if not any(a.get("source_key")==c.source_key for a in audit): audit.append({"source_key":c.source_key,"decision":"suppressed_not_selected"})
        return BudgetResult(tuple(selected),suppressed,fallback,round(ratio,6),round(p_area,6),tuple(audit))

class FusionTrigger:
    """Runs existing trigger policies in parallel and applies bounded ROI arbitration."""
    def __init__(self, profile, branches, protected_branch=None, budget_guard=None, overrides=None):
        self.profile=SceneProfile(profile); self.branches=dict(branches); self.protected_branch=protected_branch
        self.guard=budget_guard or ROIBudgetGuard(); self.overrides=dict(overrides or {})
        defaults=DEFAULT_BRANCHES[self.profile]
        self.enabled={k:self.overrides.get(k,v) for k,v in defaults.items()}
        if any(v and k not in self.branches and not(k=="protected_micro_roi" and protected_branch) for k,v in self.enabled.items()):
            raise ValueError("enabled branch implementation missing")
    @property
    def policy_id(self): return "pluggable_fusion_v1"
    def config_dict(self):
        return {"policy_id":self.policy_id,"scene_profile":self.profile.value,"enabled_branches":self.enabled,
                "branch_configs":{k:v.config_dict() for k,v in self.branches.items() if self.enabled.get(k)},
                "protected_config":self.protected_branch.config_dict() if self.protected_branch else None,
                "budget_guard":self.guard.config_dict()}
    def reset(self):
        for b in self.branches.values(): b.reset()
        if self.protected_branch: self.protected_branch.reset()
        self.guard.reset()
    def evaluate(self, loaded, attention=None):
        results=[]
        for name, enabled in sorted(self.enabled.items()):
            if not enabled: continue
            branch=self.protected_branch if name=="protected_micro_roi" else self.branches.get(name)
            if branch is None: continue
            result=branch.evaluate(loaded,attention=attention)
            if result.triggered: results.append((name,result))
        candidates=[]
        for name,r in results:
            boxes=r.protected_regions if name=="protected_micro_roi" else (r.regions or ([r.region] if r.region else []))
            for i,b in enumerate(boxes):
                candidates.append(Candidate(name,r.event_type,b,r.change_score,loaded.frame.timestamp_relative_ms,
                    b.region_id or f"{name}:{r.event_type}:{i}",name=="protected_micro_roi",r.is_global_shift))
        if not candidates:
            return TriggerResult(False,max((r.change_score for _,r in results),default=0),reason="fusion_no_candidates",
                metadata={"scene_profile":self.profile.value,"enabled_branches":self.enabled})
        decision=self.guard.select(candidates,loaded.frame.width,loaded.frame.height)
        meta={"scene_profile":self.profile.value,"enabled_branches":self.enabled,
              "ego_motion_status":"reserved_unverified" if self.profile is SceneProfile.HANDHELD_MOVING else "not_applicable",
              "budget":{"normal_budget_ratio":self.guard.budget_ratio,"pixel_ratio":decision.pixel_ratio,"protected_area_ratio":decision.protected_area_ratio,
                        "full_frame_fallback":decision.full_frame_fallback},
              "budget_audit":list(decision.audit),
              "suppressed_candidates":[{"branch":c.branch,"source_key":c.source_key} for c in decision.suppressed],
              "branch_results":{n:{"reason":r.reason,"metadata":r.metadata} for n,r in results}}
        if decision.full_frame_fallback:
            full=NormalizedBox(x1=0,y1=0,x2=1,y2=1,region_id="full_frame_fallback")
            return TriggerResult(True,1.,event_type="fusion_full_frame_fallback",reason="normal_budget_exceeded",
                region=full,regions=[full],region_ids=[full.region_id],is_global_shift=True,metadata=meta)
        selected=list(decision.selected)
        if not selected: return TriggerResult(False,0.,reason="fusion_suppressed",metadata=meta)
        union=NormalizedBox(x1=min(c.box.x1 for c in selected),y1=min(c.box.y1 for c in selected),
            x2=max(c.box.x2 for c in selected),y2=max(c.box.y2 for c in selected),region_id="fusion_union")
        return TriggerResult(True,max(c.score for c in selected),event_type="fusion_visual_event",
            reason=f"selected={len(selected)} suppressed={len(decision.suppressed)}",region=union,
            regions=[c.box for c in selected],region_ids=[c.box.region_id or c.source_key for c in selected],
            attribution_candidates=sorted({c.branch for c in selected}),is_global_shift=any(c.global_shift for c in selected),metadata=meta)
