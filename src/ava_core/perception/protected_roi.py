"""Explicitly configured protected micro-ROI change sentinel."""
from __future__ import annotations
from typing import Any
import numpy as np
from ava_core.contracts.models import NormalizedBox
from ava_core.perception.triggers import TriggerResult

def union_area(boxes:list[NormalizedBox])->float:
    xs=sorted({v for b in boxes for v in (b.x1,b.x2)}); total=0.
    for x1,x2 in zip(xs,xs[1:]):
        spans=sorted((b.y1,b.y2) for b in boxes if b.x1<x2 and b.x2>x1); covered=0.
        if spans:
            a,z=spans[0]
            for y1,y2 in spans[1:]:
                if y1>z: covered+=z-a; a,z=y1,y2
                else: z=max(z,y2)
            covered+=z-a
        total+=(x2-x1)*covered
    return total

class ProtectedMicroROISentinel:
    """Detect changes only in user/template configured regions; does not infer semantics."""
    def __init__(self,regions:list[NormalizedBox],pixel_delta_threshold:int=24,min_changed_fraction:float=.01,
                 min_mean_delta:float=3.,cooldown_ms:int=0,max_total_area_ratio:float=.15):
        if not regions: raise ValueError("at least one protected ROI is required")
        if union_area(regions)>max_total_area_ratio: raise ValueError("protected ROI area cap exceeded")
        self.regions=[b.model_copy(update={"region_id":b.region_id or f"protected_{i}"}) for i,b in enumerate(regions)]
        self.pixel_delta_threshold=pixel_delta_threshold; self.min_changed_fraction=min_changed_fraction
        self.min_mean_delta=min_mean_delta; self.cooldown_ms=cooldown_ms; self.max_total_area_ratio=max_total_area_ratio; self.reset()
    @property
    def policy_id(self): return "protected_micro_roi"
    def config_dict(self)->dict[str,Any]:
        return {"policy_id":self.policy_id,"regions":[b.model_dump() for b in self.regions],
            "pixel_delta_threshold":self.pixel_delta_threshold,"min_changed_fraction":self.min_changed_fraction,
            "min_mean_delta":self.min_mean_delta,"cooldown_ms":self.cooldown_ms,"max_total_area_ratio":self.max_total_area_ratio}
    def reset(self): self.refs={}; self.last={}
    def evaluate(self,loaded,attention=None):
        image=loaded.image; h,w=image.shape[:2]; ts=loaded.frame.timestamp_relative_ms; hits=[]; audit=[]
        for b in self.regions:
            x1=max(0,min(w-1,int(round(b.x1*w)))); x2=max(x1+1,min(w,int(round(b.x2*w))))
            y1=max(0,min(h-1,int(round(b.y1*h)))); y2=max(y1+1,min(h,int(round(b.y2*h))))
            crop=image[y1:y2,x1:x2]; key=b.region_id; ref=self.refs.get(key)
            if ref is None or ref.shape!=crop.shape: self.refs[key]=crop.copy(); audit.append({"region_id":key,"status":"initialized"}); continue
            delta=np.abs(crop.astype(np.int16)-ref.astype(np.int16)); fraction=float((delta.max(axis=2)>=self.pixel_delta_threshold).mean()); mean=float(delta.mean())
            changed=fraction>=self.min_changed_fraction and mean>=self.min_mean_delta
            if changed and ts-self.last.get(key,-10**12)>=self.cooldown_ms:
                hits.append(b); self.refs[key]=crop.copy(); self.last[key]=ts
                audit.append({"region_id":key,"status":"triggered","changed_fraction":fraction,"mean_delta":mean})
            else: audit.append({"region_id":key,"status":"cooldown" if changed else "unchanged","changed_fraction":fraction,"mean_delta":mean})
        if not hits: return TriggerResult(False,max((a.get("mean_delta",0.) for a in audit),default=0.),reason="protected_roi_no_change",metadata={"protected_roi_checks":audit})
        box=NormalizedBox(x1=min(b.x1 for b in hits),y1=min(b.y1 for b in hits),x2=max(b.x2 for b in hits),y2=max(b.y2 for b in hits),region_id="protected_union")
        return TriggerResult(True,max(a["mean_delta"] for a in audit if a["status"]=="triggered"),event_type="protected_micro_roi_change",
            reason=f"protected_regions={len(hits)}",region=box,regions=hits,protected_regions=hits,
            region_ids=[b.region_id for b in hits],attribution_candidates=["protected_micro_roi"],metadata={"protected_roi_checks":audit})
