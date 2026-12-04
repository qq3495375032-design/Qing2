from __future__ import annotations
import numpy as np
import pytest
from ava_core.contracts import Frame, NormalizedBox
from ava_core.perception import FusionTrigger, MotionTrajectoryTrigger, ProtectedMicroROISentinel, ROIBudgetGuard, SceneProfile
from ava_core.sources import LoadedFrame

def loaded(idx, image):
    h,w=image.shape[:2]
    return LoadedFrame(frame=Frame(frame_id=f"f{idx}",recording_id="fusion",source_id="test",domain="real_video",
        source_frame_index=idx,timestamp_relative_ms=idx*250,width=w,height=h,image_ref=f"f{idx}.png",image_sha256=f"h{idx}"),image=image)

def test_scene_profile_defaults_and_override():
    assert "motion_trajectory" not in SceneProfile.create("ui_stateful").enabled_branches
    assert "motion_trajectory" in SceneProfile.create("fixed_camera_outdoor").enabled_branches
    with pytest.raises(ValueError):
        SceneProfile.create("ui_stateful", {"unknown": True})

def test_protected_roi_area_union_and_cap():
    a=NormalizedBox(x1=0,y1=0,x2=.1,y2=.1,region_id="a")
    b=NormalizedBox(x1=.05,y1=0,x2=.15,y2=.1,region_id="b")
    sentinel=ProtectedMicroROISentinel([a,b])
    assert sentinel.config_dict()["policy_id"] == "protected_micro_roi"
    with pytest.raises(ValueError):
        ProtectedMicroROISentinel([NormalizedBox(x1=0,y1=0,x2=.5,y2=.5)])

def test_fusion_protected_roi_has_separate_slot_and_metadata():
    class Stub:
        policy_id="stub"
        def config_dict(self): return {"policy_id":"stub"}
        def reset(self): pass
        def evaluate(self, loaded, attention=None):
            box=NormalizedBox(x1=.4,y1=.4,x2=.6,y2=.6,region_id="ordinary")
            from ava_core.perception import TriggerResult
            return TriggerResult(True,.5,region=box,regions=[box],event_type="ordinary_change")
    protected=ProtectedMicroROISentinel([NormalizedBox(x1=.01,y1=.01,x2=.05,y2=.05,region_id="alarm")],
        pixel_delta_threshold=1,min_changed_fraction=.01,min_mean_delta=0)
    image=np.zeros((100,100,3),dtype=np.uint8)
    protected.evaluate(loaded(0,image))
    changed=image.copy(); changed[1:5,1:5]=255
    fusion=FusionTrigger("fixed_camera_outdoor",{"hybrid_attention_v1":Stub(),"motion_trajectory":MotionTrajectoryTrigger()},
        protected_branch=protected,budget_guard=ROIBudgetGuard(max_rois=2,global_width=20))
    result=fusion.evaluate(loaded(1,changed))
    assert result.triggered
    assert result.metadata["scene_profile"]=="fixed_camera_outdoor"
    assert result.metadata["budget"]["protected_area_ratio"] <= .15
    assert "protected_micro_roi" in result.attribution_candidates

def test_motion_branch_rejects_stationary_sequence():
    branch=MotionTrajectoryTrigger(min_samples=3)
    base=np.zeros((120,200,3),dtype=np.uint8)
    for i in range(5):
        result=branch.evaluate(loaded(i,base))
    assert not result.triggered
