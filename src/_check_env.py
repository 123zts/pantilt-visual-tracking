import sys
sys.path.insert(0, r"D:\PanTiltTracker\src")
import numpy as np
from pantilt_env import PanTiltEnv

e = PanTiltEnv(image_size=160)
obs = e.reset(seed=0, mode="figure8")
print("image", obs["image"].shape, obs["image"].dtype, "range", obs["image"].min(), obs["image"].max())
print("angles", np.round(obs["angles"], 3), "gt_pixel", None if obs["gt_pixel"] is None else np.round(obs["gt_pixel"], 1))
# 校准：看两轴分别对像素的影响
import mujoco
def probe(dpan, dtilt, steps=5):
    e.reset(seed=0, mode="figure8")
    p0 = e.gt_pixel()
    for _ in range(steps):
        e.step([dpan, dtilt])
    p1 = e.gt_pixel()
    return None if (p0 is None or p1 is None) else (p1 - p0)
print("dpan=+0.1 -> dpix", probe(0.1, 0))
print("dtilt=+0.1 -> dpix", probe(0.0, 0.1))
e.close()
