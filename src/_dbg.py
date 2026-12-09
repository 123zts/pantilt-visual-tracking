import sys
sys.path.insert(0, r"D:\PanTiltTracker\src")
import numpy as np
from pantilt_env import PanTiltEnv

e = PanTiltEnv(160)
o = e.reset(seed=0)
print("start angles", np.round(o["angles"], 3), "gt", np.round(o["gt_pixel"], 1), "ctrl", np.round(e.data.ctrl, 3))
for i in range(6):
    o, _ = e.step([0.2, 0.0])
    print("after step %d: angles=%s ctrl=%s gt=%s" % (
        i + 1, np.round(o["angles"], 3), np.round(e.data.ctrl, 3),
        None if o["gt_pixel"] is None else np.round(o["gt_pixel"], 1)))
print("--- 相机世界位姿 ---")
import mujoco
mujoco.mj_forward(e.model, e.data)
print("cam_xpos", np.round(e.data.cam_xpos[e.cam_eye], 3))
print("cam_xmat", np.round(e.data.cam_xmat[e.cam_eye].reshape(3, 3), 3))
e.close()
