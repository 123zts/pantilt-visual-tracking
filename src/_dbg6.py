import sys
sys.path.insert(0, r"D:\PanTiltTracker\src")
import numpy as np
from pantilt_env import PanTiltEnv
from pantilt_pid import IBVSController, detect_red

env = PanTiltEnv(160)
ctrl = IBVSController(env, gain=1.0, ki=0.0, lead=2.0)
ctrl.calibrate()
ctrl.reset()
obs = env.reset(seed=7)
for i in range(60):
    uv, area = detect_red(obs["image"])
    v = None
    if ctrl.prev_uv is not None and uv is not None:
        v = (uv - ctrl.prev_uv) / 0.02
    dq = ctrl.act(uv)
    obs, _ = env.step(dq)
    if i % 10 == 0:
        print("i=%2d uv=%s v_img=%s dq=%s err=%s" % (
            i, None if uv is None else np.round(uv,1),
            None if v is None else np.round(v,1), np.round(dq,4),
            None if uv is None else np.round(uv-80,1)))
ctrls = ctrl
env.close()
