import sys
sys.path.insert(0, r"D:\PanTiltTracker\src")
import numpy as np, mujoco
from pantilt_env import PanTiltEnv
e = PanTiltEnv(160); m,d = e.model, e.data
e.reset(seed=0)
d.ctrl[:] = [0.8, 0.0]
qs, vs = [], []
for i in range(150):
    mujoco.mj_step(m, d); qs.append(float(d.qpos[0])); vs.append(float(d.qvel[0]))
qs=np.array(qs)
print("step response: final qpos=%.4f  max overshoot=%.4f  max|qvel|=%.2f" % (qs[-1], qs.max()-0.8 if qs.max()>0.8 else 0.0, max(abs(np.array(vs)))))
print("qpos trace (every 15 steps):", np.round(qs[::15],3))
e.close()
