import sys
sys.path.insert(0, r"D:\PanTiltTracker\src")
import numpy as np, mujoco
from pantilt_env import PanTiltEnv
e = PanTiltEnv(160); m, d = e.model, e.data
e.reset(seed=0); d.ctrl[:] = [0.8, 0.0]
qs = []
for i in range(150):
    mujoco.mj_step(m, d); qs.append(float(d.qpos[0]))
qs = np.array(qs); t = np.arange(len(qs)) * m.opt.timestep
idx = np.argmax(qs > 0.72)
print("到 90%% 时间: %.3f s | 终值 %.3f | 超调 %.1f%% | 最大角速度 %.1f rad/s" % (
    t[idx] if idx > 0 else -1, qs[-1], max(0, (qs.max() - 0.8) / 0.8 * 100), float(np.abs(np.diff(qs) / m.opt.timestep).max())))
print("trace:", np.round(qs[::10], 3))
e.close()
