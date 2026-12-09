import sys
sys.path.insert(0, r"D:\PanTiltTracker\src")
import numpy as np, mujoco
from pantilt_env import PanTiltEnv

e = PanTiltEnv(160)
m, d = e.model, e.data
print("nu", m.nu, "actuator_trnid", m.actuator_trnid, "gainprm", np.round(m.actuator_gainprm,3), "biasprm", np.round(m.actuator_biasprm,3))
print("ctrlrange", m.actuator_ctrlrange, "forcerange", m.actuator_forcerange)
print("jnt range", m.jnt_range, "damping", m.dof_damping, "armature", m.dof_armature)
e.reset(seed=0)
d.ctrl[:] = [0.8, 0.0]
for i in range(50):
    mujoco.mj_step(m, d)
print("after 50 steps with ctrl=0.8: qpos", np.round(d.qpos[:2],3), "qvel", np.round(d.qvel[:2],3), "actuator_force", np.round(d.actuator_force,3))
# 直接积分看力矩是否够
e.reset(seed=0)
d.qfrc_applied[:] = 0
for i in range(50):
    d.ctrl[:] = [0.8, 0.0]
    mujoco.mj_step(m, d)
    if i % 10 == 0:
        print(" step", i, "qpos", round(float(d.qpos[0]),3), "force", np.round(d.actuator_force,3))
e.close()
