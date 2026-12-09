import sys
sys.path.insert(0, r"D:\PanTiltTracker\src")
import numpy as np, mujoco
from pantilt_env import PanTiltEnv
e = PanTiltEnv(160); m, d = e.model, e.data
print("nq", m.nq, "nv", m.nv, "nu", m.nu, "nbody", m.nbody, "njnt", m.njnt)
print("jnt_type", m.jnt_type, "jnt_qposadr", m.jnt_qposadr, "jnt_dofadr", m.jnt_dofadr)
print("body names", [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)])
e.reset(seed=0)
d.ctrl[:] = [0.8, 0.0]
mujoco.mj_forward(m, d)
print("ncon", d.ncon)
for i in range(d.ncon):
    c = d.contact[i]
    print("  contact", mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom1), "<->",
          mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, c.geom2), "dist", round(float(c.dist),4))
for k in range(5):
    mujoco.mj_step(m, d)
    print("step", k, "qpos", np.round(d.qpos[:2],4), "qvel", np.round(d.qvel[:2],3),
          "qfrc_act", np.round(d.qfrc_actuator[:2],3), "efc", np.round(d.efc_force[:4],3) if d.nefc else None)
e.close()
