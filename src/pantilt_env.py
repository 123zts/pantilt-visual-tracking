"""二自由度云台视觉跟踪 —— MuJoCo 仿真环境。

- 相机装在俯仰臂上（真实云台就是这样），所以图像本身随云台转动
- 目标是 mocap 刚体，可按脚本轨迹移动（圆周 / 8 字 / 随机游走）
- 观测：相机图像 (H,W,3 uint8) + 当前两轴角度
- 动作：两轴目标角度增量（弧度），由位置伺服执行
"""
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "models" / "pantilt.xml"


class PanTiltEnv:
    def __init__(self, image_size=160, frame_skip=10, fovy=62.0, limit_deg=60.0):
        self.model = mujoco.MjModel.from_xml_path(str(MODEL))
        self.data = mujoco.MjData(self.model)
        self.image_size = int(image_size)
        self.frame_skip = int(frame_skip)
        self.fovy = float(fovy)
        self.renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)

        self.cam_eye = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "eye")
        self.cam_side = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "side")
        self.pan_j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pan")
        self.tilt_j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "tilt")
        self.pan_q = int(self.model.jnt_qposadr[self.pan_j])
        self.tilt_q = int(self.model.jnt_qposadr[self.tilt_j])
        self.mocap_id = 0
        self.limit = np.deg2rad(limit_deg)
        self.focal = self.image_size / (2.0 * np.tan(np.deg2rad(self.fovy) / 2.0))
        self.steps = 0

    # ---------- 目标轨迹 ----------
    def _set_target(self, t, params):
        az = params["az_amp"] * np.sin(params["az_w"] * t + params["phase"])
        el = params["el_amp"] * np.sin(params["el_w"] * t + 1.7 * params["phase"])
        r = params["radius"]
        pos = np.array([r * np.cos(el) * np.cos(az),
                        r * np.cos(el) * np.sin(az),
                        0.10 + r * np.sin(el) + params["z_bias"]])
        self.data.mocap_pos[self.mocap_id] = pos
        self.target_pos = pos

    def randomize_appearance(self, rng, strength=1.0):
        """随机化：小球颜色、光照方向与强度、地面纹理、相机位置（模拟真机部署误差）。"""
        ball_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        # 随机色相（保持高饱和），部分场景仍为红色
        hue = rng.uniform(0, 1)
        import colorsys
        r, g, b = colorsys.hsv_to_rgb(hue, rng.uniform(0.75, 1.0), rng.uniform(0.75, 1.0))
        self.model.geom_rgba[ball_gid] = [r, g, b, 1.0]
        # 光照
        self.model.light_diffuse[0] = rng.uniform(0.5, 1.0) * np.array([1.0, 0.98, 0.92])
        az = rng.uniform(0, 2 * np.pi)
        d = np.array([np.cos(az) * 0.6, np.sin(az) * 0.6, -1.0])
        self.model.light_dir[0] = d / np.linalg.norm(d)
        # 地面纹理亮度
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "grid")
        base = rng.uniform(0.12, 0.45)
        self.model.mat_rgba[gid] = [base, base, base * 1.05, 1.0]
        # 相机安装误差
        self.model.cam_pos[self.cam_eye] = np.array([rng.uniform(-0.006, 0.006),
                                                     rng.uniform(-0.006, 0.006),
                                                     0.050 + rng.uniform(-0.004, 0.004)])

    def sample_params(self, rng, mode="figure8"):
        base = dict(radius=0.55, z_bias=0.16, phase=float(rng.uniform(0, 2 * np.pi)))
        if mode == "circle":
            base.update(az_amp=0.50, az_w=0.42, el_amp=0.30, el_w=0.34)
        elif mode == "figure8":
            base.update(az_amp=0.55, az_w=0.42, el_amp=0.36, el_w=0.42)
        else:  # sweep
            base.update(az_amp=0.65, az_w=0.33, el_amp=0.42, el_w=0.30)
        return base

    # ---------- 相机投影（真值像素，仅用于评估） ----------
    def gt_pixel(self):
        mujoco.mj_forward(self.model, self.data)
        c = self.data.cam_xpos[self.cam_eye]
        R = self.data.cam_xmat[self.cam_eye].reshape(3, 3)
        p = R.T @ (self.target_pos - c)
        if p[2] >= -1e-6:
            return None
        u = self.image_size / 2 + self.focal * p[0] / (-p[2])
        v = self.image_size / 2 - self.focal * p[1] / (-p[2])
        return np.array([u, v])

    def render_eye(self):
        self.renderer.update_scene(self.data, camera=self.cam_eye)
        return self.renderer.render()

    def render_side(self):
        self.renderer.update_scene(self.data, camera=self.cam_side)
        return self.renderer.render()

    # ---------- 接口 ----------
    def reset(self, seed=None, mode="figure8", randomize=False, random_start=False):
        rng = np.random.default_rng(seed)
        if randomize:
            self.randomize_appearance(rng)
        mujoco.mj_resetData(self.model, self.data)
        self.params = self.sample_params(rng, mode)
        self.t = 0.0
        self.steps = 0
        # 云台回中位（random_start 时故意看向别处，用来训练/测试"主动搜索"）
        if random_start:
            self.data.qpos[self.pan_q] = rng.uniform(-1.25, 1.25)
            self.data.qpos[self.tilt_q] = rng.uniform(-0.45, 0.45)
        else:
            self.data.qpos[self.pan_q] = 0.0
            self.data.qpos[self.tilt_q] = 0.0
        self.data.ctrl[:] = [self.data.qpos[self.pan_q], self.data.qpos[self.tilt_q]]
        self._set_target(0.0, self.params)
        mujoco.mj_forward(self.model, self.data)
        return self.observe()

    def observe(self):
        image = self.render_eye().copy()
        return {
            "image": image,
            "angles": np.array([self.data.qpos[self.pan_q], self.data.qpos[self.tilt_q]]),
            "gt_pixel": self.gt_pixel(),
            "target_pos": self.target_pos.copy(),
        }

    def step(self, action_delta):
        ctrl = self.data.ctrl.copy()
        ctrl[0] = np.clip(ctrl[0] + float(action_delta[0]),
                          self.model.actuator_ctrlrange[0, 0], self.model.actuator_ctrlrange[0, 1])
        ctrl[1] = np.clip(ctrl[1] + float(action_delta[1]),
                          self.model.actuator_ctrlrange[1, 0], self.model.actuator_ctrlrange[1, 1])
        self.data.ctrl[:] = ctrl
        dt = self.model.opt.timestep * self.frame_skip
        for _ in range(self.frame_skip):
            self.t += self.model.opt.timestep
            self._set_target(self.t, self.params)
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        return self.observe(), dt

    def close(self):
        try:
            self.renderer.close()
        except Exception:
            pass
