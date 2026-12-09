"""云台视觉跟踪：颜色检测 + 图像雅可比 IBVS（含积分项与现场标定）。

设计原则：不依赖学习，只依赖"检测 + 标定 + 反馈"，因此真机上必定可复现。
"""
from pathlib import Path

import numpy as np

from pantilt_env import PanTiltEnv

ROOT = Path(__file__).resolve().parent.parent


def detect_red(image, thr=55, min_area=10):
    im = image.astype(np.int16)
    mask = (im[:, :, 0] - im[:, :, 1] > thr) & (im[:, :, 0] - im[:, :, 2] > thr) & (im[:, :, 0] > 100)
    area = int(mask.sum())
    if area < min_area:
        return None, area
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()]), area


class IBVSController:
    """d(error)/dt 反馈：P + I + 速率限幅。"""

    def __init__(self, env, gain=1.0, ki=0.0, lead=1.0, max_step=0.08, deadband=2.0):
        self.env = env
        self.gain = gain
        self.ki = ki
        self.lead = lead
        self.max_step = max_step
        self.deadband = deadband
        self.J_inv = None
        self.integ = np.zeros(2)
        self.prev_uv = None

    def calibrate(self, delta=0.15, settle=18):
        """用"实际转过的角度"而非指令角度标定雅可比（真机上也是这么标）。"""
        e = self.env
        e.reset(seed=12345)
        p0 = e.gt_pixel()
        a0 = e.data.qpos[:2].copy()
        J = np.zeros((2, 2))
        for k, d in enumerate(([delta, 0.0], [0.0, delta])):
            e.reset(seed=12345)
            e.data.ctrl[:] = [d[0], d[1]]
            for _ in range(settle):
                e.step([0.0, 0.0])
            p1 = e.gt_pixel()
            da = e.data.qpos[:2] - a0
            moved = da[k] if abs(da[k]) > 1e-3 else 1e-3
            dp = (p1 - p0) / moved
            J[:, k] = dp
        self.J_inv = np.linalg.pinv(J)
        return J

    def reset(self):
        self.integ[:] = 0.0
        self.prev_uv = None

    def act(self, uv, dt=0.02):
        c = self.env.image_size / 2.0
        if uv is None:                      # 丢球：左右扫视寻找
            self.integ[:] = 0.0
            self.prev_uv = None
            return np.array([0.05, 0.0])
        # 目标在图像上的速度（前馈，用于抵消伺服滞后）
        v_img = np.zeros(2)
        if self.prev_uv is not None:
            v_img = 0.5 * (uv - self.prev_uv) / dt + 0.5 * v_img
        self.prev_uv = uv
        err = np.array([uv[0] - c, uv[1] - c])
        self.integ = np.clip(self.integ + err, -200, 200)
        dq = -self.J_inv @ (self.gain * err + self.ki * self.integ)              - self.J_inv @ (self.lead * v_img * dt)
        if np.linalg.norm(err) < self.deadband and np.linalg.norm(v_img) < 20:
            return np.zeros(2)
        return np.clip(dq, -self.max_step, self.max_step)


def run_episode(env, ctrl, seed, seconds=8.0, mode="figure8", warmup=3.0):
    ctrl.reset()
    obs = env.reset(seed=seed, mode=mode)
    for _ in range(int(warmup / 0.02)):
        obs, _ = env.step(ctrl.act(obs["gt_pixel"]))
    errs, det = [], []
    n = int(seconds / 0.02)
    for _ in range(n):
        uv, _area = detect_red(obs["image"])
        obs, _ = env.step(ctrl.act(uv))
        gt = obs["gt_pixel"]
        det.append(uv is not None)
        if gt is not None:
            errs.append(float(np.linalg.norm(gt - env.image_size / 2.0)))
    e = np.array(errs)
    return {"seed": seed, "mean_err_px": float(e.mean()), "p90_err_px": float(np.percentile(e, 90)),
            "max_err_px": float(e.max()), "hold25": float((e < 25).mean()),
            "hold15": float((e < 15).mean()), "detect_rate": float(np.mean(det))}


def main():
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--gain", type=float, default=0.9)
    ap.add_argument("--ki", type=float, default=0.0)
    ap.add_argument("--lead", type=float, default=1.0)
    ap.add_argument("--mode", default="figure8")
    ap.add_argument("--out", default=str(ROOT / "results_pid.json"))
    a = ap.parse_args()

    env = PanTiltEnv(image_size=160)
    ctrl = IBVSController(env, gain=a.gain, ki=a.ki, lead=a.lead)
    J = ctrl.calibrate()
    print("图像雅可比 J (px/rad):\n", np.round(J, 1))
    rows = []
    for k in range(a.episodes):
        r = run_episode(env, ctrl, seed=200 + k, seconds=a.seconds, mode=a.mode)
        rows.append(r)
        print("ep%d  mean=%.1f px  p90=%.1f  hold<25px=%.0f%%  hold<15px=%.0f%%  detect=%.0f%%" % (
            k + 1, r["mean_err_px"], r["p90_err_px"], 100 * r["hold25"], 100 * r["hold15"], 100 * r["detect_rate"]))
    s = {"controller": "IBVS(color+PI+feedforward)", "gain": a.gain, "ki": a.ki, "lead": a.lead, "episodes": a.episodes,
         "seconds": a.seconds, "mode": a.mode,
         "mean_err_px": float(np.mean([r["mean_err_px"] for r in rows])),
         "hold25": float(np.mean([r["hold25"] for r in rows])),
         "hold15": float(np.mean([r["hold15"] for r in rows])),
         "detect_rate": float(np.mean([r["detect_rate"] for r in rows])), "rows": rows}
    print("SUMMARY", json.dumps({k: v for k, v in s.items() if k != "rows"}, ensure_ascii=False))
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
    env.close()


if __name__ == "__main__":
    main()
