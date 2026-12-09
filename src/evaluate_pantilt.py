"""统一评估：IBVS / BC（可选两帧输入）/ 混合，标称与外观扰动两种条件。"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from PIL import Image

from pantilt_env import PanTiltEnv
from pantilt_pid import IBVSController, detect_red
from train_pantilt_bc import ACTION_SCALE, PantiltBC

ROOT = Path(__file__).resolve().parent.parent


class BCPolicy:
    """封装 BC：自动处理 1 帧 / 2 帧堆叠与 proprio 拼接。"""

    def __init__(self, path, device="cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.in_ch = int(ck.get("in_ch", 3))
        self.stack = int(ck.get("stack", 1))
        self.scale = float(ck.get("action_scale", ACTION_SCALE))
        self.model = PantiltBC(width=ck["width"], in_ch=self.in_ch)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.prev = None

    def reset(self):
        self.prev = None

    def act(self, image, angles, size=96):
        small = np.array(Image.fromarray(image).resize((size, size), Image.BILINEAR))
        if self.stack == 2:
            if self.prev is None:
                self.prev = small
            stacked = np.concatenate([self.prev, small], axis=2)
            self.prev = small
            img = stacked
        else:
            img = small
        x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            a = self.model(x, torch.from_numpy(angles).float().unsqueeze(0)).squeeze(0).numpy()
        return np.clip(a * self.scale, -0.09, 0.09)


def run(env, seed, seconds=8.0, randomize=False, warmup=2.0, ibvs=None, bc=None,
        hybrid="fallback", w_ibvs=0.7, random_start=False):
    obs = env.reset(seed=seed, randomize=randomize, random_start=random_start)
    if bc is not None:
        bc.reset()
    if ibvs is not None:
        ibvs.reset()

    def act(o):
        dq_bc = bc.act(o["image"], o["angles"]) if bc is not None else None
        if ibvs is None:
            return dq_bc
        uv, _ = detect_red(o["image"])
        dq_ibvs = ibvs.act(uv) if uv is not None else None
        if dq_bc is None:
            return dq_ibvs if dq_ibvs is not None else np.array([0.05, 0.0])
        if dq_ibvs is None:
            return dq_bc
        return dq_ibvs if hybrid == "fallback" else w_ibvs * dq_ibvs + (1 - w_ibvs) * dq_bc

    if bc is not None:
        for _ in range(int(warmup / 0.02)):
            obs, _ = env.step(act(obs))
    else:
        for _ in range(int(warmup / 0.02)):
            obs, _ = env.step(act(obs))

    n = int(seconds / 0.02)
    errs, det = [], []
    cap = 2.0 * env.image_size
    for _ in range(n):
        uv, _ = (detect_red(obs["image"]) if ibvs is not None else (None, 0))
        if ibvs is not None:
            det.append(uv is not None)
        obs, _ = env.step(act(obs))
        gt = obs["gt_pixel"]
        if gt is None or not (0 <= gt[0] < env.image_size and 0 <= gt[1] < env.image_size):
            errs.append(cap)
        else:
            errs.append(min(cap, float(np.linalg.norm(gt - env.image_size / 2.0))))
    e = np.array(errs)
    return {"seed": seed, "mean_err_px": float(e.mean()), "p90_err_px": float(np.percentile(e, 90)),
            "hold25": float((e < 25).mean()), "hold15": float((e < 15).mean()),
            "in_view": float((e < cap - 1e-6).mean()),
            "detect_rate": float(np.mean(det)) if det else 1.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["ibvs", "bc", "hybrid", "search"], default="bc",
                    help="search = BC + 可见性分类器 + 扫描状态机（会主动找球）")
    ap.add_argument("--vis-model", default=str(Path(__file__).resolve().parent.parent / "models" / "visibility_v6.pt"))
    ap.add_argument("--model", default=str(ROOT / "models/pantilt_bc.pt"))
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--condition", choices=["nominal", "perturb", "blind"], default="nominal",
                    help="blind = 开局把云台转到随机朝向，球通常不在画面内，用来测试主动搜索")
    ap.add_argument("--image-size", type=int, default=160)
    ap.add_argument("--hybrid-mode", choices=["fallback", "blend"], default="fallback")
    ap.add_argument("--ibvs-weight", type=float, default=0.7)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    env = PanTiltEnv(image_size=a.image_size)
    ibvs = bc = None
    if a.policy in ("ibvs", "hybrid"):
        ibvs = IBVSController(env, gain=1.0, ki=0.0, lead=1.0)
        ibvs.calibrate()
    if a.policy in ("bc", "hybrid"):
        bc = BCPolicy(a.model)
        torch.set_num_threads(8)
    if a.policy == "search":
        from search_agent import SearchAgent
        bc = SearchAgent(a.model, a.vis_model)
        torch.set_num_threads(8)

    rows = [run(env, seed=900 + k, seconds=a.seconds, randomize=(a.condition == "perturb"),
                random_start=(a.condition == "blind"),
                ibvs=ibvs, bc=bc, hybrid=a.hybrid_mode, w_ibvs=a.ibvs_weight)
            for k in range(a.episodes)]
    label = a.label or (a.policy + "_" + a.condition)
    s = {"label": label, "policy": a.policy, "condition": a.condition, "episodes": a.episodes,
         "model": (a.model if bc is not None else ""),
         "mean_err_px": float(np.mean([r["mean_err_px"] for r in rows])),
         "hold25": float(np.mean([r["hold25"] for r in rows])),
         "hold15": float(np.mean([r["hold15"] for r in rows])),
         "detect_rate": float(np.mean([r["detect_rate"] for r in rows])),
         "in_view": float(np.mean([r["in_view"] for r in rows])), "rows": rows}
    print("RESULT %-26s mean=%7.1f px  hold25=%3.0f%%  hold15=%3.0f%%  detect=%3.0f%%" % (
        label, s["mean_err_px"], 100 * s["hold25"], 100 * s["hold15"], 100 * s["detect_rate"]))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    env.close()


if __name__ == "__main__":
    main()
