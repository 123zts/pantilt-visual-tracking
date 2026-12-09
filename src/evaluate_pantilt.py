"""统一评估：IBVS（颜色检测）vs BC（学习策略），nominal vs 外观扰动。"""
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


def down(img, size):
    return np.array(Image.fromarray(img).resize((size, size), Image.BILINEAR))


def load_bc(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = PantiltBC(width=ck["width"])
    m.load_state_dict(ck["state_dict"]); m.eval()
    return m, ck["action_scale"]


def run(policy, env, seed, seconds=8.0, randomize=False, obs_size=96, warmup=2.0, ibvs=None, bc=None):
    obs = env.reset(seed=seed, randomize=randomize)
    if bc is not None:
        # 混合/纯 BC 都用 BC 自己做热身（IBVS 在没有红色球时会一路盲扫，把云台带偏）
        if ibvs is not None:
            ibvs.reset()
        for _ in range(int(warmup / 0.02)):
            x = torch.from_numpy(down(obs["image"], obs_size).astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                a = bc(x, torch.from_numpy(obs["angles"]).float().unsqueeze(0)).squeeze(0).numpy()
            obs, _ = env.step(np.clip(a * ACTION_SCALE, -0.09, 0.09))

    n = int(seconds / 0.02)
    errs, det = [], []
    for _ in range(n):
        dq_bc = None
        if bc is not None:
            x = torch.from_numpy(down(obs["image"], obs_size).astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                a = bc(x, torch.from_numpy(obs["angles"]).float().unsqueeze(0)).squeeze(0).numpy()
            dq_bc = np.clip(a * ACTION_SCALE, -0.09, 0.09)

        if ibvs is not None:
            uv, _ = detect_red(obs["image"])
            det.append(uv is not None)
            dq_ibvs = ibvs.act(uv) if uv is not None else None
            if dq_bc is None:
                dq = dq_ibvs if dq_ibvs is not None else np.array([0.05, 0.0])
            elif dq_ibvs is None:
                dq = dq_bc
            else:
                mode = getattr(ibvs, "hybrid_mode", "fallback")
                if mode == "fallback":
                    dq = dq_ibvs
                else:
                    w = float(getattr(ibvs, "weight", 0.7))
                    dq = w * dq_ibvs + (1.0 - w) * dq_bc
        else:
            det.append(True)
            dq = dq_bc
        obs, _ = env.step(dq)
        gt = obs["gt_pixel"]
        cap = 2.0 * env.image_size           # 出画按最差误差计，避免分数被"看不见"美化
        if gt is None or not (0 <= gt[0] < env.image_size and 0 <= gt[1] < env.image_size):
            errs.append(cap)
        else:
            errs.append(min(cap, float(np.linalg.norm(gt - env.image_size / 2.0))))
    e = np.array(errs) if errs else np.array([2.0 * env.image_size])
    in_view = float(np.mean(e < 2.0 * env.image_size - 1e-6))
    return {"seed": seed, "mean_err_px": float(e.mean()), "p90_err_px": float(np.percentile(e, 90)),
            "hold25": float((e < 25).mean()), "hold15": float((e < 15).mean()),
            "in_view": in_view, "detect_rate": float(np.mean(det))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["ibvs", "bc", "hybrid"], default="bc")
    ap.add_argument("--ibvs-weight", type=float, default=0.7, help="hybrid 时 IBVS 的权重（blend 模式）")
    ap.add_argument("--hybrid-mode", choices=["blend", "fallback"], default="fallback",
                    help="fallback=检测到就用 IBVS，检测不到才用 BC")
    ap.add_argument("--model", default=r"D:\PanTiltTracker\models\pantilt_bc.pt")
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--condition", choices=["nominal", "perturb"], default="nominal")
    ap.add_argument("--image-size", type=int, default=160)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    env = PanTiltEnv(image_size=a.image_size)
    ibvs = bc = None
    if a.policy in ("ibvs", "hybrid"):
        ibvs = IBVSController(env, gain=1.0, ki=0.0, lead=1.0)
        ibvs.calibrate()
    if a.policy in ("bc", "hybrid"):
        bc, _ = load_bc(a.model)
        torch.set_num_threads(8)
    if a.policy == "hybrid":
        ibvs.weight = a.ibvs_weight  # type: ignore[attr-defined]
        ibvs.hybrid_mode = a.hybrid_mode  # type: ignore[attr-defined]

    rows = [run(a.policy, env, seed=900 + k, seconds=a.seconds,
                randomize=(a.condition == "perturb"), ibvs=ibvs, bc=bc)
            for k in range(a.episodes)]
    label = a.label or (a.policy + "_" + a.condition)
    s = {"label": label, "policy": a.policy, "condition": a.condition, "episodes": a.episodes,
         "mean_err_px": float(np.mean([r["mean_err_px"] for r in rows])),
         "hold25": float(np.mean([r["hold25"] for r in rows])),
         "hold15": float(np.mean([r["hold15"] for r in rows])),
         "detect_rate": float(np.mean([r["detect_rate"] for r in rows])),
         "in_view": float(np.mean([r["in_view"] for r in rows])), "rows": rows}
    print("RESULT %-22s mean=%6.1f px  hold25=%3.0f%%  hold15=%3.0f%%  detect=%3.0f%%" % (
        label, s["mean_err_px"], 100 * s["hold25"], 100 * s["hold15"], 100 * s["detect_rate"]))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    env.close()


if __name__ == "__main__":
    main()
