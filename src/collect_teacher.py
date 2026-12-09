"""用 IBVS 教师采集训练数据：图像 + 角度 -> 动作（含探索噪声与外观随机化）。"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from PIL import Image

from pantilt_env import PanTiltEnv
from pantilt_pid import IBVSController, detect_red

ROOT = Path(__file__).resolve().parent.parent


def down(img, size):
    return np.array(Image.fromarray(img).resize((size, size), Image.BILINEAR))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--render-size", type=int, default=160)
    ap.add_argument("--obs-size", type=int, default=96)
    ap.add_argument("--explore", type=float, default=0.35)
    ap.add_argument("--explore-std", type=float, default=0.10)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--random-start", action="store_true", help="每回合把云台转到随机朝向（球常不在画面内）")
    ap.add_argument("--include-search", action="store_true", help="把教师找球的过程也录进数据（教 BC 主动搜索）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data/train_dr.npz"))
    a = ap.parse_args()

    env = PanTiltEnv(image_size=a.render_size)
    ctrl = IBVSController(env, gain=1.0, ki=0.0, lead=1.0)
    J = ctrl.calibrate()
    print("J:", np.round(J, 1), flush=True)

    per_ep = int(a.seconds / 0.02)
    cap = a.episodes * (per_ep + 120)   # 预留搜索阶段的空间
    imgs = np.empty((cap, a.obs_size, a.obs_size, 3), dtype=np.uint8)
    acts = np.empty((cap, 2), dtype=np.float32)
    angs = np.empty((cap, 2), dtype=np.float32)
    pix = np.empty((cap, 2), dtype=np.float32)
    filled = 0
    rng = np.random.default_rng(a.seed)

    for ep in range(a.episodes):
        ctrl.reset()
        obs = env.reset(seed=a.seed * 1000 + ep, randomize=a.randomize,
                        random_start=a.random_start,
                        mode="figure8" if ep % 2 else "sweep")
        # 教师把目标拉进画面（random_start 时这里就是"摇找"过程）
        for _ in range(100):
            uv, _ = detect_red(obs["image"], thr=int(55 * a.render_size / 160))
            dq = ctrl.act(uv)
            if a.include_search and filled < cap:
                imgs[filled] = down(obs["image"], a.obs_size)
                acts[filled] = dq
                angs[filled] = obs["angles"]
                pix[filled] = obs["gt_pixel"] if obs["gt_pixel"] is not None else [-1, -1]
                filled += 1
            obs, _ = env.step(dq)
        for _ in range(per_ep):
            if filled >= cap:
                break
            uv, _ = detect_red(obs["image"], thr=int(55 * a.render_size / 160))
            dq = ctrl.act(uv)
            imgs[filled] = down(obs["image"], a.obs_size)
            acts[filled] = dq
            angs[filled] = obs["angles"]
            pix[filled] = obs["gt_pixel"] if obs["gt_pixel"] is not None else [-1, -1]
            filled += 1
            exe = dq + rng.normal(0.0, a.explore_std, size=2) if rng.random() < a.explore else dq
            obs, _ = env.step(np.clip(exe, -0.09, 0.09))
        if (ep + 1) % 10 == 0:
            print("ep %d/%d samples=%d" % (ep + 1, a.episodes, filled), flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, images=imgs[:filled], actions=acts[:filled],
                        angles=angs[:filled], pixels=pix[:filled])
    meta = {"episodes": a.episodes, "samples": int(filled), "obs_size": a.obs_size,
            "randomize": bool(a.randomize), "explore": a.explore, "explore_std": a.explore_std,
            "seed": a.seed, "file_mb": round(out.stat().st_size / 1e6, 1)}
    (out.parent / (out.stem + "_meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SAVED", out, json.dumps(meta, ensure_ascii=False), flush=True)
    env.close()


if __name__ == "__main__":
    main()
