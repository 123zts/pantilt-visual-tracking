"""录制云台跟踪演示视频：左=第三方视角，右=云台相机视角（带准星/HUD）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import imageio.v2 as iio
from PIL import Image, ImageDraw

from pantilt_env import PanTiltEnv
from pantilt_pid import IBVSController, detect_red

ROOT = Path(__file__).resolve().parent.parent


def hud(img, uv, err_px, angles):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    # 准星
    d.line([(cx - 18, cy), (cx - 6, cy)], fill=(0, 255, 255), width=2)
    d.line([(cx + 6, cy), (cx + 18, cy)], fill=(0, 255, 255), width=2)
    d.line([(cx, cy - 18), (cx, cy - 6)], fill=(0, 255, 255), width=2)
    d.line([(cx, cy + 6), (cx, cy + 18)], fill=(0, 255, 255), width=2)
    if uv is not None:
        r = 12
        d.ellipse([uv[0] - r, uv[1] - r, uv[0] + r, uv[1] + r], outline=(0, 255, 0), width=2)
        d.line([(cx, cy), (uv[0], uv[1])], fill=(0, 200, 0), width=1)
    txt = "err %.1f px | pan %+.1f%s | tilt %+.1f%s" % (
        err_px, np.degrees(angles[0]), "°", np.degrees(angles[1]), "°")
    d.rectangle([0, h - 22, w, h], fill=(0, 0, 0))
    d.text((6, h - 20), txt, fill=(0, 255, 180))
    return np.array(im)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["ibvs", "bc", "search"], default="ibvs")
    ap.add_argument("--vis-model", default=str(Path(__file__).resolve().parent.parent / "models" / "visibility_v6c.pt"))
    ap.add_argument("--blind", action="store_true", help="盲起点：开局把云台转到随机朝向")
    ap.add_argument("--model", default=str(ROOT / "models/pantilt_bc.pt"))
    ap.add_argument("--out", default=str(ROOT / "assets/pantilt_demo.mp4"))
    ap.add_argument("--seed", type=int, default=900)
    args = ap.parse_args()

    size = 320
    seconds = 20.0
    env = PanTiltEnv(image_size=size)
    ctrl = IBVSController(env, gain=1.0, ki=0.0, lead=1.0)
    ctrl.calibrate()
    ctrl.reset()
    obs = env.reset(seed=args.seed, mode="figure8", random_start=args.blind)
    bc = None
    if args.policy == "search":
        from search_agent import SearchAgent
        bc = SearchAgent(args.model, args.vis_model)
        bc.reset()
        ctrl.reset()
    elif args.policy == "bc":
        import torch
        from PIL import Image
        from train_pantilt_bc import ACTION_SCALE, PantiltBC
        ck = torch.load(args.model, map_location="cpu", weights_only=False)
        bc = PantiltBC(width=ck["width"]); bc.load_state_dict(ck["state_dict"]); bc.eval()
    frames, errs = [], []
    n = int(seconds / 0.02)
    for i in range(n):
        uv, _ = detect_red(obs["image"], thr=int(55 * size / 160), min_area=int(10 * (size / 160) ** 2))
        if bc is None:
            obs, _ = env.step(ctrl.act(uv))
        elif args.policy == "search":
            obs, _ = env.step(bc.act(obs["image"], obs["angles"]))
        else:
            small = np.array(Image.fromarray(obs["image"]).resize((96, 96), Image.BILINEAR))
            x = torch.from_numpy(small.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                dq = bc(x, torch.from_numpy(obs["angles"]).float().unsqueeze(0)).squeeze(0).numpy() * ACTION_SCALE
            obs, _ = env.step(np.clip(dq, -0.09, 0.09))
        gt = obs["gt_pixel"]
        cap = 2.0 * size
        if gt is None or not (0 <= gt[0] < size and 0 <= gt[1] < size):
            err = cap
        else:
            err = min(cap, float(np.linalg.norm(gt - size / 2)))
        errs.append(err)
        if i % 2 == 0:
            side = env.render_side()
            eye = hud(obs["image"], uv, err, obs["angles"])
            frames.append(np.hstack([side, eye]))
    out = args.out
    iio.mimsave(out, frames, fps=25, macro_block_size=1)
    e = np.array(errs)
    print("video:", out, len(frames), "frames")
    print("mean_err_px=%.2f  p90=%.2f  hold<25px=%.0f%%  hold<10px=%.0f%%" % (
        e.mean(), np.percentile(e, 90), 100 * (e < 25).mean(), 100 * (e < 10).mean()))
    iio.imwrite(str(ROOT / "assets/demo_frame.png"), frames[len(frames) // 2])
    env.close()


if __name__ == "__main__":
    main()
