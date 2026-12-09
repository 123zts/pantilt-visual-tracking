"""实时可视化：看云台追球。

两种模式：
  --mode viewer   打开 MuJoCo 原生 3D 窗口（可鼠标拖拽视角），左侧视角能直接看到云台转头
  --mode panels   两个面板：左边第三人称、右边云台相机画面（带准星）

用法：
  python src/watch_pantilt.py --mode viewer
  python src/watch_pantilt.py --mode panels --policy bc
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from pantilt_env import PanTiltEnv
from pantilt_pid import IBVSController, detect_red


def build_policy(env, args):
    if args.policy == "ibvs":
        ctrl = IBVSController(env, gain=1.0, ki=0.0, lead=1.0)
        J = ctrl.calibrate()
        ctrl.reset()
        print("IBVS 标定完成 J=", np.round(J, 1), flush=True)
        return lambda obs: ctrl.act(detect_red(obs["image"])[0])
    import torch
    from PIL import Image
    from evaluate_pantilt import BCPolicy
    bc = BCPolicy(str(Path(__file__).resolve().parent.parent / "models" / args.model))
    bc.reset()
    print("BC 策略已加载:", args.model, flush=True)
    return lambda obs: bc.act(obs["image"], obs["angles"])


def run_viewer(env, act, seconds):
    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(env.model, env.data)
    obs = env.reset(seed=args_seed, mode="figure8")
    t0 = time.time()
    errs = []
    try:
        while viewer.is_running() and (seconds <= 0 or time.time() - t0 < seconds):
            q0 = time.time()
            obs, _ = env.step(act(obs))
            viewer.sync()
            if obs["gt_pixel"] is not None:
                errs.append(float(np.linalg.norm(obs["gt_pixel"] - env.image_size / 2)))
            time.sleep(max(0.0, 0.02 - (time.time() - q0)))
            if int((time.time() - t0) * 50) % 250 == 0:
                e = np.mean(errs[-250:]) if errs else float("nan")
                print("t=%.0fs  最近 5s 平均误差 %.1f px" % (time.time() - t0, e), flush=True)
    finally:
        viewer.close()
    if errs:
        print("平均误差 %.2f px，帧数 %d" % (np.mean(errs), len(errs)))


def run_panels(env, act, seconds):
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.suptitle("云台视觉跟踪（左：第三人称；右：云台相机画面）")
    for a in ax:
        a.axis("off")
    im_side = ax[0].imshow(np.zeros((320, 320, 3), dtype=np.uint8))
    im_eye = ax[1].imshow(np.zeros((320, 320, 3), dtype=np.uint8))
    txt = ax[1].text(6, 18, "", color="#00ff9d", fontsize=10, family="monospace")
    obs = env.reset(seed=args_seed, mode="figure8")
    t0 = time.time()
    errs = []
    plt.ion()
    while seconds <= 0 or time.time() - t0 < seconds:
        obs, _ = env.step(act(obs))
        eye = obs["image"].copy()
        c = eye.shape[0] // 2
        eye[c - 1:c + 1, :, :] = [0, 255, 255]
        eye[:, c - 1:c + 1, :] = [0, 255, 255]
        if obs["gt_pixel"] is not None:
            u, v = obs["gt_pixel"].astype(int)
            if 0 <= u < eye.shape[1] and 0 <= v < eye.shape[0]:
                eye[max(0, v - 3):v + 4, max(0, u - 3):u + 4] = [0, 255, 0]
            errs.append(float(np.linalg.norm(obs["gt_pixel"] - env.image_size / 2)))
        im_side.set_data(env.render_side())
        im_eye.set_data(eye)
        err = errs[-1] if errs else float("nan")
        txt.set_text("err %5.1f px | pan %+5.1f° | tilt %+5.1f°" % (
            err, np.degrees(obs["angles"][0]), np.degrees(obs["angles"][1])))
        fig.canvas.draw_idle()
        plt.pause(0.001)
    plt.ioff()
    if errs:
        print("平均误差 %.2f px，帧数 %d" % (np.mean(errs), len(errs)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["viewer", "panels"], default="viewer")
    ap.add_argument("--policy", choices=["ibvs", "bc"], default="ibvs")
    ap.add_argument("--model", default="pantilt_bc_stack2.pt")
    ap.add_argument("--seconds", type=float, default=0.0, help="0 = 一直跑到关窗口")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--save-frames", default="", help="面板模式下保存若干帧到该路径前缀")
    args = ap.parse_args()
    args_seed = args.seed

    env = PanTiltEnv(image_size=args.size)
    act = build_policy(env, args)
    if args.mode == "viewer":
        run_viewer(env, act, args.seconds)
    else:
        run_panels(env, act, args.seconds)
    env.close()
