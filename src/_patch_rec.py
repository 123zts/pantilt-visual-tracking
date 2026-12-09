import pathlib
p = pathlib.Path(r"D:\PanTiltTracker\src\record_pantilt.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''def main():
    size = 320
    seconds = 20.0''', '''def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["ibvs", "bc"], default="ibvs")
    ap.add_argument("--model", default=r"D:\\PanTiltTracker\\models\\pantilt_bc.pt")
    ap.add_argument("--out", default=r"D:\\PanTiltTracker\\assets\\pantilt_demo.mp4")
    ap.add_argument("--seed", type=int, default=321)
    args = ap.parse_args()

    size = 320
    seconds = 20.0''')
s = s.replace('''    obs = env.reset(seed=321, mode="figure8")''',
'''    obs = env.reset(seed=args.seed, mode="figure8")
    bc = None
    if args.policy == "bc":
        import torch
        from PIL import Image
        from train_pantilt_bc import ACTION_SCALE, PantiltBC
        ck = torch.load(args.model, map_location="cpu", weights_only=False)
        bc = PantiltBC(width=ck["width"]); bc.load_state_dict(ck["state_dict"]); bc.eval()''')
s = s.replace('''        uv, _ = detect_red(obs["image"], thr=int(55 * size / 160), min_area=int(10 * (size / 160) ** 2))
        obs, _ = env.step(ctrl.act(uv))''',
'''        uv, _ = detect_red(obs["image"], thr=int(55 * size / 160), min_area=int(10 * (size / 160) ** 2))
        if bc is None:
            obs, _ = env.step(ctrl.act(uv))
        else:
            small = np.array(Image.fromarray(obs["image"]).resize((96, 96), Image.BILINEAR))
            x = torch.from_numpy(small.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                dq = bc(x, torch.from_numpy(obs["angles"]).float().unsqueeze(0)).squeeze(0).numpy() * ACTION_SCALE
            obs, _ = env.step(np.clip(dq, -0.09, 0.09))''')
s = s.replace('''    out = r"D:\\PanTiltTracker\\assets\\pantilt_demo.mp4"''', '''    out = args.out''')
p.write_text(s, encoding="utf-8")
print("recorder patched")
