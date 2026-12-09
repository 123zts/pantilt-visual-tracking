import pathlib
p = pathlib.Path(r"D:\PanTiltTracker\src\evaluate_pantilt.py")
s = p.read_text(encoding="utf-8")
s = s.replace("""        obs, _ = env.step(dq)
        gt = obs["gt_pixel"]
        if gt is not None:
            errs.append(float(np.linalg.norm(gt - env.image_size / 2.0)))""",
"""        obs, _ = env.step(dq)
        gt = obs["gt_pixel"]
        cap = 2.0 * env.image_size           # 出画按最差误差计，避免分数被"看不见"美化
        if gt is None or not (0 <= gt[0] < env.image_size and 0 <= gt[1] < env.image_size):
            errs.append(cap)
        else:
            errs.append(min(cap, float(np.linalg.norm(gt - env.image_size / 2.0))))""")
s = s.replace("""    e = np.array(errs) if errs else np.array([999.0])""",
"""    e = np.array(errs) if errs else np.array([2.0 * env.image_size])
    in_view = float(np.mean(e < 2.0 * env.image_size - 1e-6))""")
s = s.replace("""            "in_view": float(len(errs) / n), "detect_rate": float(np.mean(det))}""",
"""            "in_view": in_view, "detect_rate": float(np.mean(det))}""")
p.write_text(s, encoding="utf-8")
print("metric patched")
