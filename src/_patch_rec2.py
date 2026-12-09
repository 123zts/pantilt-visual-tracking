import pathlib
p = pathlib.Path(r"D:\PanTiltTracker\src\record_pantilt.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''        gt = obs["gt_pixel"]
        err = float("nan") if gt is None else float(np.linalg.norm(gt - size / 2))
        if gt is not None:
            errs.append(err)''',
'''        gt = obs["gt_pixel"]
        cap = 2.0 * size
        if gt is None or not (0 <= gt[0] < size and 0 <= gt[1] < size):
            err = cap
        else:
            err = min(cap, float(np.linalg.norm(gt - size / 2)))
        errs.append(err)''')
s = s.replace('ap.add_argument("--seed", type=int, default=321)', 'ap.add_argument("--seed", type=int, default=900)')
p.write_text(s, encoding="utf-8")
print("patched")
