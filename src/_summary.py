import json, glob, os
base = r"D:\PanTiltTracker\results"
for f in sorted(glob.glob(os.path.join(base, "*.json"))):
    d = json.load(open(f, encoding="utf-8"))
    rows = d.get("rows", [])
    errs = [round(r["mean_err_px"], 1) for r in rows]
    holds = [round(100 * r["hold25"]) for r in rows]
    print("%-26s mean=%6.1f  per-ep=%s  hold25 per-ep=%s" % (
        os.path.basename(f)[:-5], d["mean_err_px"], errs, holds))
