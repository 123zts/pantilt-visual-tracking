"""参数扫描：找一组稳定的 (gain, ki)。"""
import sys
sys.path.insert(0, r"D:\PanTiltTracker\src")
import itertools
import numpy as np
from pantilt_env import PanTiltEnv
from pantilt_pid import IBVSController, run_episode

env = PanTiltEnv(image_size=160)
base = IBVSController(env, gain=1.0, ki=0.0)
base.calibrate()
print("J calibrated")
best = None
for gain, ki in itertools.product([1.0, 1.8, 2.8, 4.0], [0.0, 0.1, 0.3]):
    ctrl = IBVSController(env, gain=gain, ki=ki)
    ctrl.J_inv = base.J_inv
    rs = [run_episode(env, ctrl, seed=300 + k, seconds=6.0) for k in range(2)]
    mean = float(np.mean([r["mean_err_px"] for r in rs]))
    hold = float(np.mean([r["hold25"] for r in rs]))
    print("gain=%.1f ki=%.2f -> mean=%.1f px  hold<25px=%.0f%%  hold<15px=%.0f%%" % (
        gain, ki, mean, 100 * hold, 100 * np.mean([r["hold15"] for r in rs])), flush=True)
    score = mean - 40 * hold
    if best is None or score < best[0]:
        best = (score, gain, ki, mean, hold)
print("BEST gain=%.1f ki=%.2f mean=%.1f hold=%.0f%%" % (best[1], best[2], best[3], 100 * best[4]))
env.close()
