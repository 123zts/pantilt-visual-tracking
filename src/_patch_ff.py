import re, pathlib
p = pathlib.Path(r"D:\PanTiltTracker\src\pantilt_pid.py")
s = p.read_text(encoding="utf-8")

s = s.replace("""    def __init__(self, env, gain=0.9, ki=0.06, max_step=0.08, deadband=2.0):
        self.env = env
        self.gain = gain
        self.ki = ki
        self.max_step = max_step
        self.deadband = deadband
        self.J_inv = None
        self.integ = np.zeros(2)""",
"""    def __init__(self, env, gain=1.0, ki=0.0, lead=1.0, max_step=0.08, deadband=2.0):
        self.env = env
        self.gain = gain
        self.ki = ki
        self.lead = lead
        self.max_step = max_step
        self.deadband = deadband
        self.J_inv = None
        self.integ = np.zeros(2)
        self.prev_uv = None""")

s = s.replace("""    def reset(self):
        self.integ[:] = 0.0""",
"""    def reset(self):
        self.integ[:] = 0.0
        self.prev_uv = None""")

s = s.replace("""    def act(self, uv):
        c = self.env.image_size / 2.0
        if uv is None:                      # 丢球：左右扫视寻找
            self.integ[:] = 0.0
            return np.array([0.05, 0.0])
        err = np.array([uv[0] - c, uv[1] - c])
        if np.linalg.norm(err) < self.deadband:
            return np.zeros(2)
        self.integ = np.clip(self.integ + err, -200, 200)
        dq = -self.J_inv @ (self.gain * err + self.ki * self.integ)
        return np.clip(dq, -self.max_step, self.max_step)""",
"""    def act(self, uv, dt=0.02):
        c = self.env.image_size / 2.0
        if uv is None:                      # 丢球：左右扫视寻找
            self.integ[:] = 0.0
            self.prev_uv = None
            return np.array([0.05, 0.0])
        # 目标在图像上的速度（前馈，用于抵消伺服滞后）
        v_img = np.zeros(2)
        if self.prev_uv is not None:
            v_img = 0.5 * (uv - self.prev_uv) / dt + 0.5 * v_img
        self.prev_uv = uv
        err = np.array([uv[0] - c, uv[1] - c])
        self.integ = np.clip(self.integ + err, -200, 200)
        dq = -self.J_inv @ (self.gain * err + self.ki * self.integ
                            + self.lead * v_img * dt / dt)
        if np.linalg.norm(err) < self.deadband and np.linalg.norm(v_img) < 20:
            return np.zeros(2)
        return np.clip(dq, -self.max_step, self.max_step)""")

s = s.replace('ap.add_argument("--ki", type=float, default=0.06)',
              'ap.add_argument("--ki", type=float, default=0.0)\n    ap.add_argument("--lead", type=float, default=1.0)')
s = s.replace('ctrl = IBVSController(env, gain=a.gain, ki=a.ki)',
              'ctrl = IBVSController(env, gain=a.gain, ki=a.ki, lead=a.lead)')
s = s.replace('s = {"controller": "IBVS(color+PID)", "gain": a.gain, "ki": a.ki,',
              's = {"controller": "IBVS(color+PI+feedforward)", "gain": a.gain, "ki": a.ki, "lead": a.lead,')
p.write_text(s, encoding="utf-8")
print("patched")
