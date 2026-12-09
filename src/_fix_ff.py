import pathlib
p = pathlib.Path(r"D:\PanTiltTracker\src\pantilt_pid.py")
s = p.read_text(encoding="utf-8")
s = s.replace("""        dq = -self.J_inv @ (self.gain * err + self.ki * self.integ
                            + self.lead * v_img * dt / dt)""",
"""        dq = -self.J_inv @ (self.gain * err + self.ki * self.integ) \
             - self.J_inv @ (self.lead * v_img * dt)""")
p.write_text(s, encoding="utf-8")
print("ff units fixed")
