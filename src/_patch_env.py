import pathlib
p = pathlib.Path(r"D:\PanTiltTracker\src\pantilt_env.py")
s = p.read_text(encoding="utf-8")

# 1) 加外观随机化
s = s.replace("""    def sample_params(self, rng, mode="figure8"):""",
"""    def randomize_appearance(self, rng, strength=1.0):
        \"\"\"随机化：小球颜色、光照方向与强度、地面纹理、相机位置（模拟真机部署误差）。\"\"\"
        ball_gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
        # 随机色相（保持高饱和），部分场景仍为红色
        hue = rng.uniform(0, 1)
        import colorsys
        r, g, b = colorsys.hsv_to_rgb(hue, rng.uniform(0.75, 1.0), rng.uniform(0.75, 1.0))
        self.model.geom_rgba[ball_gid] = [r, g, b, 1.0]
        # 光照
        self.model.light_diffuse[0] = rng.uniform(0.5, 1.0) * np.array([1.0, 0.98, 0.92])
        az = rng.uniform(0, 2 * np.pi)
        d = np.array([np.cos(az) * 0.6, np.sin(az) * 0.6, -1.0])
        self.model.light_dir[0] = d / np.linalg.norm(d)
        # 地面纹理亮度
        gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, "grid")
        base = rng.uniform(0.12, 0.45)
        self.model.mat_rgba[gid] = [base, base, base * 1.05, 1.0]
        # 相机安装误差
        self.model.cam_pos[self.cam_eye] = np.array([rng.uniform(-0.006, 0.006),
                                                     rng.uniform(-0.006, 0.006),
                                                     0.050 + rng.uniform(-0.004, 0.004)])

    def sample_params(self, rng, mode="figure8"):""")

# 2) reset 支持 appearance 随机化
s = s.replace("""    def reset(self, seed=None, mode="figure8"):
        rng = np.random.default_rng(seed)""",
"""    def reset(self, seed=None, mode="figure8", randomize=False):
        rng = np.random.default_rng(seed)
        if randomize:
            self.randomize_appearance(rng)""")
p.write_text(s, encoding="utf-8")
print("env patched with appearance randomization")
