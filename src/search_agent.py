"""BC + 主动搜索：用「看不看得见」分类器 + 扫描状态机，补上 BC 唯一的短板。

状态机：
  VISIBLE  -> 执行 BC 的动作（跟球）
  SEARCH   -> 水平扫描 0.05 rad/step，每隔 1.2 s 换向；同时俯仰缓慢来回扫，
              覆盖整个视场（真实的云台"摇头找目标"就是这个动作）
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from PIL import Image

from train_pantilt_bc import PantiltBC
from train_visibility import VisibilityNet

ROOT = Path(__file__).resolve().parent.parent


class SearchAgent:
    def __init__(self, bc_path, vis_path, device="cpu"):
        ck = torch.load(bc_path, map_location=device, weights_only=False)
        self.in_ch = int(ck.get("in_ch", 3))
        self.stack = int(ck.get("stack", 1))
        self.scale = float(ck.get("action_scale", 0.08))
        self.bc = PantiltBC(width=ck["width"], in_ch=self.in_ch)
        self.bc.load_state_dict(ck["state_dict"]); self.bc.eval()

        vk = torch.load(vis_path, map_location=device, weights_only=False)
        self.vis = VisibilityNet(width=vk.get("width", 16))
        self.vis.load_state_dict(vk["state_dict"]); self.vis.eval()

        self.prev = None
        self.reset()

    def reset(self):
        self.prev = None
        self.phase = 0
        self.pan_dir = 1.0
        self.tilt_dir = 1.0
        self._tick = 0
        self.last_visible = True

    def _visible(self, small):
        x = torch.from_numpy(small.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            return float(torch.sigmoid(self.vis(x)).item())

    def act(self, image, angles, size=96):
        self._tick += 1
        small = np.array(Image.fromarray(image).resize((size, size), Image.BILINEAR))
        p = self._visible(small)

        # 状态机：连续 2 帧判定"看不见"才进入搜索，避免单帧误判打断跟踪
        if p < 0.5:
            self.phase = min(self.phase + 1, 10)
        else:
            self.phase = 0
        self.last_visible = p >= 0.5

        if self.phase >= 2:
            # 扫描：水平来回 + 俯仰慢扫
            if self._tick % 60 == 0:
                self.pan_dir *= -1.0
            if self._tick % 150 == 0:
                self.tilt_dir *= -1.0
            dq = np.array([0.05 * self.pan_dir, 0.02 * self.tilt_dir])
        else:
            img = small
            if self.stack == 2:
                if self.prev is None:
                    self.prev = small
                img = np.concatenate([self.prev, small], axis=2)
                self.prev = small
            x = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
            with torch.no_grad():
                a = self.bc(x, torch.from_numpy(angles).float().unsqueeze(0)).squeeze(0).numpy()
            dq = np.clip(a * self.scale, -0.09, 0.09)
        return dq
