"""行为克隆：从图像 + 云台角度直接预测两轴角度增量。"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys_path = Path(__file__).resolve().parent
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(sys_path))

ACTION_SCALE = 0.08   # 动作归一化尺度（rad）


class PantiltBC(nn.Module):
    def __init__(self, width=24, proprio=2, in_ch=3):
        super().__init__()
        w = width
        self.in_ch = int(in_ch)
        self.features = nn.Sequential(
            nn.Conv2d(self.in_ch, w, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(w * 2, w * 2, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(w * 2 * 12 * 12, 256), nn.ReLU(inplace=True),
        )
        self.proprio_dim = proprio
        self.head = nn.Sequential(nn.Linear(256 + proprio, 128), nn.ReLU(inplace=True),
                                  nn.Linear(128, 2))

    def forward(self, x, ang):
        f = self.features(x)
        return self.head(torch.cat([f, ang], dim=-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/train_dr.npz"))
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=24)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "models/pantilt_bc.pt"))
    ap.add_argument("--stack", type=int, default=1, help="2 = 上一帧与当前帧按通道拼接（提供运动线索）")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d = np.load(a.data)
    imgs = d["images"]
    acts = d["actions"] / ACTION_SCALE
    angs = d["angles"]
    if a.stack == 2:
        prev = np.concatenate([imgs[:1], imgs[:-1]], axis=0)
        imgs = np.concatenate([prev, imgs], axis=3)
    n = len(imgs)
    print("DATA", imgs.shape, acts.shape, "samples", n, flush=True)

    model = PantiltBC(width=a.width, in_ch=imgs.shape[3])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.MSELoss()
    idx = np.arange(n)
    hist = []
    t0 = time.time()
    for ep in range(a.epochs):
        rng.shuffle(idx)
        tot, nb = 0.0, 0
        for s in range(0, n, a.batch_size):
            sel = idx[s:s + a.batch_size]
            x = torch.from_numpy(imgs[sel].astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
            p = torch.from_numpy(angs[sel].astype(np.float32))
            y = torch.from_numpy(acts[sel].astype(np.float32))
            pred = model(x, p)
            loss = loss_fn(pred, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.item()); nb += 1
        sched.step()
        rmse = (tot / nb) ** 0.5 * ACTION_SCALE
        hist.append({"epoch": ep + 1, "loss": tot / nb, "rmse_rad": rmse})
        print("epoch %d/%d loss=%.5f rmse=%.4f rad (%.2f deg) %.0fs" % (
            ep + 1, a.epochs, tot / nb, rmse, np.degrees(rmse), time.time() - t0), flush=True)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "width": a.width, "action_scale": ACTION_SCALE,
                "proprio_dim": 2, "in_ch": int(imgs.shape[3]), "stack": a.stack, "history": hist}, out)
    meta = {"data": a.data, "samples": int(n), "epochs": a.epochs, "width": a.width,
            "final_rmse_rad": hist[-1]["rmse_rad"], "elapsed_s": round(time.time() - t0, 1)}
    (out.parent / "pantilt_bc_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("MODEL_SAVED", out, json.dumps(meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
