"""训练「球在不在画面里」分类器 —— 让学习策略也能知道该不该找球。

标签来自数据集里的像素真值（-1 表示出画）。这个分类器只学"看不看得见"，
不依赖颜色阈值，因此换颜色也不会失效。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent


class VisibilityNet(nn.Module):
    def __init__(self, width=16, img_size=96):
        super().__init__()
        w = width
        f = max(1, img_size // 8)          # 三次 stride=2 之后的空间尺寸
        self.features = nn.Sequential(
            nn.Conv2d(3, w, 5, stride=2, padding=2), nn.ReLU(inplace=True),
            nn.Conv2d(w, w * 2, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(w * 2, w * 2, 3, stride=2, padding=1), nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(w * 2 * f * f, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.features(x).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "train_v5.npz"))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default=str(ROOT / "models" / "visibility_v5.pt"))
    ap.add_argument("--img-size", type=int, default=0, help=">0 时把图像放大/缩小到该边长再喂网络")
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--pos-weight", type=float, default=0.0, help=">0 时给正类加权，缓解类别不平衡")
    a = ap.parse_args()

    torch.set_num_threads(8)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d = np.load(a.data)
    imgs = d["images"]
    pix = d["pixels"]
    S = imgs.shape[1]
    # 注意：gt_pixel 在相机身后返回 None，但"在身后但投影到画面外"也会给出坐标，
    # 所以必须额外判断像素是否落在图像范围内，否则标签会有大量假阳性。
    labels = ((pix[:, 0] >= 0) & (pix[:, 0] < S) & (pix[:, 1] >= 0) & (pix[:, 1] < S)).astype(np.float32)
    n = len(imgs)
    print("samples", n, "visible", int(labels.sum()), "hidden", int((1 - labels).sum()), flush=True)

    idx = np.arange(n); rng.shuffle(idx)
    split = int(n * 0.9)
    tr, va = idx[:split], idx[split:]
    if a.img_size > 0:
        from PIL import Image
        new = np.empty((n, a.img_size, a.img_size, 3), dtype=np.uint8)
        for i in range(n):
            new[i] = np.array(Image.fromarray(imgs[i]).resize((a.img_size, a.img_size), Image.BILINEAR))
        imgs = new
        print("resized to", imgs.shape, flush=True)

    model = VisibilityNet(width=a.width, img_size=imgs.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    pw = torch.tensor([a.pos_weight]) if a.pos_weight > 0 else None
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    t0 = time.time()
    for ep in range(a.epochs):
        rng.shuffle(tr)
        tot, nb = 0.0, 0
        for s in range(0, len(tr), a.batch_size):
            sel = tr[s:s + a.batch_size]
            x = torch.from_numpy(imgs[sel].astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
            y = torch.from_numpy(labels[sel])
            out = model(x)
            loss = loss_fn(out, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss.item()); nb += 1
        with torch.no_grad():
            x = torch.from_numpy(imgs[va].astype(np.float32) / 255.0).permute(0, 3, 1, 2).contiguous()
            pred = (torch.sigmoid(model(x)) > 0.5).float().numpy()
        acc = float((pred == labels[va]).mean())
        print("epoch %d/%d loss=%.4f val_acc=%.3f  %.0fs" % (ep + 1, a.epochs, tot / nb, acc, time.time() - t0), flush=True)

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "width": a.width, "img_size": a.img_size}, out)
    meta = {"data": a.data, "samples": int(n), "val_acc": acc, "epochs": a.epochs}
    (out.parent / "visibility_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("MODEL_SAVED", out, json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
