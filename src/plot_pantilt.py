"""云台项目对照图：IBVS vs BC，在 nominal / 外观扰动两种条件下。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "assets" / "compare.png"

CASES = [
    ("ibvs_nominal.json", "IBVS · 标称", "#3ea6ff"),
    ("bc_nominal.json", "BC · 标称", "#37d67a"),
    ("ibvs_perturb.json", "IBVS · 外观扰动", "#ff9f43"),
    ("bc_perturb.json", "BC · 外观扰动", "#e05252"),
]


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    rows = [(lbl, load(f), c) for f, lbl, c in CASES]
    rows = [r for r in rows if r[1]]
    labels = [r[0] for r in rows]
    hold25 = [100 * r[1]["hold25"] for r in rows]
    hold15 = [100 * r[1]["hold15"] for r in rows]
    mean_err = [min(r[1]["mean_err_px"], 200) for r in rows]
    colors = [r[2] for r in rows]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    x = np.arange(len(labels))
    w = 0.36

    ax[0].bar(x - w / 2, hold25, w, label="保持在 25 px 内", color=colors)
    ax[0].bar(x + w / 2, hold15, w, label="保持在 15 px 内", color=colors, alpha=.55)
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels, rotation=12, fontsize=9)
    ax[0].set_ylabel("%"); ax[0].set_ylim(0, 110); ax[0].legend(fontsize=8)
    ax[0].set_title("跟踪保持率"); ax[0].grid(axis="y", alpha=.3)

    ax[1].bar(x, mean_err, color=colors)
    for i, v in enumerate(mean_err):
        ax[1].text(i, v + 2, "%.1f" % v, ha="center", fontsize=9)
    ax[1].set_xticks(x); ax[1].set_xticklabels(labels, rotation=12, fontsize=9)
    ax[1].set_ylabel("平均像素误差（出画按最差计，截断 200）"); ax[1].set_title("跟踪精度"); ax[1].grid(axis="y", alpha=.3)

    det = [100 * r[1]["detect_rate"] for r in rows]
    ax[2].bar(x, det, color=colors)
    for i, v in enumerate(det):
        ax[2].text(i, v + 2, "%.0f%%" % v, ha="center", fontsize=9)
    ax[2].set_xticks(x); ax[2].set_xticklabels(labels, rotation=12, fontsize=9)
    ax[2].set_ylabel("% 帧"); ax[2].set_ylim(0, 110); ax[2].set_title("目标检测成功率（IBVS 依赖颜色）")
    ax[2].grid(axis="y", alpha=.3)

    fig.suptitle("二自由度云台视觉跟踪：经典视觉伺服 vs 学习策略", fontsize=13)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140)
    print("saved", OUT)
    for lbl, d, _ in rows:
        print("  %-18s mean=%7.1f px  hold25=%3.0f%%  hold15=%3.0f%%  detect=%3.0f%%" % (
            lbl, d["mean_err_px"], 100 * d["hold25"], 100 * d["hold15"], 100 * d["detect_rate"]))


if __name__ == "__main__":
    main()
