"""云台对照图：IBVS / BC / BC+搜索，在 标称 / 盲起点 / 外观扰动 三种条件下。"""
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
CAP = 320.0

CASES = [
    ("ibvs_nominal", "IBVS", "#3ea6ff"),
    ("bc_stack2_nominal", "BC", "#37d67a"),
    ("search_nominal", "BC+搜索", "#8b5cf6"),
    ("ibvs_blind", "IBVS", "#3ea6ff"),
    ("bc_stack2_blind", "BC", "#37d67a"),
    ("search_blind", "BC+搜索", "#8b5cf6"),
    ("ibvs_perturb", "IBVS", "#3ea6ff"),
    ("bc_stack2_perturb", "BC", "#37d67a"),
    ("search_perturb", "BC+搜索", "#8b5cf6"),
]
GROUPS = ["标称", "盲起点", "外观扰动"]


def load(name):
    p = RES / (name + ".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    rows = []
    for key, label, color in CASES:
        d = load(key)
        if d is None:
            continue
        rows.append((label, color, d))

    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    x = np.arange(len(GROUPS))
    w = 0.26
    labels_seen = []

    for gi, gname in enumerate(GROUPS):
        for j in range(3):
            idx = gi * 3 + j
            if idx >= len(rows):
                continue
            label, color, d = rows[idx]
            track = 100 * d["hold25"]          # 帧级：误差 <25px 的帧占比
            ax[0].bar(gi + (j - 1) * w, track, w, color=color,
                      label=label if gi == 0 else None)
            ax[0].text(gi + (j - 1) * w, track + 2, "%.0f" % track, ha="center", fontsize=8)
            errs = [min(r["mean_err_px"], CAP) for r in d["rows"]]
            ax[1].scatter([gi + (j - 1) * w] * len(errs), errs, s=34, color=color, alpha=.85, zorder=3)

    ax[0].set_xticks(x); ax[0].set_xticklabels(GROUPS)
    ax[0].set_ylabel("跟踪帧占比（误差 <25 px，%）"); ax[0].set_ylim(0, 112)
    ax[0].set_title("三种条件下，画面里跟住球的帧占比"); ax[0].legend(fontsize=9)
    ax[0].grid(axis="y", alpha=.3)

    ax[1].set_xticks(x); ax[1].set_xticklabels(GROUPS)
    ax[1].axhline(25, ls="--", c="r", lw=1)
    ax[1].text(len(GROUPS) - 0.55, 30, "25 px", color="r", fontsize=8)
    ax[1].set_ylabel("每回合平均误差 (px, 出画截断 320)")
    ax[1].set_title("逐回合结果：跟住就几 px，丢球就是 320")
    ax[1].set_ylim(0, 360); ax[1].grid(axis="y", alpha=.3)

    fig.suptitle("二自由度云台视觉跟踪：标签模型 vs 学习策略 vs 学习+主动搜索", fontsize=13)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=140)
    print("saved", OUT)
    for label, _, d in rows:
        print("  %-8s hold25=%3.0f%%  逐回合=%s" % (
            label, 100 * d["hold25"], [round(r["mean_err_px"], 1) for r in d["rows"]]))


if __name__ == '__main__':
    main()

