"""重新统计：BC 的结果是双峰的——要么跟住（<25px），要么彻底丢球（出画）。
   所以正确指标是「回合级成功率 + 成功回合内的精度」。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

R = Path(str(ROOT / "results"))
CAP = 320.0

CASES = [
    ("ibvs_nominal", "IBVS\n标称"),
    ("bc_nominal", "BC 1帧\n标称"),
    ("bc_stack2_nominal", "BC 2帧\n标称"),
    ("ibvs_blind", "IBVS\n盲起点"),
    ("bc_blind", "BC 1帧\n盲起点"),
    ("bc_stack2_blind", "BC 2帧\n盲起点"),
    ("ibvs_perturb", "IBVS\n外观扰动"),
]


def load(name):
    p = R / (name + ".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def stats(d):
    errs = np.array([r["mean_err_px"] for r in d["rows"]])
    good = errs < CAP - 1
    return good.mean(), (errs[good].mean() if good.any() else np.nan)


rows = []
for key, label in CASES:
    d = load(key)
    if not d:
        continue
    rate, prec = stats(d)
    rows.append((label, rate, prec, [r["mean_err_px"] for r in d["rows"]]))

labels = [r[0] for r in rows]
rates = [100 * r[1] for r in rows]
precs = [r[2] for r in rows]

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.arange(len(rows))
palette = ["#3ea6ff", "#37d67a", "#8b5cf6", "#ff9f43", "#e05252", "#c026d3", "#0ea5e9", "#f59e0b"]
colors = [palette[i % len(palette)] for i in range(len(rows))]

ax[0].bar(x, rates, color=colors)
for i, v in enumerate(rates):
    ax[0].text(i, v + 3, "%d%%" % round(v), ha="center", fontsize=10)
ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=9)
ax[0].set_ylabel("回合级成功率 (%)"); ax[0].set_ylim(0, 118)
ax[0].set_title("每回合是否全程跟住（5 回合）"); ax[0].grid(axis="y", alpha=.3)

for i, (lab, _, _, errs) in enumerate(rows):
    ys = [min(e, 340) for e in errs]
    ax[1].scatter([i] * len(ys), ys, s=46, color=colors[i], alpha=.85, zorder=3)
    if precs[i] == precs[i]:
        ax[1].hlines(precs[i], i - 0.32, i + 0.32, color="k", lw=2, zorder=4)
ax[1].axhline(25, ls="--", c="r", lw=1)
ax[1].text(len(rows) - 0.6, 30, "25 px 目标线", color="r", fontsize=8)
ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=9)
ax[1].set_ylabel("每回合平均误差 (px, 出画截断 320)")
ax[1].set_title("逐回合结果：跟住就是几 px，丢球就是 320（黑线=成功回合均值）")
ax[1].set_ylim(0, 360); ax[1].grid(axis="y", alpha=.3)

fig.tight_layout()
out = Path(str(ROOT / "assets/compare.png"))
fig.savefig(out, dpi=140)
print("saved", out)
for lab, rate, prec, _ in rows:
    print("  %-14s 回合成功率=%3.0f%%  成功回合平均=%.1f px" % (lab.replace("\n", " "), 100 * rate, prec))
