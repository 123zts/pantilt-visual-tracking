# Pan-Tilt Visual Tracking — 经典视觉伺服 vs 学习策略

**一台二自由度云台 + 一个摄像头，用「看图 → 转角度」的方式把移动的红球锁在画面中心。**
项目做了两件事：① 在 MuJoCo 里手写云台模型并实现经典视觉伺服（IBVS），把跟踪误差压到 **1.9 px**；
② 用同一套数据训练行为克隆策略（BC），在**外观扰动**条件下用 60% 的保持率换掉经典方案的 20%。

![Python](https://img.shields.io/badge/Python-3.12-blue)
![MuJoCo](https://img.shields.io/badge/MuJoCo-4.1-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)
![Cost](https://img.shields.io/badge/BOM-%C2%A585~175-success)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 这是什么（30 秒看懂）

云台 = 两个舵机（一个左右转，一个上下转）+ 一个摄像头。
目标是一个滚来滚去的小球，要求在**不让球跑出画面中心**的前提下一直跟着它。

- **经典方案（IBVS）**：用颜色阈值找到球 → 算它偏离画面中心多少像素 → 用图像雅可比反推出该转多少角度。**不用学习，精度极高**，但前提是「球必须是那个颜色」。
- **学习方案（BC）**：拿经典方案当老师，采集 1.2 万条「画面 + 当前角度 → 该转多少」的样本，训一个 CNN。精度差一截，但训练时做了颜色/光照随机化，**换个颜色的球也能跟**。

这两个方案的对比就是本项目的核心结论：**精度与鲁棒性在这里是此消彼长的**。

## 结果（5 回合 × 8 秒，160×160 图像）

**注意：直接看「平均像素误差」会被误导**——BC 是双峰的：要么跟住（每回合 1~13 px），要么彻底丢球（出画，按 320 px 计）。所以下面同时给「回合级成功率」和「跟住时的精度」。

| 方案 | 标称 | **盲起点** | 外观扰动 | 跟住时误差 |
|---|---|---|---|---|
| **IBVS（经典）** | **5/5** | **3/5** | 1/5 | **1.9 px** |
| BC 1 帧 | 3/5 | 1/5 | — | 2.8 px |
| BC 2 帧（帧堆叠） | 3/5 | 1/5 | — | 2.0 px |

> **盲起点** = 开局把云台转到随机朝向（球通常不在画面内），专门测「丢了能不能找回来」。

> **结论：论精度学习不输经典（2~3 px vs 1.9 px），论恢复能力经典完胜（3/5 vs 1/5）——差别不在控制律，而在 IBVS 会主动扫视，BC 只会朝一个方向盲转。**

> **这张表最该看的是第三列**：只要没丢球，BC 的误差就是 **1~3 px**，和经典视觉伺服（1.9 px）同级。所有失败都是同一件事——**球出画之后就再也找不回来**（下表里 320 px 就是“出画按最差计”）。

![对照](assets/compare.png)

- 演示视频（侧面视角 + 云台视角，带准星与 HUD）：`assets/pantilt_demo_ibvs.mp4`、`assets/pantilt_demo_bc.mp4`

## 四个值得记住的点

1. **建模错一个轴就全错**：最初把俯仰轴设成与光轴共线（`axis="1 0 0"` 而相机看向 +x），结果「上下转」只是让画面滚转，跟踪误差卡在 25 px、俯仰指令全程饱和。改成 `axis="0 1 0"` 后误差直接掉到 **1.9 px**。
2. **经典视觉伺服的精度来自「算」，不是「学」**：一次数值标定得到图像雅可比 $J\approx\begin{bmatrix}162&-31\\26&-121\end{bmatrix}$ px/rad，之后只是矩阵求逆 + 比例控制。
3. **学习策略的价值在鲁棒性，而不在精度**：外观一变，IBVS 的回合成功率从 100% 掉到 20%（颜色阈值失效）；2 帧输入的 BC 在扰动下仍有 **80% 回合跟住、误差 2.1 px**。**只要不丢球，BC 的精度和 IBVS 是同一量级（2~4 px）**——真正的短板是「丢球后不会主动搜索」。
4. **两种方案可以合起来 —— 但我们实测的直接融合失败了**：加权（0.7·IBVS+0.3·BC）与回退式（检测不到才用 BC）都把 IBVS 从 **1.9 px 拖到 65.7 px**。原因是 BC 没学会「目标出画后主动搜索」：IBVS 会左右扫视，而 BC 只会朝一个方向盲转。融合的前提是先给 BC 加上搜索行为（见 `docs/02` §3.1）。

## 系统结构

```
仿真（MuJoCo，models/pantilt.xml）            真机（同一套控制器接口）
  ┌────────────────────┐                    ┌────────────────────┐
  │ 两轴铰链 + 位置伺服   │                    │ MG90S ×2 + PCA9685  │
  │ 相机挂在俯仰臂上     │   src/*.py 复用     │ USB 摄像头           │
  │ 目标球 = mocap 刚体  │ ─────────────────► │ Arduino/ESP32 串口桥 │
  └────────────────────┘                    └────────────────────┘
        │                                            │
        └──────── 同一套：检测 → 控制 → 评估 → 录像 ────┘
```

## 快速开始（全部仿真，无需硬件）

```bash
pip install mujoco==4.1.0 torch numpy matplotlib imageio imageio-ffmpeg pillow
cd PanTiltTracker

# 1) 经典 IBVS 闭环评估（自动数值标定雅可比）
python src/pantilt_pid.py --episodes 3 --seconds 8

# 2) 采集教师数据（含外观随机化）
python src/collect_teacher.py --episodes 40 --seconds 6 --randomize --out data/train_dr.npz

# 3) 训练 BC
python src/train_pantilt_bc.py --epochs 25 --data data/train_dr.npz

# 4) 四组对照（IBVS/BC × 标称/扰动）
python src/evaluate_pantilt.py --policy ibvs --condition nominal --episodes 5 --out results/ibvs_nominal.json
python src/evaluate_pantilt.py --policy bc   --condition perturb --episodes 5 --out results/bc_perturb.json

# 5) 出对照图 + 演示视频
python src/plot_pantilt.py
python src/record_pantilt.py --policy ibvs --out assets/pantilt_demo_ibvs.mp4
python src/record_pantilt.py --policy bc   --out assets/pantilt_demo_bc.mp4

# 6) 无硬件也能验证真机链路（仿真后端）
python src/hw_bridge.py --dry-run --policy bc --seconds 10
```

## 上真机（免焊，约 ¥120~190）

| 件 | 必须认准的规格 | 参考价 |
|---|---|---|
| MG90S 金属齿轮舵机 ×2 | 带 3P 母头（可直接插板） | ¥12~16 |
| 二自由度云台支架 | 含 U 型架 + 舵机安装件 | ¥8~20 |
| PCA9685 模块 | **带绿色 2P 接线端子**（电源免焊） | ¥10~15 |
| ESP32 / Nano（**排针已焊**） | 串口→I²C 桥 | ¥15~45 |
| 5V 3A 电源 + **DC 转接线端子** | 免焊 DC 转接块 | ¥20~35 |
| 母对母杜邦线 4 根 | ESP32 ↔ PCA9685 | ¥5 |
| USB 摄像头 720p | **UVC 免驱 + 能关自动曝光** | ¥30~60 |

> 全程零焊接：插舵机、插 4 根杜邦线、电源拧到绿色端子、USB 插电脑。装完先跑 `python src/hw_selftest.py --port COM5`，它会逐个舵机摆一次并提示每步失败该查什么。不想碰接线就买 USB 舵机控制板（Pololu Maestro 6，约 ¥200~300，一根 USB 直连电脑）。

固件在 `firmware/servo_bridge/servo_bridge.ino`（串口命令 `P<角度> T<角度>`），PC 侧 `src/hw_bridge.py` 直接对接。**详细接线、组装与标定流程见 `docs/03-真机采购与组装.md`。**

## 仓库结构

```
PanTiltTracker/
├── README.md
├── models/pantilt.xml          # 手写 MJCF：两轴云台 + 相机 + 目标球
├── src/
│   ├── pantilt_env.py           # 仿真环境（相机投影真值、外观随机化、目标轨迹）
│   ├── pantilt_pid.py           # 经典 IBVS：颜色检测 + 数值雅可比 + 比例/积分/前馈
│   ├── collect_teacher.py       # 教师数据采集
│   ├── train_pantilt_bc.py      # 行为克隆训练
│   ├── evaluate_pantilt.py      # 统一评估（IBVS/BC × 标称/扰动）
│   ├── record_pantilt.py        # 双视角演示视频（含准星与 HUD）
│   ├── plot_pantilt.py          # 对照图
│   └── hw_bridge.py             # 真机桥接（串口）/ 仿真 dry-run
├── firmware/servo_bridge/       # Arduino / ESP32 固件
├── docs/                        # 原理、实验、采购与组装
├── assets/                      # 对照图、演示视频
└── results/                     # 评估 JSON
```

## 文档索引

| 文档 | 内容 |
|---|---|
| [01 · 建模与控制器原理](docs/01-建模与控制器原理.md) | MJCF 设计、图像雅可比、IBVS 公式、那个「轴设错」的 bug |
| [02 · 实验：IBVS vs BC](docs/02-实验-经典伺服与学习策略.md) | 采集/训练/评估协议、四组对照、结论与局限 |
| [03 · 真机采购与组装](docs/03-真机采购与组装.md) | BOM、接线表、组装与标定流程、验收标准 |
| [04 · 购买链接与核对清单](docs/04-购买链接与核对清单.md) | 京东直链 + 淘宝/拼多多搜索直达 + 下单前核对项 |
| [05 · 零基础组装接线手册](docs/05-零基础组装接线手册.md) | 10 根线逐根对号、组装 5 步、故障对照表 |
| [06 · 项目总结](docs/06-项目总结.md) | 交付清单、结果、五条结论、复现命令 |

## 局限与下一步

- 目标只有「一个球」；没有遮挡、多目标、无纹理目标；
- BC 精度受限于「完美几何模型」的缺失，可以试**BC + IBVS 融合**（BC 粗定向、IBVS 精修）；
- 真机未验证；`hw_bridge.py` 的 dry-run 已跑通，硬件到货后需重做一次雅可比标定；
- 下一步可加**丢球后的主动搜索策略**（当前 BC 会一直朝错误方向转）。

## 相关项目

姊妹项目：**[SO-101 视觉到达（模仿学习 + 瓶颈解剖）](https://github.com/123zts/so101-visual-reaching)** —— 6 轴机械臂的视觉行为克隆、DAgger 与系统化瓶颈分析。

## 致谢与许可

- MuJoCo（Google DeepMind）物理仿真
- 硬件参考：SO-ARM100 / LeRobot 生态、幻尔（Hiwonder）二自由度云台模块

MIT License，见 [LICENSE](LICENSE)。