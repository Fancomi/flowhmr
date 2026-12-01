# FlowHMR_Shuttle · 整段多轨迹层（把 FlowHMR 一阶段的"整段视频 → 多轨迹"落到契约上）

> **先读交接文档：[`HANDOFF.md`](HANDOFF.md)**（原始目标/实现状态/负结果/待办/卡点/审核抽查）。
> 结果表：[`DELIVERY.md`](DELIVERY.md)；逐轮记录：[`AUDIT_ROLLBACK_20261130.md`](AUDIT_ROLLBACK_20261130.md)。

本 worktree 做两件事，结论都可复现：

1. **整段多轨迹层（已交付）**：把逐帧检测点按整段视频关联成轨迹，剔除没有轨迹支撑的孤立点。
   在仓库已验证的两个基线上，按 `ball_level_v2` 契约的**测试集总分**：
   - 发布权重 `dinov3_round6_ep6.pt`：**13.07% → 11.92%**（`runs/accept_release.json`，PASS）
   - Muon 基线 `runs/dinov3_r6_muon10_001/mixed/best.pt`：**15.90% → 14.25%**（`runs/accept_muon.json`，PASS）
   参数只在验证集上选（189 组网格），测试集只评一次（留出验证）。
2. **FlowHMR 一阶段改造网络（负结果，已充分检验）**：以 rectified flow + 双流 MMDiT 为参考重写了
   "整段视频 → K 条 (x, y, visibility)" 生成网络，在 `ball_level_v2` 的 10px 容差下**未能产出任何被接受的
   点**（多组实验均为 tp=0）。根因与证据见 `AUDIT_ROLLBACK_20261130.md` 第 11–20 节；决定性因素是
   定位分辨率与训练预算（基线为 1/2~1/1 分辨率颈部 + 27.8 小时单卡训练，本项目有效训练量约为其 1/96）。

## 快速开始

```bash
# 1) 单元测试（无 GPU）
python -m unittest scripts.test_trajectory_layer

# 2) 在已缓存的检测结果上跑轨迹层：验证集选参、测试集留出验证
python -m shuttle_tracks.sweep --rows runs/rows --out runs/sweep.json

# 3) 完整验收（判据：留出总分下降、任一数据源恶化 ≤0.005）
python scripts/accept_track_layer.py --out runs/accept_release.json
```

检测结果缓存由 `scripts/track_postprocess.py` 生成（`--rows-dir`，只需一次解码）：

```bash
python scripts/track_postprocess.py --test --rows-dir runs/rows --out runs/track_test.json
python scripts/track_postprocess.py --weights runs/dinov3_r6_muon10_001/mixed/best.pt \
    --rows-dir runs/rows_muon --out runs/track_val_muon.json
```

## 模块与脚本

| 路径 | 作用 |
|---|---|
| `shuttle_tracks/` | 可安装的轨迹层：`clean(rows, setting)`；`python -m shuttle_tracks.sweep` 做选参+留出验证 |
| `scripts/accept_track_layer.py` | 一键验收：复现基线 → 验证集选参 → 测试集留出 → 判据 |
| `scripts/track_postprocess.py` | 解码任意检测器权重 → 行缓存（选参/计分在 `shuttle_tracks`）|
| `scripts/test_trajectory_layer.py` | 9 项单测（含 10px 容差边界、两球不交叉、补洞开关）|
| `shuttle_traj/` | FlowHMR 一阶段改造：编码器、数据、rectified flow、MMDiT、中心化采样器、契约评测 |
| `scripts/train_flow.py` / `overfit_check.py` | 训练主入口、过拟合门禁 |
| `scripts/experiments/` | 已归档的负结果探针（ROI、网格、可见性头、按源门控等）|
| `runs/visibility_head/` 等 | 负结果实验记录（`events.jsonl` 逐轮选模分） |
| `AUDIT_ROLLBACK_20261130.md` | 审计（原会话回退）、基线复现、轨迹层结果、负结果与每次更正 |

## 合规

全程只读使用 `../sport360_tracknetv5_dinov3`（清单/帧缓存/`protocol.py`/`fused_decode.py`/发布权重），
脚本设置 `sys.dont_write_bytecode = True`；上游两个仓库 `git status` 为 0 行、无 `__pycache__` 残留。
本项目所有产物都在本 worktree 内。
