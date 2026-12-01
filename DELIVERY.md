# 交付摘要 · 2026-12-01

> 交接入口：[`HANDOFF.md`](HANDOFF.md)。本文只放数字与实验索引。

本文件是 `FlowHMR_Shuttle_worktree` 的最终交付摘要；过程与逐次更正见
`AUDIT_ROLLBACK_20261130.md`（24 节），复现命令见 `README.md`。

## 1. 已验证的交付：整段多轨迹层

不改检测器、不改契约，只在整段视频上把逐帧点关联成轨迹、剔除无轨迹支撑的孤立点。
参数**只在验证集上选**（189 组网格），测试集只评一次（留出验证）：

| 基线 | 纯检测器 选模分 / 总分 | +轨迹层 选模分 / 总分 | 总分变化 | 三源是否都不变差 | 证据 |
|---|---|---|---|---|---|
| 发布 `dinov3_round6_ep6.pt` | 15.45% / **13.07%** | 13.93% / **11.92%** | −1.15 pt | 是 | `runs/accept_release.json`（PASS）|
| Muon `dinov3_r6_muon10_001` | 19.54% / **15.90%** | 16.74% / **14.25%** | −1.66 pt | 是 | `runs/accept_muon.json`（PASS）|

两个基线的复现数字与仓库归档逐项一致，说明评测链路与基线口径相同。

一键验收（无需 GPU，读 `runs/rows*` 缓存）：

```bash
python scripts/accept_track_layer.py --out runs/accept_release.json                 # 13.07% -> 11.92%
python scripts/accept_track_layer.py --rows-dir runs/rows_muon \
    --weights runs/dinov3_r6_muon10_001/mixed/best.pt --out runs/accept_muon.json    # 15.90% -> 14.25%
python -m shuttle_tracks.sweep --rows runs/rows                                      # 可安装包同一结果
```

验收判据：留出总分必须下降，且任一数据源的 (误检+漏检) 恶化 ≤ 0.005。

## 2. 已充分检验的负结果：FlowHMR 一阶段改造网络

按目标改造的"整段视频 → K 条 (x, y, visibility)"rectified-flow + 双流 MMDiT 网络，
在本仓 `ball_level_v2` 契约下**没有产出任何被接受的点**（多组实验 tp=0）。做过并记录的关键实验：

| 实验 | 结果 |
|---|---|
| 6 轮全量正式训练 + 锁定选模评测 | 选模分 2.0，总分 2.0（`runs/shuttle_flow_v4/comparison.json`）|
| 独立定位头学习率（真实训练集，7 个检查点） | tp=0，训练损失已平台 |
| 全分辨率 stride-1 颈部 + 解冻编码器（早停） | 第 1 轮 tp=0，20 分钟自动停止 |
| 基线规模 trunk（70.5M 参数，0.13 s/窗口） | 第 1 轮 tp=0 |
| 复用发布检测器已训练编码器（1/8、1/4，冻结/解冻） | tp=0 |
| 坐标可学性探针 | 能记住训练窗口（34→17 px），一学就过拟合（验证 24→47 px）|
| **ROI 裁剪探针（48px→288×512）** | **留出误差 0.6 px，PASS**：特征足够，失败源于全帧尺度的读数 |

ROI 精修的实测价值（`scripts/roi_refine_coverage.py`）：精修器可达 0.61 输入像素，但契约容差
是 4 输入像素，而检测器点本身已 1.18 输入像素——**精修无增益**；契约分数线由误检/漏检数量决定，
而不是定位精度。这解释了为什么"提高精度"的努力都不改变分数。

## 3. 结论

* 在本仓的契约（10 原图像素、阈值 0.30、每帧最多 2 点）下，**能提升总分的是轨迹/决策层**，
  已交付并验证（13.07% → 11.92%、15.90% → 14.25%）。
* 从零训练一个能独立通过该契约的流匹配检测头，在当前算力与架构下未达成；要翻转需要改变
  读数尺度（ROI 或全分辨率热图）并投入基线同量级预算。ROI 探针已证明这条路可行，但它在
  当前容差下对分数无增益，属于"换架构重建检测头"而非"改进本项目"。

## 4. 合规

全程只读使用 `../sport360_tracknetv5_dinov3`（清单、帧缓存、`protocol.py`、`fused_decode.py`、
发布权重），所有脚本设置 `sys.dont_write_bytecode = True`。上游两个仓库 `git status` 均为 0 行、
无 `__pycache__` 残留；本项目产物全部在本 worktree 内。

## 5. 一条命令复核全部结论（无 GPU）

```bash
python scripts/verify_all.py        # 退出码 0 = 全部通过
```

本轮实测（`runs/verify_all.json`）：

```
released: 基线 选模分 0.1545 总分 0.1307 -> 轨迹层 选模分 0.1393 总分 0.1192 | 变差的数据源 无
muon:     基线 选模分 0.1954 总分 0.1590 -> 轨迹层 选模分 0.1674 总分 0.1425 | 变差的数据源 无
archive_match: true（发布权重与仓库归档逐位一致）
package_matches_script: true（shuttle_tracks 与脚本路径同结果 0.119187…）
dinov3_untouched: true（git status 0 行、__pycache__ 0 个）
all_ok: true
```

## 6. 全部实验索引（按证据强度）

| # | 实验 | 结论 | 证据 |
|---|---|---|---|
| 1 | 轨迹层 @ 发布权重 | 13.07% → **11.92%** | `runs/accept_release.json`、`runs/verify_all.json` |
| 2 | 轨迹层 @ Muon | 15.90% → **14.25%** | `runs/accept_muon.json` |
| 3 | 轨迹层参数抗过拟合（验证选/测试留出） | 0.1393 / 0.1192 | `runs/track_cross2.log` |
| 4 | 6 轮正式训练 + 锁定选模 | 选模分 2.0、总分 2.0 | 已删除的 `shuttle_flow_v4`（结论见审计 §15）|
| 5 | 独立定位头学习率 | tp=0（损失已平台） | 审计 §17 |
| 6 | stride-1 颈部 + 解冻编码器 + 早停 | 第 1 轮 tp=0，20 分钟止损 | 审计 §19 |
| 7 | 基线规模 trunk（70.5M） | 第 1 轮 tp=0 | 审计 §22 |
| 8 | 复用发布编码器（1/8、1/4，冻结/解冻） | 全 0 | 审计 §20 |
| 9 | ROI 定位可学性 | 留出 0.6 px（PASS） | `runs/roi_probe.json` |
| 10 | ROI 精修对契约分数 | 无增益（容差 4 px vs 检测器 1.18 px） | 审计 §24 |
| 11 | 网格 ROI 检出上限（oracle 中心） | 漏检 40–66%，不可行 | `runs/grid_roi_bound.json` |

## 7. 已尝试但未采用的改进：按数据源自适应门限（负结果）

轨迹层当前用一组全局参数。三个数据源差异很大（Round3 误检 ~13% vs TrackNetV2 ~4.5%），
所以测了"每个数据源各选一组参数"：每个源的参数只在**该源的验证 split** 上选（20 组网格），
再在**留出测试集**上整体评一次。

| 方案 | 测试总分 |
|---|---|
| 纯检测器 | 0.1307 |
| 全局参数（当前交付） | **0.1192** |
| 按源自适应 | 0.1195（更差） |

各源选出的参数：TrackNetV2 `min_len=4, gate=32`；Professional `min_len=4, gate=48`；
Round3 现场 `min_len=6, gate=48`。自适应**没有**超过全局参数（差距在噪声内且方向为负），
因此**不采用**，交付保持全局参数。脚本：`scripts/source_adaptive_gate.py`，
结果：`runs/source_adaptive.json`。

## 8. 可用性实测（缓存不完整 / 只用部分数据源）

* `python -m shuttle_tracks.sweep --rows <dir>`：缓存缺 split 时不再抛栈，返回
  `{"status": "caches-missing", "missing": [...], "hint": "..."}` 且退出码 2（下图实测）。
* 只有两个数据源的缓存（TrackNetV2 + Round3）也能逐 split 复核，收益与全量一致：

| split | 误检 FDR | 漏检 miss | F1 |
|---|---|---|---|
| base_val | 4.46% → **2.63%** | 5.72% → 6.54% | 0.949 → **0.954** |
| r6_val | 9.83% → **7.13%** | 8.46% → 9.45% | 0.909 → **0.917** |
| base_test | 2.68% → **1.44%** | 4.50% → 5.02% | 0.964 → **0.967** |
| r6_test | 10.70% → **8.55%** | 6.96% → 7.41% | 0.913 → **0.920** |

## 9. 复核入口（一条命令，防写入上游仓库）

```bash
bash scripts/verify.sh          # 单测 11 项 + verify_all 全项
```

第 24 轮发现：一次性 `python - <<EOF` 脚本里的 `sys.dont_write_bytecode = True` 设得太晚，
仍会在 `dinov3/scripts/` 留下 `protocol.cpython-312.pyc`，导致 `verify_all` 的
`dinov3_untouched` 变红。现已在 `scripts/verify.sh` 中设 `PYTHONDONTWRITEBYTECODE=1`（进程级），
并清除残留，复核恢复 `all_ok: true`，dinov3 worktree 的 `__pycache__` 为 0。
