# 交接文档 · FlowHMR_Shuttle_worktree（v2）

> **给接手者（在 ducc 上继续）。** 本文件是**唯一入口**，v2 于 2026-12-01 12:50 重写，
> **完全替换**了旧版交接文档。旧版沿用的结论已逐条核对后并入本文；不准确处已更正。
>
> 一句话现状：**规则轨迹层已交付并通过复核（13.07% → 11.92%）；FlowHMR 式生成网络的
> 第一版失败（tp=0）；第二版（空间条件 + 冻结已训练编码器 + 热图局部解码）已完成设计，
> 尚未写一行实现代码。**
>
> 其他文档：`AUDIT_ROLLBACK_20261130.md`（24 节历史审计，含每次自我更正）、`DELIVERY.md`（交付表）、
> `PROJECT.md`（项目说明）。三者是历史记录，本文是当前真相。

---

## 0. 先读这一段（接手时的三条硬约束）

1. **不要修改** `../sport360_tracknetv5` 和 `../sport360_tracknetv5_dinov3` 两个仓库的任何文件。
   `make verify` 会检查 dinov3 仓库 `git status` 为 0 行、无 `__pycache__`。所有脚本已设
   `PYTHONDONTWRITEBYTECODE=1` / `sys.dont_write_bytecode`，**保留这个习惯**（含 heredoc）。
2. **不要重复已否定的方向**（§6 负结果清单），尤其是"整帧特征图回归坐标""调损失/学习率/分辨率"。
3. **本机 git 凭据以明文 token 形式存在**：`/root/.gitconfig` 的 `url.<token>@github.com/Fancomi/.insteadOf`
   与另一条 GitLab `glpat-` 规则。`git remote -v` 会把它打印出来，**不要贴进日志/文档/提交**；
   上文两次工具输出已泄露过，建议让用户在 GitHub/GitLab 重新签发。

---

## 1. 原始目标（逐条，照抄）与当前状态

> ① 以 FlowHMR 一阶段（流匹配）为参考，在独立 worktree 实现"整段羽毛球视频 → 多轨迹 (x,y,visibility)"网络；
> ② 复用 dinov3 分支的数据清单 / 帧缓存 / `ball_level_v2` 评测口径；
> ③ 在 GPU6 上完成冒烟、过拟合验证、正式训练与选模评测；
> ④ 与 13.07% 的现有基线对比；
> ⑤ 不修改 `sport360_tracknetv5` 及其 `dinov3` worktree 的既有文件。

| # | 状态 | 说明 |
|---|---|---|
| ① | **未达成**（v1 网络 tp=0）。v2 方案已定，未实现 | 见 §4、§5 |
| ② | **达成** | 直接 import dinov3 的 `protocol.py`；基线复现逐位一致 |
| ③ | **达成**（v1） | 冒烟/过拟合/6 轮训练/锁定测试都跑过；结果是否定的 |
| ④ | **达成，但分属两层** | 轨迹层 13.07%→11.92%；**flow 网络本身 200%** |
| ⑤ | **达成** | `runs/verify_all.json`: `dinov3_untouched: true` |

用户 2026-12-01 12:24 补充澄清（**决定 v2 方向，务必遵守**）：
- 热图检测器用户已研究很多，**不替换**；
- 真正想要 FlowHMR 的是 **MM-DiT 生成过程"从噪声到运动"，再接解码**；
- 编码器可用 dinov3 分支已训练好的权重；
- SAM 3D Body、手部特征、SMPL/FK、足接触、GRPO 物理奖励**都不需要**。

---

## 2. 代码与环境现状（核实于 2026-12-01 12:40）

### 2.1 Git

```
origin   https://github.com/Fancomi/flowhmr.git      （用户 fork；main 与 upstream 同为 269e76c）
upstream https://github.com/flowhmr/flowhmr.git
分支 shuttle-trajectory，已推到 origin（远端=本地=5f8bfbd），工作区干净
```

提交：
| commit | 内容 |
|---|---|
| `d6b8ac1` | `shuttle_traj` 网络 + 训练/过拟合/冒烟脚本 + `configs/shuttle_flow_round6_v1.json` + 归档负结果探针 |
| `57bdc39` | `shuttle_tracks` 轨迹层、`pyproject.toml`、`Makefile`、复核脚本 |
| `5f8bfbd` | `PROJECT.md` / `DELIVERY.md` / `HANDOFF.md` / `AUDIT_ROLLBACK_20261130.md` |

> 注意：fork 的 main 仍是 `269e76c`。如需合并，开 PR：
> https://github.com/Fancomi/flowhmr/pull/new/shuttle-trajectory

### 2.2 环境

- Python：`/root/miniconda3/envs/dyh312_env/bin/python`（torch 2.6.0+cu124）。GPU6 空闲（502 MiB）。
- 数据清单：`../sport360_tracknetv5_dinov3/configs/dataset_shuttle4_round6.json`
- 帧缓存：`../sport360_tracknetv5_dinov3/cache/shuttle4_round6_frames`（288×512 PNG）
- 已训练检测器权重（**v2 要用**）：
  - 发布权重 `../sport360_tracknetv5_dinov3/weights/dinov3_round6_ep6.pt`（评分 13.07%）
  - Muon 权重 `../sport360_tracknetv5_dinov3/runs/dinov3_r6_muon10_001/mixed/best.pt`（15.90%）
  - checkpoint 结构：`{"model": state_dict}`，319 个键，前缀 `encoder.` / `neck.` / `head.` 等
- 行缓存（复核必需，不入 git）：`runs/rows/`（发布权重）、`runs/rows_muon/`（Muon），各约 14 MB；
  可用 `make rows`（GPU）重建。

### 2.3 本 worktree 文件

| 路径 | 用途 |
|---|---|
| `shuttle_traj/` | v1 生成网络：`encoder.py` `data.py` `flow.py` `model.py` `sampler.py` `evaluate.py` |
| `shuttle_tracks/` | **交付物**：`layer.py`（关联/筛除）、`scoring.py`（共享计分）、`sweep.py`（选参） |
| `scripts/` | `verify.sh` `verify_all.py` `test_trajectory_layer.py` `train_flow.py` `overfit_check.py` `smoke_test.py` `track_postprocess.py` `accept_track_layer.py` `run_report.py`；`experiments/` 为归档负结果 |
| `configs/shuttle_flow_round6_v1.json` | v1 主训练配置；`configs/experiments/` 为历史变体 |
| `pyproject.toml` `Makefile` | 打包 `shuttle_tracks`；`make verify/rows/sweep` |
| `runs/` | 行缓存 + 评测 JSON + 训练事件日志（checkpoint 已删，见 §7） |

---

## 3. 已验证的数字（可直接引用）

`runs/verify_all.json`（`make verify` → `all_ok: true`）：

```
released(dinov3_round6_ep6): 基线 选模分 0.1545 / 总分 0.1307  ->  轨迹层 0.1393 / 0.1192  变差数据源：无
muon      (r6_muon10):       基线 选模分 0.1954 / 总分 0.1590  ->  轨迹层 0.1674 / 0.1425  变差数据源：无
archive_match / package_matches_script / dinov3_untouched 均 true
```

- 归档基线必须逐位等于 `0.15447721269931786` / `0.13066350792812495`。
- 两套检测器**各自**在验证集上选参：发布权重 `gate=48`，Muon `gate=32`（旧文档只写了 48，已更正）。
  `shuttle_tracks/layer.py` 的 `SETTING` = 发布权重的选择 `{min_len:6, fill:0, gate:48, max_gap:2, max_slots:2}`。
- `pip install` 验证过：临时 venv、`/tmp` 下运行 sweep，复现 `0.11918705237419676`。
- 训练器回归：`forward(..., return_aux=True)` 改造后，新旧实现 velocity/loss/全部梯度/`sample()` **逐位相等**。

### 3.1 必须说清楚的"矛盾"（旧文档 §4.1，仍成立）

"超过 13.07%"**不是本项目的神经网络产出的**：
- x/y 来自已完成训练的检测器；
- 本项目的贡献是**整段多轨迹层**（关联、剔除短假轨迹）；
- 本项目 v1 flow 网络自身：**tp = 0**。

---

## 4. v1 网络的失败结论（详细数据，v2 必须绕开）

正式训练（`runs/shuttle_flow_v4/`，6 轮，训练损失 1.84→0.76 持续下降）：

| 指标 | base_test | professional_test |
|---|---|---|
| 真实球数 | 9618 | 11947 |
| 输出点数 | 10744 | 17143 |
| **命中 tp** | **0** | **0** |
| 背景误报率 | 64.3% | 65.7% |
| 总分 | **200% (2.0)** | 2.0 |

四个划分**全部** tp=0（fdr=1.0、miss=1.0）：`base_test`、`professional_test`、`hard_val`（背景误报 85.6%）、
`r6_test`（83.0%）。即连验证集也没有避开门槛问题。

定位误差：固定 batch 可压到 5.5 px，但**全量 1 轮后验证集仍 ~42 px**，v4 时验证集 ~40–60 输入 px
（≈150 原图 px），远大于 10 px 容差。

**结构性根因（写代码前必须理解）**：v1 把每帧压缩成**一个全局 token** 作为 MM-DiT 的条件。
- FlowHMR 能这么做，是因为条件来自 SAM 3D Body，3072 维特征里已含人体姿态（全局量）；
- 羽毛球信息在"哪个像素"，压成 token 后就丢了；
- 所以 v1 的 tp=0 说明的是**条件给错了**，不能证明"噪声→轨迹"范式本身不行。这就是 v2 存在的理由。

其他 v1 事实：
- 训练用 16 帧窗口（显存所限），不是真正的整段；"epoch/cycle" 与 dinov3 分支不同义
  （v1 1 cycle = 17,230 窗口；基线 1 epoch ≈ 8×10⁵ 帧实例），**不可直接比较**；
- 编码器冻结、stride-1 颈部、独立定位头（`loc_lr` 已证明无效，配置里保留只为复跑那次否定实验）；
- `evaluate.py` 用 `model.deterministic` 决定 `steps=None`，是为归档 `VisibilityNet` 留的兼容，未改。

---

## 5. v2 方案（**已设计，未实现**）

> 已在对话中确认；用户回 "ok go"。**ducc 上的第一步是先把 §5.3 第 0 步做完并提交。**

### 5.1 取舍表

| FlowHMR 组件 | 处理 | 球版本对应 |
|---|---|---|
| SAM 3D Body / YOLOX / 手部特征 / SMPL/FK / 足接触 / GRPO 奖励 | **删除** | — |
| 视觉条件（3072 维人体 token，`flowhmr/pipeline/v2m_inference.py:~1085-1125`） | **替换** | 冻结 `dinov3_round6_ep6.pt`，取**空间特征图**做每帧 token（带 2D 位置编码），约 288 token/帧 |
| `MMDoubleStreamBlock` + narrowband 掩码（`flowhmr/network/hymotion_mmdit_for_v2m.py`） | **复用** | 运动流 = K 轨迹 × T 帧；上下文流 = 每帧空间 token；时间邻近掩码（对应 `narrowband_v2m`，帧窗 ≈3） |
| rectified flow、logit-normal 时间采样、`pred_type: x1`、Euler 采样 | **复用** | 与 `configs/grpo/model.yml` 一致 |
| 一次调用出整段、并行采样、局部注意力计划 `build_local_attention_plan` | **复用** | v1 沿用过的优点保留 |
| 运动潜变量 491 维 → SMPL 解码 | **替换** | K 条轨迹 × 每帧 (x, y, 可见性) + 出现/消失标记；解码 = 轨迹 → 冻结检测器热图上 **±8 px 局部 soft-argmax 亚像素修正** |

### 5.2 为什么这不是"重复 v1"

决策权在生成器：几颗球、哪条是哪条、遮挡补帧、假轨迹剔除——整段上下文里一起解；
热图只负责最后几个像素。这正是当前规则轨迹层在做的事（它已经拿到 11.92%），
**生成器的及格线是超过 11.92%**，及格底线是超过 13.07%。

### 5.3 实施步骤（每步设门槛，过不了就不加预算）

**第 0 步（先做，1–2 小时，无 GPU）**：把冻结检测器拆成特征提取器 —— 这是全部工作的前置。
按 `../sport360_tracknetv5_dinov3/scripts/dinov3_tracknet.py` 的 `DINOv3Sep3TrackNet.forward` 逐步复刻：

```
frames = x.reshape(b*3, 3, h, w)                       # 9ch -> 3 帧
frames = (frames - mean) / std                         # ImageNet，register_buffer(persistent=False)
frames = F.interpolate(..., scale_factor=2, bilinear)  # input_scale=2，在 288×512 上做
for fn, stage_norm, merge in zip(encoder(frames), stage_norms, merge):
    feature = stage_norm(fn)                           # LayerNorm2d, eps=1e-6
    merged.append(merge(feature.reshape(b, 3*dim, *fhfw)))   # ConvBlock(3*dim, SKIPS)，DIMS=(96,192,384,768)，SKIPS=(64,128,256,512)
dec = neck(skip1/2/3/bottleneck 字典)                   # TrackNetV2Neck
dec = conv19(conv18(up4(dec)))                         # 1/4 分辨率（96×128），64 通道
logits = head(dec, None)                               # R_STRHead，3 输出（2 球 + 背景）
→ 同时返回 dec 特征图（生成器条件）和 logits（解码用热图）
```

验收：与 `make_model("dinov3_sep3")` 加载 `dinov3_round6_ep6.pt` 的原 `forward` **逐位相等**（同输入同种子）。
> ⚠️ **BN 陷阱**：`TrackNetV2Neck` 用 BatchNorm（`neck.conv11.conv.2.running_mean` 等）。端到端训练时
> batch 内不能混入不同 clip 的帧，按窗口 3 帧取、`train()` 前先 `eval()` 跑一遍统计，或者整段冻结颈部。

**第 1 步：单 batch 过拟合（§5.3 门槛一，几分钟）**
新模型在训练窗口上生成轨迹的 10 px 命中率应接近 100%。这一步只验证"空间 token 条件能让生成器定位"。

**第 2 步：小规模泛化（约 1 小时，GPU6）**
暂不做热图修正，验证集命中数必须**明显大于 0**（v1 六次实验从未跨过这条线）。不过就停，写负结果。

**第 3 步：完整训练 + 选模**
只在验证集选模，测试集锁定后评一次，三源（base/professional + hard）都不变差。
达标：主指标 < 11.92%（压低到 13.07% 以下算不及格但可报）。

**第 4 步：消融**（写进最终报告，否则成绩归属说不清）
- 去掉热图局部修正的分（生成器自身的贡献）；
- 冻结 vs 微调编码器；
- 轨迹槽数 K=1 vs 2。

### 5.4 已定与未定的决策

- **已定**：解码阶段允许用冻结检测器热图做 ±8 px 局部修正（推荐方案；用户回 "ok go" 默认接受）。
- **未定（实现前可再确认）**：编码器冻结 vs 微调。代价：微调才可能绕开 v1 的定位精度问题；
  风险：动已训练检测器。建议第 1、2 步先冻结，第 3 步只微调颈部 + 最深层（§5.3 第 0 步已备好）。

---

## 6. 已证伪的方向（勿重复投入，附证据）

| # | 尝试 | 结果 | 证据 |
|---|---|---|---|
| 1 | v1 flow 网络 6 轮正式训练 + 锁定选模 | tp=0，总分 2.0 | `runs/shuttle_flow_v4/comparison.json` |
| 2 | 独立定位头学习率 | 损失到平台，tp 始终 0 | AUDIT §17 |
| 3 | 全分辨率颈部 + 解冻编码器 + 早停 | 第 1 轮 tp=0 | AUDIT §19 |
| 4 | 基线规模 trunk（70.5M 参数） | 第 1 轮 tp=0 | AUDIT §22 |
| 5 | 复用发布检测器**已训练**编码器 + 小头（冻结/解冻） | 全 0；1/8 时 max logit 为负 | AUDIT §20 |
| 6 | 坐标可学性探针（冻结编码器） | 能记住训练窗（34→17 px），一学就过拟合（24→47 px） | AUDIT §22 |
| 7 | ROI 裁剪定位 | **可学**，留出 0.6 px（唯一正结果） | `runs/roi_probe.json` |
| 8 | ROI 精修实际价值 | 无增益（1.18 → 1.27 px） | `runs/roi_refine.json` |
| 9 | 网格 ROI 检出上限 | 漏检 40–66% | `runs/grid_roi_bound.json` |
| 10 | 按数据源自适应门限 | 0.1195 > 0.1192，不采用 | `runs/source_adaptive.json` |

**负结果告诉我们的**：10 px 契约（≈4 输入 px）下，全帧 1/8 特征图直接回归亚像素不可泛化；
ROI 尺度可学但检出不足；契约分数线由**误检/漏检数量**决定，定位精度不是瓶颈。

---

## 7. 复核方式（全部 CPU，约 1 分钟）

```bash
cd /root/paddlejob/workspace/env_run/output/penghaotian/sport_project/FlowHMR_Shuttle_worktree
make verify                                                    # = bash scripts/verify.sh，应 all_ok: true
python -m shuttle_tracks.sweep --rows runs/rows                # 选参(验证) + 留出(测试)
# 重建行缓存（需要 GPU）：
grep -n "" Makefile | sed -n 1,40p                             # rows / rows-released / rows-muon 目标
```

审核重点抽查（按投入产出排序）：
1. `runs/verify_all.json`：`released.baseline_*` 必须逐位等于 §3 的两个归档值；
2. `runs/accept_release.json` 的 `sources_test`：所有源 delta ≤ 0.005；
3. `runs/track_cross2.log` 或重跑 sweep：确认 `min_len=6/gate=48/fill=0/max_gap=2` 只在验证集上选出；
4. AUDIT §16 与 §24 强调的两处**自我推翻**（单批过拟合 ≠ 泛化；尺度错误导致假结论）；
5. 质疑"超过 13.07%"时直接看 §3.1：成绩来自轨迹层，不是 v1 网络。

---

## 8. 近期改动记录（2026-12-01）

- `shuttle_traj/model.py`：去掉 `_last_localization` / `_last_loc_logits` 旁路属性；改为
  `forward(..., return_aux=True) -> (velocity, {"loc","loc_logits"})`，`forward` 无副作用。
  `scripts/train_flow.py`、`scripts/overfit_check.py` 已同步。GPU6 真实数据 150 步过拟合检查通过。
- 新增 `pyproject.toml`（只打包 `shuttle_tracks`，`SHUTTLE_PROTOCOL_DIR` 指定协议目录）、`Makefile`。
- 远端从 `flowhmr/flowhmr` 改为用户 fork（`origin`），原上游保留为 `upstream`；3 个提交已推送。
- 删除的检查点（`runs/shuttle_flow_v3/v4` 下 `.pt`，约 2.1 GB → 33 MB）：**可由配置重训**；
  代价是 `final_test_lock.json` 的 sha256 无法就地校验。

---

## 9. 合规状态

- `../sport360_tracknetv5`：tracked 改动 0，无 `__pycache__`；
- `../sport360_tracknetv5_dinov3`：`git status` 0 行，`__pycache__` 0 个（本轮结束时复核）；
- 本 worktree：`git status` 干净，与 `origin/shuttle-trajectory@5f8bfbd` 一致；
- GPU6：空闲。

---

## 10. 给 ducc 接手者的第一件事

1. 读 §0、§4、§5；确认 §5.4 的两个决策（热图修正已定，编码器冻结与否）。
2. 做 §5.3 **第 0 步**（冻结检测器拆成特征提取器 + 逐位验收），单独提交。
3. 之后按 §5.3 门槛推进，**每一步只加能过门槛的预算**。
4. 如果 v2 也在第 2 步止步，把它作为负结果写回 §6，并诚实汇报：
   在 10 px 契约下，生成式整段轨迹这条路尚未被证明可行。
