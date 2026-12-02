# 交接文档 · FlowHMR_Shuttle_worktree（v2）

> **给接手者（在 ducc 上继续）。** 本文件是**唯一入口**，v2 于 2026-12-01 12:50 重写，
> **完全替换**了旧版交接文档。旧版沿用的结论已逐条核对后并入本文；不准确处已更正。
>
> 一句话现状：**v2 生成器（`shuttle_gen`：冻结检测器候选 token + FlowHMR MM-DiT 噪声→轨迹
> + 指针式热图峰解码 + 8 样本投票）已锁定测试集并只评一次：总分 11.39%，优于轨迹层 11.92% 与
> 检测器 13.07%；三源中 tracknetv2（6.26%）/professional（11.48%）胜出，field（16.43% vs
> 轨迹层 15.89%）小负。基线（规则轨迹层 13.07%→11.92%）仍有效。测试集已开启，不得再刷。
> 当前主线：v3 = 检测器颈部微调 + 可见性显式分类。详见 §11、§12。**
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
| ① | **达成**（v2，2026-12-02 锁定测试） | 测试总分 **11.39%**，见 §12 |
| ② | **达成** | 直接 import dinov3 的 `protocol.py`；基线复现逐位一致 |
| ③ | **达成**（v1） | 冒烟/过拟合/6 轮训练/锁定测试都跑过；结果是否定的 |
| ④ | **达成** | 生成器 11.39% < 轨迹层 11.92% < 检测器 13.07%（v1 网络为 200%，见 §4） |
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

> **2026-12-01 晚更新：第 0–2 步已完成，第 3 步进行中，先读 §11。** 以下为原始清单。

1. 读 §0、§4、§5；确认 §5.4 的两个决策（热图修正已定，编码器冻结与否）。
2. 做 §5.3 **第 0 步**（冻结检测器拆成特征提取器 + 逐位验收），单独提交。
3. 之后按 §5.3 门槛推进，**每一步只加能过门槛的预算**。
4. 如果 v2 也在第 2 步止步，把它作为负结果写回 §6，并诚实汇报：
   在 10 px 契约下，生成式整段轨迹这条路尚未被证明可行。

---

## 11. v2 实现与结果（`shuttle_gen`，2026-12-01）

### 11.1 对 §5 设计的更正（核实过的事实）

- 检测器 `dec` 是**全分辨率** `[64, 288, 512]`（不是 96×128）；`R_STRHead` 的 3 个输出通道是
  前/中/后三帧的 sigmoid 热图（不是"2 球 + 背景"）。
- 契约容差 10 **原图** px：1280×720 源（base_val/new_probe）≈ 4 输入 px，
  **1920×1080 源（old_probe/r6_val，即 field）只有 2.67 输入 px**。
- 设计改动：上下文不用 288 个网格 token，而用**融合热图的 top-8 峰**（7×7 NMS，heat≥0.02，
  亚像素 x/y + heat + 该点 64 维 dec 特征）。hard_val 上 4 px 内候选召回 97.7%（契约点 93.2%）。
  ±8 px soft-argmax 修正被"指针选峰"取代（峰与契约质心精度相同：中位 0.37–0.68 px）。

### 11.2 代码（全部已提交）

| 路径 | 内容 |
|---|---|
| `shuttle_traj/detector.py` + `scripts/check_detector_split.py` | 第 0 步：`FrozenDetector`，CPU fp32 / GPU bf16 契约**逐位相等**，hard_val 行与归档一致 |
| `shuttle_gen/candidates.py` + `scripts/extract_candidates.py` | 候选 token 缓存 `runs/cands/<split>.{json,npy}`；契约点与 `runs/rows` 逐位一致（全部 11 个划分） |
| `shuttle_gen/data.py` | 整段窗口（64 帧）、K 槽目标、候选丢弃/heat 抖动、`partial` 帧标记 |
| `shuttle_gen/model.py` | `ShuttleMMDiT`：FlowHMR `MMDoubleStreamBlock`×6 + `MMSingleStreamBlock`×2（dim 256，17M）；运动流 T×K、上下文流 T×N；掩码 运动↔运动全窗 / 运动↔上下文 ±3 帧 / 上下文↔上下文 ±1 帧；RoPE 置零改用正弦帧嵌入；rectified flow，x1 预测，logit-normal(-0.8,0.8)，Euler 10 步。**指针头**：每个生成槽对本帧候选 + none 打分 |
| `shuttle_gen/evaluate.py` | 解码 raw / snap / ptr；`generate_votes`：多噪声样本指针投票 |
| `scripts/train_gen.py` | `--pointer --partial-mask --slots --ptr-w`；只在验证集选模，每次评估存 `step*.pt` |
| `scripts/sweep_gen_decode.py` `scripts/sweep_gen_votes.py` | 仅验证集的解码参数扫描 |

### 11.3 门槛与验证集数字（选模分 = 三源 FDR+miss 均值；测试集当时未打开，结果见 §12）

| 实验 | 选模分 | tracknetv2 (fdr, miss) | professional | field |
|---|---|---|---|---|
| 检测器基线 | 0.1545 | (0.045, 0.057) | (0.064, 0.077) | (0.130, 0.092) |
| 规则轨迹层 | **0.1393** | (0.026, 0.065) | (0.042, 0.087) | (0.094, 0.103) |
| 门槛一：固定 batch 过拟合 | recall 0.9994 / 误报 0.0006 | | | |
| 门槛二：base_train 6k 步，raw / snap4 | 0.2415 / 0.2159 | | | |
| gen_v1（+hard_train 30k，snap4） | 0.1684 | (0.027, 0.072) | (0.035, 0.097) | (0.114, 0.159) |
| gen_v1_ptr（指针，单样本） | 0.1523 | (0.026, 0.074) | (0.033, 0.091) | (0.081, 0.152) |
| gen_v2_pm（+partial 掩码，单样本） | 0.1470 | (0.029, 0.066) | (0.039, 0.080) | (0.085, 0.142) |
| **gen_v2_pm step10500，8 样本投票 ≥0.5** | **0.1417** | (0.021, 0.071) | (0.031, 0.087) | (0.073, 0.142) |
| 同上 + 投票峰映射到 4 px 内契约质心 | 0.1409 | (0.020, 0.072) | (0.031, 0.089) | (0.070, 0.141) |

### 11.4 诊断结论（决定下一步的依据）

- 原始回归坐标偏 5–13 px → snap 半径越大越好 → 改为**指针选峰**，一步从 0.17 降到 0.15。
- 生成器 FDR 在三源上**全面低于轨迹层**；差距全在 **miss**，尤其 field（0.142 vs 0.103）。
- 丢失的球：正确峰存在（候选覆盖 95–96%），但生成器不投票。base_val 主要是"判为无球"，
  r6_val 主要是"跟了另一个物体/另一颗球"（2 球帧占 42%）。**← 已更正，见 §11.6：42% 不成立，
  r6_val 漏检的最大类仍是"判为无球"。**
- partial 帧（可能有未标注的真球）上原先把第二槽监督成"不存在"——已加 `--partial-mask`，有效。
- **无效**（勿重复）：可见性阈值（输出近二值）、更多采样步（25 步更差）、K=3（≈K=2）、
  7 个 checkpoint 投票集成（0.1416）、投票+heat 联合阈值（0.1416）、高 heat 峰并集（FDR 翻倍，miss 不变）。

### 11.5 进行中 / 下一步

- 运行中：`runs/gen_v3_big`（dim 384，8 双流块，96 帧窗口）与 `runs/gen_v3_ptrw`（指针权重 1.0，丢弃 0.05）。
  评估：`python scripts/sweep_gen_votes.py --ckpt runs/<run>/step<N>.pt --thr 0.375,0.5,0.625`。
- 选定后（只看验证集）锁定 checkpoint + 解码参数，`--splits base_test,professional_test,hard_val,r6_test --save`
  生成测试投票，**只评一次**，要求三源都不比检测器差。
- 第 4 步消融已有素材：raw vs snap vs ptr（上表）、K=2 vs 3；K=1 与"冻结 vs 微调"未做。

### 11.6 复核更正（2026-12-02，针对外部评审的 8 个问题；数字均可由所列文件/命令复现）

新增实验：`runs/gen_v4_mix*`——训练时每个窗口随机取一套候选（发布权重 / adamw10 cycle1 / cycle2，
`--extra-cands`）。动机：发布检测器在训练集上 fdr/miss 1.4%/1.7%，base_val 4.5%/5.7%，生成器原先只见过
"背熟了的"干净候选。gen_v4_mix step13500 8 票 thr0.5 = **0.1350**（0.022,0.064)(0.032,0.080)(0.069,0.138)。

1. **"r6_val 2 球帧占 42%"不成立。** 实测（`runs/cands/r6_val.json`）：2 球帧占全部帧 4.7%、占有标注帧
   8.0%、占球数 14.7%；漏检发生在 2 球帧的占 31%（v2_pm）/34%（v4_mix）。r6_val 漏检分解（v2_pm s10500）：
   本帧一个点都没出 49%、出了错点 23%、只命中另一颗球 29%。所以"跟错另一颗球/物体"不是主因，
   主因仍是**沉默**；"只跟住两颗中的一颗"是 field 特有的第二来源。old_probe 沉默占 83–85%。
2. **窗口长度。** FlowHMR 预训练 `max_len: 360`（30 fps = 12 s），GRPO 180（6 s）。我们的数据：
   val/test 的 field 片段固定 148/298 帧，base_val 中位 370，hard_train 中位 298、p90 338；即 **300–360 帧
   窗口已覆盖绝大多数片段整段**。之前不用是因为掩码是稠密 bool（L=T×(K+N)=360×10=3600 token），且
   v3 的 96 帧没有比 64 帧更好——但那是在没解决候选分布问题时测的，结论不能外推。**改为下一步实验**（见 7）。
3. **运动↔运动注意力。** FlowHMR `narrowband_v2m` 的运动↔运动**是分带的**：`narrowband_length 2.0×30 = ±60 帧`
   （`flowhmr/network/hymotion_mmdit_for_v2m.py:546-552`），运动↔视频 ±3 帧。我们写的"运动↔运动全窗"在
   64 帧时与 ±60 等价，96 帧起就偏离了 FlowHMR。上长窗口前先改成 ±60 分带，评审意见正确。
4. **30k 步无依据。** gen_v1 的 30000 步 / 每 3000 步评一次（不是 1500）是首次正式训练时的拍定值，
   `train_gen.py` 默认 20000 同样是拍的；6000 步是 gen_v3_big 在验证集上投票最好的点（事后选择）。
   跨 run 的 step **不可直接比**（batch 24/32、窗口 64/96），应比"窗口数×帧数"：gen_v2_pm/v4_mix
   15000×32×64 = 30.7M 帧次，gen_v3_big 12000×24×96 = 27.6M，gen_v1 30000×32×64 = 61M。
   gen_v4_mix_30k（同配置跑 30k）在 12k 后停在 0.142–0.144（单样本），**加步数无收益**，瓶颈在数据多样性。
5. **"轨迹层增量算力≈0"** 只在"检测器已训好、逐帧推理已做"的前提下成立；生成器同样共用这两部分。
   看板 `runs/dashboard_results.json` 的算力文字已改为显式写出共用部分。
6. **轨迹层接在生成器后**（`runs/gen_v4_mix_track_layer_val.json`，仅验证集）：沿用检测器的
   SETTING 不重调时 0.1350→0.1363（thr0.5）/0.1355（thr0.375），无增益；在验证集上重选 189×3 组设置后
   最好 0.1327（thr0.375, min_len 3, gate 48, max_gap 2），-0.0023 小于自助法 SE≈0.007 且带选模乐观偏差。
   解释：轨迹层对检测器带来 -0.0152，对生成器只剩 -0.0023——整段生成已经吸收了时间连续性。
   逐帧独立投票的问题属实（同一样本内的轨迹一致性被拆散），正确的做法是**按样本整条轨迹投票/选择**
   而不是再叠规则层；列为待做。
7. **K=1 不能作为"K=1 不行"的证据。** base_val / new_probe / hard_val 没有 2 球帧，K=1 在这三处
   结构上不吃亏；field 的球有 3%（old_probe）/14.7%（r6_val）落在 2 球帧，是 K=1 的结构性下限。
   gen_v2_pm_k1 单样本 ptr 最好 0.1567（vs K=2 0.1470），报告时须同时给出逐源数字并说明结构上限，
   只能说明"K=1 在 field 上有结构损失"，不能说明槽位机制本身。
8. **选模次数与锁测。** 至今对验证集打分约 300+ 次（训练内 282 次 = 94 次评估×3 解码模式，另有 ~30 组投票扫描、
   轨迹层 567 组设置）。§11.3 那串 0.1684/0.1523/0.1470/0.1417/0.1409 是逐步改方法时的记录，不是候选池；
   选定标准 = 验证集选模分最低，但**两个最近邻方案之差（0.1350 vs 0.1337 集成、vs 0.1327 加层）都在噪声内**，
   按"同分取更简单"选 gen_v4_mix step13500 + 8 票 thr0.5，不加层、不集成。
   clip 级自助法（1000 次，`gen − 轨迹层`）：均值 -0.0046，95% CI [-0.0123, +0.0030]，P(更好)=0.89；
   `gen − 检测器`：-0.0199，CI [-0.0304, -0.0110]。
   锁测已写成可执行流程 `scripts/lock_test_gen.py`（仿 dinov3 `evaluate.py`：独占创建 `<run>/evaluation/`、
   先写含 sha256/全部解码参数/验证评估次数的 `final_test_lock.json` 再推理测试、复核 sha、输出 dinov3 schema 的
   `comparison.json` 供看板显示总分，并附检测器与轨迹层在同测试集的逐源对比）。评分路径已用检测器行复核：
   选模分逐位等于 0.15447721269931786。**尚未执行**（打开测试集需用户确认）。

### 11.7（历史）下一步实验结果（2026-12-02，仅验证集，对照 0.1350，差 <0.007 视为无差别）

| 实验 | 选模分 | tracknetv2 | professional | field | 结论 |
|---|---|---|---|---|---|
| (b) `gen_v5_w300`：300 帧窗口 + 运动↔运动 ±60 分带，batch 8，12k 步，c1+c2 | 0.1394（s10500, 8 票 thr0.5） | — | — | miss 0.149 | **不优于** 64 帧；field 漏检变多 |
| (c) 整条轨迹支持度（`track_votes`/`combine_rows`，`scripts/sweep_gen_tracks.py`，45 组） | 最好 0.1350 = seg_thr 1.1（即关掉轨迹支持） | | | | 启用时 miss 降 ~0.01，但 FDR 升 ~0.015–0.02，最好 0.1428 → **无增益** |

| (a) `gen_v4_mix6`：6 套候选源（发布 + adamw10 c1/c2/c3 + muon10 c1/c2），其余同 gen_v4_mix | 8 票 thr0.5：s13500 0.1337 / **s15000 0.1334** | (0.017, 0.062) | (0.030, 0.082) | (0.067, 0.141) | 与 0.1350 差 0.0016 → **无差别**。但**单样本** ptr 0.1424→**0.1361**：投票收益被吸收进单样本，推理可省 8 倍 |
| 解码门控（`scripts/sweep_gen_gate.py`，gen_v4_mix s13500：vis 门开/关 × p(none) 0.3–0.7 × thr） | 0.1348–0.1387，默认即最优 | | | | **沉默漏检解码救不回**，只能沿 FDR/miss 前沿平移 |

日志：`runs/votes/tracks_v4_mix.log`、`runs/votes/gate_v4_mix.log`、`runs/votes/mix6_s1*.log`、`runs/gen_v5_w300/log.jsonl`。

结论：候选多样性（3→6 源）、长窗口、轨迹级投票、解码门控四项在验证集上都没有把 8 票选模分推出 ±0.007 噪声带；
当前平台 ≈0.133–0.135。剩余差距集中在 field miss（0.14 vs 轨迹层 0.103），且是模型判"无球"而非解码问题。
锁测候选：gen_v4_mix step13500（已记录选择）或 gen_v4_mix6 step15000（同分，单样本更强）——**打开测试集需用户确认**。

下一步顺序：(a) 6 套候选源（+adamw10 cycle3、muon cycle1/2，提取中）；(b) 运动↔运动改 ±60 分带后上
300 帧窗口；(c) 按样本整条轨迹选择替代逐帧投票；(d) 每项只看验证集、与当前 0.1350 比，差距小于 0.007 视为无差别。

---

## 12. v2 锁定测试结果（2026-12-02，**测试集已开启，不得再刷**）

锁测对象：`runs/gen_v4_mix6/step15000.pt`（6 套候选源，64 帧，dim 256，指针头）+ 8 样本投票 thr 0.5，
无规则轨迹层。锁定文件 `runs/gen_v4_mix6/evaluation/final_test_lock.json`（sha256 + 全部解码参数 +
此前验证评估次数 300 + git commit `6f37b78`），**先写锁再推理**；`selection.json` 记录验证复算
0.13338（与记录一致）；`comparison.json` 为 dinov3 schema 的三源逐条结果。

| 方案 | 测试总分 | tracknetv2 | professional | field |
|---|---|---|---|---|
| 检测器（dinov3_round6_ep6） | 13.07% | 7.18% | 14.22% | 17.79% |
| 检测器 + 规则轨迹层 | 11.92% | 6.46% | 13.41% | **15.89%** |
| **生成器（锁定）** | **11.39%** | **6.26%** | **11.48%** | 16.43% |

逐划分：base_test FDR 1.01% / miss 5.25%（12,598 帧仅 93 个假点）；professional_test 3.89% / 7.59%；
hard_val 5.74% / 10.47%；r6_test 6.82% / 9.69%。

结论：**误报是生成器的强项**（1.01% vs 轨迹层 2.6% 量级），漏检是短板，field 上比轨迹层差 0.54 个百分点。
验证集上两者打平（0.1334 vs 0.1393，CI 含 0）而测试集小胜 0.53 个百分点，差距≈自助法 SE。

回归命令：`python -m pytest` 不适用；复核入口为 `make verify`（轨迹层与基线）与
`runs/gen_v4_mix6/evaluation/comparison.json`（生成器）。重跑锁测会被独占目录拒绝——这是设计行为。

---

## 13. v3 方向（进行中）

| 项 | 理由 | 状态 |
|---|---|---|
| 可见性显式分类（focal loss 替代回归维度） | field 漏检主因是"判无球"，是分类而非回归问题 | 进行中 |
| 检测器颈部微调（冻结 vs 微调 conv，避开 BN） | 验证"天花板是否是检测器召回" | 待做 |
| 单样本压到 8 票水平 | 单样本 0.1361 已接近 8 票 0.1334，可省 8 倍推理 | 待做 |

约束：测试集已开启。v3 的一切选择**只在验证集**做；若要给出 v3 的测试分数，必须另写新的锁文件
并在 `comparison.json` 中标注为新一轮，v2 的 11.39% 保持不变、不被覆盖。
