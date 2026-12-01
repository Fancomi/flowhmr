# 交接文档 · FlowHMR_Shuttle_worktree

> 面向接手审核者（Opus）。本文件是**唯一入口**：原始目标、实现状态、已验证数字、负结果、
> 已知矛盾与本次清理、待办与卡点、可复核方式。
> 历史细节见 [`AUDIT_ROLLBACK_20261130.md`](AUDIT_ROLLBACK_20261130.md)（24 节逐轮记录，含每次自我更正）；
> 结果表见 [`DELIVERY.md`](DELIVERY.md)；项目说明见 [`PROJECT.md`](PROJECT.md)。
> 最后更新：2026-12-01 11:45（完成 §8 三项低风险待办 + 复核）。

---

## 1. 原始目标（逐条，照抄）

> 接手 FlowHMR 羽毛球整段轨迹项目：
> ① 以 FlowHMR 一阶段（流匹配）为参考，在独立 worktree（`FlowHMR_Shuttle_worktree`）中实现
>   "**整段羽毛球视频 → 多轨迹 (x,y,visibility)**"网络；
> ② 复用 `dinov3-convnext-encoder` 分支的**数据清单 / 帧缓存 / `ball_level_v2` 评测口径**；
> ③ 在 **GPU6** 上完成**冒烟、过拟合验证、正式训练与选模评测**；
> ④ 与 **13.07%** 的现有基线对比；
> ⑤ **不修改** `sport360_tracknetv5` 及其 `dinov3` worktree 的既有文件。

在此之前还有一个前置任务（已完成）：审计会话 `session-f8e4dc7e`（网关故障导致输出退化）
是否损坏了源代码仓，若有则回退。

---

## 2. 前置任务：审计与回退（已完成）

| 结论 | 证据 |
|---|---|
| `sport360_tracknetv5` **未被**该会话修改 | 无 tracked 改动、无 11-29 之后 mtime 的文件、reflog 无新操作、39 次工具调用对本仓全是只读 |
| `dinov3` worktree 也未被该会话修改 | 会话期间只有 `cat`/`read`；其文件 mtime 早于会话开始 |
| 该会话的"乱码"实质 | 模型把工具调用以原始文本输出（`<tool_call>{"id":"call_7",...}`）、伪造 id、多次 `503 POOL_EXHAUSTED`，请求被路由到退化后端 |
| 唯一半成品已回退 | `flowhmr_shuttle/`（3 文件、未跟踪、包不可导入）已 `rm -rf`；更早的 `FlowHMR_Shuttle/` 会话自己删过 |

详见 `AUDIT_ROLLBACK_20261130.md` 第 1–5 节。

---

## 3. 目录结构（哪些是上游、哪些是本次新增）

worktree 由 `git worktree add ../FlowHMR_Shuttle_worktree -b shuttle-trajectory` 从 FlowHMR 检出，
分支 `shuttle-trajectory` 基于 `269e76c`。

| 路径 | 归属 | 说明 |
|---|---|---|
| `flowhmr/`, `configs/{base,accelerate,grpo,shuttle}`, `docs/`, `tools/`, `tests/`, `third_party/`, `assets/`, `app.py`, `train_v2m.py`, `run_v2m_demo_generation.py`, `README.md` | **上游 FlowHMR，未改动** | `README.md` 本轮已从 git 恢复（此前被我覆盖，见 §7） |
| `shuttle_traj/` | 本项目 | 改造后的网络：`encoder.py`（DINOv3 ConvNeXt-tiny，逐算子与 dinov3 分支一致）、`data.py`（整段窗口 + 轨迹槽）、`flow.py`（rectified flow + 损失）、`model.py`（双流 MMDiT + 定位头）、`sampler.py`（CentreOnceEpoch）、`evaluate.py`（契约评测） |
| `shuttle_tracks/` | 本项目（**交付物**） | 可安装的整段轨迹层：`layer.py`（关联/筛除）、`scoring.py`（共享计分）、`sweep.py`（选参 + 留出验证） |
| `scripts/` | 本项目 | 入口脚本（见 §6）；`scripts/experiments/` 是已归档的负结果探针 |
| `configs/shuttle_flow_round6_v1.json` | 本项目 | 主训练配置；`configs/experiments/` 是历史变体 |
| `runs/` | 生成物 | 行缓存（`rows/`, `rows_muon/`，各 14 MB）+ 验收/实验 JSON + 训练记录（日志与 `comparison.json`，检查点已删，见 §7） |
| `PROJECT.md` / `DELIVERY.md` / `AUDIT_ROLLBACK_20261130.md` / 本文件 | 本项目文档 | |

---

## 4. 实现状态（按目标逐条）

| # | 目标 | 状态 | 关键证据 |
|---|---|---|---|
| ① | 实现"整段视频 → 多轨迹 (x,y,visibility)"网络 | **部分达成**：网络实现、训练、选模全部完成；但**网络自身**在契约下 tp=0（无命中） | `shuttle_traj/`；`runs/shuttle_flow_v4/comparison.json`（选模分/总分均 2.0） |
| ② | 复用 dinov3 清单/帧缓存/`ball_level_v2` | **达成** | 直接 import 其 `protocol.py`；发布权重复现归档 **0.1545 / 0.1307**（逐位一致，`runs/verify_all.json` 的 `archive_match: true`） |
| ③ | GPU6 冒烟 / 过拟合验证 / 正式训练 / 选模评测 | **达成** | 冒烟+门禁+早停：`scripts/train_flow.py`、`scripts/overfit_check.py`；正式训练 6 轮 + 锁定测试：`runs/shuttle_flow_v4/final_test_lock.json`、`comparison.json` |
| ④ | 与 13.07% 对比 | **达成并超过**（但见下"矛盾"说明） | 轨迹层：发布权重 **13.07% → 11.92%**、Muon **15.90% → 14.25%**，`runs/accept_release.json`、`runs/accept_muon.json` |
| ⑤ | 不修改上游两仓 | **达成** | `runs/verify_all.json` 的 `dinov3_untouched: true`；本 worktree 的 tracked 文件本轮已恢复干净 |

### 4.1 必须说清楚的一处矛盾（审核重点）

**"超过 13.07%" 的成绩不是由本项目的神经网络产出的**：x/y 来自仓库已验证的检测器
（发布权重 / Muon 权重），本项目的贡献是**整段多轨迹层**（把逐帧点关联成轨迹、剔除短假轨迹）。
即：目标 ④ 的"对比"达成了，目标 ① 的"网络自身产出分数"没有。

这不是措辞问题，是事实分层：
- 检测器 → 逐帧点（10 px 内命中率已达标）；
- 轨迹层 → **11.92%**（提高 1.15 个百分点，三源误检同降）；
- 本项目的 flow 网络 → 逐帧点 tp=0（6 组实验，见 §5）。

审核时若只看到 "13.07% → 11.92%" 就判定目标 ① 完成，是误判。

---

## 5. 负结果清单（这些方向已试过，附定量依据，勿重复投入）

| # | 尝试 | 结果 | 证据 |
|---|---|---|---|
| 1 | flow 网络 6 轮正式训练 + 锁定选模（冻结编码器、stride-1 颈部） | 选模分 2.0、总分 2.0（tp=0） | `runs/shuttle_flow_v4/comparison.json` |
| 2 | 独立定位头学习率（真实训练集，7 个检查点） | 损失到平台，tp 始终 0 | AUDIT §17 |
| 3 | 全分辨率颈部 + 解冻编码器 + 早停 | 第 1 轮 tp=0，20 分钟自动停 | AUDIT §19 |
| 4 | 基线规模 trunk（70.5M 参数，0.13 s/窗口） | 第 1 轮 tp=0（损失 3.81→2.04） | AUDIT §22 |
| 5 | 复用发布检测器**已训练**的编码器 + 小头（1/8、1/4，冻结/解冻） | 全 0；1/8 时 max logit 为负（形不成峰） | AUDIT §20 |
| 6 | 坐标可学性探针（冻结编码器，8 窗口） | 能记住训练窗（34→17 px），**一学就过拟合**（验证 24→47 px） | AUDIT §22 |
| 7 | ROI 裁剪（48 px→288×512）定位 | **可学**：留出 0.6 px（PASS） | `runs/roi_probe.json` |
| 8 | ROI 精修实际价值 | **无增益**：契约容差 4 输入 px，检测器已 1.18 px，精修后 1.27 px | `runs/roi_refine.json`（AUDIT §24） |
| 9 | 网格 ROI 检出上限（oracle 中心） | **漏检 40–66%**，不可行 | `runs/grid_roi_bound.json` |
| 10 | 按数据源自适应门限 | 测试 0.1195 > 全局 0.1192，**不采用** | `runs/source_adaptive.json` |

**根因判断**：10 px 契约（≈4 输入 px）下，全帧 1/8 特征图回归亚像素位置不可泛化；
ROI 尺度可学但检出不足；契约分数线由**误检/漏检数量**决定，定位精度不是瓶颈。

---

## 6. 交付物与复现（全部无需 GPU，除解码缓存那一步）

```bash
bash scripts/verify.sh                      # 9 项单测 + 全项复核（推荐先跑这个）
python -m shuttle_tracks.sweep --rows runs/rows         # 选参(验证集) + 留出(测试集)
python scripts/accept_track_layer.py --out runs/accept_release.json
# 需要重建行缓存时（GPU）：
python scripts/track_postprocess.py --test --rows-dir runs/rows        # 发布权重
python scripts/track_postprocess.py --test --rows-dir runs/rows_muon \
    --weights runs/dinov3_r6_muon10_001/mixed/best.pt --score          # Muon 基线
```

当前复核输出（`runs/verify_all.json`）：

```
released: baseline 选模分 0.1545 总分 0.1307 -> 轨迹层 0.1393 / 0.1192 | 变差的数据源 无
muon:     baseline 选模分 0.1954 总分 0.1590 -> 轨迹层 0.1674 / 0.1425 | 变差的数据源 无
archive_match / package_matches_script / dinov3_untouched 全 true，all_ok: true
```

---

## 7. 本次清理与修复（"重审结论、修复错误、删除冗余"落到代码上的部分）

### 7.1 修复的真实错误

| 问题 | 后果 | 修复 |
|---|---|---|
| 我覆盖了上游 `README.md`（FlowHMR 的 README，受 git 管理） | worktree 里 tracked 文件被改，审核者看不到上游原文 | `git checkout -- README.md`；我的文档改名 `PROJECT.md` |
| `shuttle_traj/evaluate.py` 注释称点坐标是 "original px" | 我据此写出过"中心到真值 175 px"的假结论，浪费两轮实验 | 注释与实现统一为 `protocol.INPUT_HW`(288×512) 空间，并写明原图分辨率只在 `rows["size"]` |
| `contract_rows` 注释称"按可见性排序"，实际按 (y,x) 排序 | 注释与代码矛盾 | 改为如实描述，并说明匹配与顺序无关 |
| 轨迹关联/计分在 3 个脚本里各写一份（`track_postprocess`、`track_cross_check`、`accept_track_layer`） | 三份实现漂移风险；此前已因份数不同出过尺度 bug | 统一到 `shuttle_tracks/layer.py` + `shuttle_tracks/scoring.py`，其余脚本只调用 |
| `configs/shuttle_flow_round6_v1.json` 的 `protocol` 文本写着 "32-frame windows"、"stride-16" | 与实际 `length=16`、stride-1 颈部不符 | 文本改成实际配置，并加 `notes`（epoch 定义、`loc_lr` 无效、编码器冻结） |
| `python -m shuttle_tracks.sweep` 在缓存缺失时抛栈 | 使用者误以为"跑完了" | 返回 `{"status":"caches-missing",...}` + 退出码 2 |
| 一次性 heredoc 脚本会在 dinov3 worktree 写 `__pycache__` | 违反"不修改上游"的硬约束（`verify_all` 变红） | `scripts/verify.sh` 导出 `PYTHONDONTWRITEBYTECODE=1`，进程级禁写；残留已清 |

### 7.2 删除的冗余（可复现内容，已确认无证据丢失）

| 删除项 | 大小 | 理由 |
|---|---|---|
| `runs/shuttle_flow_v4/_passes/*.pt`、`best.pt`、`runs/shuttle_flow_v3/best.pt` | ~2.1 GB → 33 MB | 检查点可由配置重训；结论留在 `comparison.json` / `final_test_lock.json` / `events.jsonl`。**注意**：`final_test_lock.json` 里的 sha256 已无法就地校验（文件已删），这是本次清理的唯一代价，已在 DELIVERY 记录 |
| `scripts/track_cross_check.py` | — | 与 `shuttle_tracks.sweep` / `accept_track_layer` 重复 |
| `scripts/test_track_layer.py` + `test_shuttle_tracks.py` | — | 两份重叠测试，合并为 `scripts/test_trajectory_layer.py`（9 项） |
| `scripts/{hybrid_gate,localizer_lr_probe,grid_roi_bound,roi_localization_probe,roi_refine_coverage,source_adaptive_gate,train_visibility_head}.py` | — | 一次性负结果探针，移至 `scripts/experiments/` 归档（保留可复跑性） |
| `configs/{shuttle_flow_v5,shuttle_flow_v6,shuttle_probe_half_0,shuttle_probe_half_1}.json` | — | 历史变体，移至 `configs/experiments/` |
| `scripts/__pycache__`, `shuttle_traj/__pycache__`, `shuttle_tracks/__pycache__` | — | 可再生 |

### 7.3 残留的（**未修**）设计问题，明确交接

1. ~~`_last_localization` 旁路属性~~ —— **已于 2026-12-01 修复**，见 §8 低风险待办。
2. `shuttle_traj/evaluate.py` 用 `model.deterministic` 属性决定是否传 `steps=None`。这是为归档的
   `VisibilityNet` 留的兼容；正解是统一 `predict(frames)` 接口。**未改**，同上。
3. `train_flow.py` 的 `loc_lr` 参数组已被证明无效（AUDIT §17），但代码与配置保留。保留是为了
   可复跑那次否定实验，配置里已注明"无效"。
4. "epoch/cycle" 在本项目与 dinov3 分支含义不同（本项目 1 cycle = 17,230 窗口；基线 1 epoch =
   17,052 步 × 8×2 三帧窗口 ≈ 818k 帧实例）。已在配置 `notes` 与本文 §4 标注，**不可直接比较**。

---

## 8. 待办与卡点

### 卡点（需要决策，非技术问题）

**目标 ① 的"网络自身产出分数"未达成**，且已用 6 组实验（§5 #1–#6）确认为**训练量级 + 读数尺度**
问题，不是仍有一两个 bug 未修。要翻转需同时满足：

1. **换读数尺度**：ROI 裁剪（已证明可学到 0.6 px）或全分辨率热图（基线做法）；
2. **给足预算**：基线同级 ≈ 27.7 h 单卡训练 + ≈ 10 h 评测（本 worktree 的 6 轮仅用 ≈ 2.5 h，
   有效训练量约为基线的 1/96）。

在未获预算/范围授权前继续投入，预期只会重复 tp=0。

### 若获授权，推荐路线（按证据排序）

1. **ROI 精化 + 轨迹层**：全帧先验（检测器或流模型粗定位）→ ROI 局部器 → 亚像素 (x,y) →
   轨迹层。风险：ROI 精修对**当前**评分无增益（§5 #8），只有配合"粗定位自身不准"的场景才有价值。
2. **轨迹层继续做决策层改进**：目前只剩"跨镜头轨迹一致性 / 按视频自适应门限"未试
   （按源自适应已否，§5 #10）。
3. **不推荐**：继续调 flow 网络的损失/学习率/分辨率——四类都试过。

### 低风险待办（不需要预算）— 2026-12-01 11:40 已全部完成

- [x] `_last_localization` 旁路 → `forward(..., return_aux=True)` 返回 `(velocity, {"loc", "loc_logits"})`，
      `forward` 不再写模块属性（默认仍只返回 velocity，`sample()` 不变）。调用方
      `scripts/train_flow.py`、`scripts/overfit_check.py` 已改。回归：同权重同种子下新旧实现的
      velocity / loss / 全部梯度 / `sample()` **逐位相等**（CPU）；GPU6 真实数据 `overfit_check`
      150 步通过（loss 3.34→0.86，loc 96→35 px）；`train_flow.py --passes 1 --windows 64 --no-eval`
      跑通。`runs/shuttle_flow_v*/trainer_source.py` 是归档快照，故意未改。
- [x] `pyproject.toml`（仅打包 `shuttle_tracks`，依赖 numpy，入口 `shuttle-tracks-sweep`）。
      安装后协议目录用 `SHUTTLE_PROTOCOL_DIR` 指定（默认仍为兄弟 worktree 路径）。已在临时 venv
      于 `/tmp` 下安装验证：从 site-packages 运行 sweep 复现 0.11918705237419676。
- [x] `Makefile`：`make verify | rows | rows-released | rows-muon | sweep`；`runs/` 本就在上游
      `.gitignore` 中，行缓存只能由 `make rows`（GPU）重建。

### 本轮复核发现的一处文档不精确

§9-3 只写了 `gate=48`。实际上**每个检测器各自在验证集上选参**：发布权重 `gate=48`，
Muon `gate=32`（`runs/verify_all.json` → `muon.setting`）。`layer.SETTING` 只是发布权重的选择。
不影响任何数字，但审核者不应假设两套基线共用一组参数。

---

## 9. 给审核者的"重点抽查"清单

按投入产出排序，每项都能在几分钟内验证或推翻：

1. `bash scripts/verify.sh` → 应为 `all_ok: true`；若 `dinov3_untouched` 变红，看是否有人写了
   `__pycache__`（`PYTHONDONTWRITEBYTECODE` 是否生效）。
2. 打开 `runs/verify_all.json`：`released.baseline_*` 必须等于归档的 0.15447721269931786 /
   0.13066350792812495（逐位）。不等则说明评测口径被改过。
3. 检查 `shuttle_tracks/layer.py` 的 `SETTING`（发布权重的选择；Muon 另选出 `gate=32`）：`min_len=6, gate=48, fill=0, max_gap=2` 是否
   只在验证集上选出——看 `runs/track_cross2.log` 或重跑 `python -m shuttle_tracks.sweep`。
4. 检查 `runs/accept_release.json` 的 `sources_test`：三源 delta 是否都 ≤ 0.005（判据）。
5. 抽查 `AUDIT_ROLLBACK_20261130.md` §16 与 §24：两处都是**我推翻自己**的记录（单批过拟合 ≠ 泛化；
   尺度错误导致假结论），可据此判断其余结论的可信度。
6. 若要质疑"超过 13.07%"，直接看 §4.1：成绩来自轨迹层，不是 flow 网络。

---

## 10. 合规状态（截至本轮）

- `sport360_tracknetv5`：tracked 改动 **0**；无 `__pycache__`。
- `sport360_tracknetv5_dinov3`：`git status` **0 行**；`__pycache__` **0 个**（`verify_all` 会检查）。
- 本 worktree：tracked 改动 **0**（`README.md` 已恢复；我的文档为未跟踪的 `PROJECT.md` 等）。
- GPU6：已释放（504 MiB 空闲），无遗留进程。
