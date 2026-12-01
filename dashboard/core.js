/* Shared state, formatting and protocol labels. No build step; loaded first.
   Copied from the dinov3 repo's dashboard/core.js and adapted: every run carries the normalized
   fields kind (detector | generator | result), sel, total and compute (scripts/dashboard_server.py). */
const S = {data: null, page: "current", detailRun: null, sort: {key: "started", dir: -1},
  chart: "val_score", axis: "step", lossMode: "interval", smooth: 0.6, zoom: {}, fetched: null,
  lossPick: null,   // null = only the current experiment; a Set of run ids once the user picks
  srcScope: "测试集"};  // history table: per-source columns on the test (default, as dinov3) or validation set
const $ = (id) => document.getElementById(id);
const esc = (v) => String(v ?? "").replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
const pct = (v, d = 2) => isNum(v) ? (100*v).toFixed(d) + "%" : "—";
const pp = (v) => isNum(v) ? (v >= 0 ? "+" : "") + (100*v).toFixed(2) : "—";
const num = (v) => isNum(v) ? v.toLocaleString("en-US") : "—";
const bytes = (v) => !isNum(v) ? "—" : v > 2**30 ? (v/2**30).toFixed(2) + " GiB" : (v/2**20).toFixed(1) + " MiB";
const big = (v) => !isNum(v) ? "—" : v >= 1e9 ? (v/1e9).toFixed(2) + "B" : v >= 1e6 ? (v/1e6).toFixed(2) + "M" : v >= 1e3 ? (v/1e3).toFixed(1) + "k" : String(v);
const COLORS = ["#2f6fb5", "#c2562f", "#058970", "#7b5cb8", "#a7650a", "#0f7f92", "#b43b42"];

// Two core numbers (dinov3 scripts/protocol.py), one colour each on every page:
//   选模分 (validation, picks the epoch)   .k-sel  blue
//   总分   (locked test, compares runs)    .k-total orange
// = mean over the three data sources of (误检 FDR + 漏检 miss); lower is better.
const SOURCES = [["tracknetv2", "TrackNetV2"], ["professional", "Professional_R3"], ["field", "Round3 现场"]];
// Text and split names come from the dinov3 protocol.py via /api/dashboard (data.contract).
const metricText = () => S.data?.contract?.description || "";
const pair = (m) => m && (isNum(m.fdr) || isNum(m.miss)) ? `${pct(m.fdr)} / ${pct(m.miss)}` : "—";
const kSel = (v) => `<b class="k-sel">${pct(v)}</b>`;
const kTotal = (v) => `<b class="k-total">${pct(v)}</b>`;
// ``scope`` is "验证集" or "测试集": the two are different data, so the same source name never
// carries a comparable number unless the scope matches. Always pass it.
const SCOPE_HINT = "验证集与测试集是两套数据，同一数据源在两处的数值不同，不能相互对照";
// Three source cells + the 多球 cell, matching sourceHead() (the dinov3 copy dropped the 多球 cell
// here while sourceHead() kept its header, shifting every later column by one).
const sourceCells = (h, scope) => SOURCES.map(([k]) =>
  `<td class="num" data-scope="${scope}" data-source="${k}">${pair(h?.sources?.[k])}</td>`).join("")
  + `<td class="num muted" data-multi>${pair(h?.multi)}</td>`;
const sourceHead = (scope) => SOURCES.map(([, l]) => `<th class="num">${l}<small>${scope} 误检 / 漏检</small></th>`).join("")
  + `<th class="num">多球<small>参考</small></th>`;
const legend = () => `<p class="legend-k"><span class="k-sel">■ 选模分</span> 验证集，选 epoch · <span class="k-total">■ 总分</span> 测试集，比实验 · 越低越好</p>`;

// Pinned reference line (configs/dashboard.json reference_run): the released detector baseline.
const REF = () => S.data?.reference || null;
// Difference to the reference in percentage points; green = lower (better), red = higher (worse).
function delta(v, refv, what = "参照") {
  if (!isNum(v) || !isNum(refv)) return "";
  const d = v-refv;
  if (Math.abs(d) < 5e-7) return `<small class="delta even">= ${what}</small>`;
  return `<small class="delta ${d < 0 ? "good" : "bad"}" title="相对参照线 ${pct(refv)}">${d < 0 ? "−" : "+"}${(100*Math.abs(d)).toFixed(2)} pp</small>`;
}

const TZ = 8*60;
function time(iso, withDate = true) {
  const t = Date.parse(iso);
  if (!iso || Number.isNaN(t)) return "—";
  const d = new Date(t + TZ*60000), p = (x) => String(x).padStart(2, "0");
  const hm = `${p(d.getUTCHours())}:${p(d.getUTCMinutes())}`;
  return withDate ? `${d.getUTCFullYear()}-${p(d.getUTCMonth()+1)}-${p(d.getUTCDate())} ${hm}` : hm;
}
function ago(sec) {
  if (!isNum(sec)) return "—";
  if (sec < 90) return Math.round(sec) + " 秒前";
  if (sec < 5400) return Math.round(sec/60) + " 分钟前";
  if (sec < 172800) return (sec/3600).toFixed(1) + " 小时前";
  return Math.round(sec/86400) + " 天前";
}
function dur(sec) {
  if (!isNum(sec)) return "—";
  const h = Math.floor(sec/3600), m = Math.round((sec%3600)/60);
  return h ? `${h} 小时 ${m} 分` : `${m} 分`;
}
const since = (iso) => iso ? (Date.now()-Date.parse(iso))/1000 : null;

const runs = () => S.data?.runs || [];
const runById = (id) => runs().find((r) => r.id === id);
const groupOf = (run) => (S.data?.groups || []).find((g) => g.key === run.group);
const testLabel = (split) => S.data?.contract?.split_labels?.[split] || split;
const colorOf = (id) => COLORS[(runs().map((r) => r.id).sort().indexOf(id) + COLORS.length) % COLORS.length];
const isGen = (run) => run?.kind === "generator";
const isDet = (run) => (run?.kind || "detector") === "detector";
// What one "epoch" of the per-evaluation table/curve is for this kind of run.
const unitOf = (run) => isGen(run) ? "次评估" : "个 epoch";

function stateTag(run) {
  const s = run.state || "";
  const cls = s === "完成" ? "ok" : s === "运行中" ? "run" : (s.includes("失败") || s === "中断") ? "bad" : "warn";
  return `<span class="state ${cls}">${esc(s)}${run.stage && run.stage !== s ? ` · ${esc(run.stage)}` : ""}</span>`;
}

// Short name: "第 N 轮 · 方案" without the trailing machine note.
const shortRound = (run) => String(run.round || run.id).replace(/（[^）]*）$/, "");

function archLabel(c) {
  if (c.kind === "generator") return `shuttle_gen 流匹配 · dim ${c.dim} · ${c.n_double}+${c.n_single} 层 · slots ${c.slots}${c.pointer ? ` · pointer（w ${c.ptr_w ?? 1}）` : ""}${c.partial_mask ? " · partial_mask" : ""} · L${c.length}`;
  if (c.kind === "result") return c.detector || c.base_run || "—";
  return c.architecture === "dinov3_sep3" ? "DINOv3 ConvNeXt-tiny 编码器 · 三帧独立 · 无 MDD" : "TrackNetV5 原版";
}
function initLabel(c) {
  if (c.kind === "generator") return "随机初始化";
  if (c.kind === "result") return "—";
  const v = c.initialization || "";
  return v.includes("original_pretrained") ? "整网：original_pretrained.pth" : (v || "—");
}
function lrLabel(c) {
  if (c.kind === "generator") return `lr ${c.lr}；wd ${c.wd ?? "—"}；warmup ${c.warmup ?? "—"}；drop ${c.drop ?? "—"}`;
  if (c.kind === "result") return "—";
  const enc = c.encoder_lr_scale ? `；编码器 ×${c.encoder_lr_scale}` : "";
  const opt = c.optimizer === "muon" ? `Muon ${c.muon_lr} + Adam ${c.lr}` : `AdamW ${c.lr ?? "—"}`;
  return `${opt}${enc}；wd ${c.weight_decay ?? "—"}${c.warmup_steps ? `；warmup ${c.warmup_steps}` : ""}；cosine→${c.min_lr_ratio ?? "—"}×`;
}
// One-line 训练条件 for the history table.
function condLine(run) {
  const c = run.conditions || {};
  if (run.kind === "generator") return `训练 ${c.train_splits} · ${num(c.train_windows)} 窗口 · ${archLabel(c)} · ${lrLabel(c)}`;
  if (run.kind === "result") return Object.entries(c).filter(([k]) => k !== "kind").map(([k, v]) => `${k}: ${v}`).join(" · ");
  return `${num(c.epoch_samples)} 窗口/epoch · ${archLabel(c)} · ${initLabel(c)} · lr ${lrLabel(c)}`;
}
// 训练算力: same quantities for detector and generator so budgets are comparable.
function computeLines(run) {
  const k = run.compute || {};
  if (k.kind === "detector") return [`${num(k.updates)} 次更新 × 有效 batch ${k.effective_batch ?? "—"}`,
    `${big(k.windows_seen)} 窗口（${k.epochs_done}×epoch_samples，3 帧/窗口）`,
    `${isNum(k.wall_hours) ? k.wall_hours.toFixed(1) + " h" : "—"} · ${k.gpu || "GPU —"}`];
  if (k.kind === "generator") return [`${num(k.updates)} 步 × batch ${k.batch}`,
    `${big(k.windows_seen)} 窗口 · ${big(k.frames_seen)} 帧（L${k.length}）`,
    `${isNum(k.wall_minutes) ? k.wall_minutes.toFixed(1) + " min" : "—"} · ${isNum(k.params_M) ? k.params_M.toFixed(1) + "M 参数" : "—"} · GPU —`];
  return [k.text || "—"];
}

// Key facts that decide comparability; the first completed run of a group is its reference.
const FACTS_DET = [
  ["数据清单", (c) => (c.dataset_id || "").slice(0, 8)],
  ["训练窗口/epoch", (c) => num(c.epoch_samples)],
  ["epoch × 更新", (c) => `${c.cycles} × ${num(c.updates_target)}`],
  ["有效 batch", (c) => String(c.effective_batch)],
  ["结构", archLabel], ["初始化", initLabel], ["学习率", lrLabel], ["种子", (c) => String(c.seed)],
];
const FACTS_GEN = [
  ["训练集", (c) => String(c.train_splits)], ["训练窗口", (c) => num(c.train_windows)],
  ["步数", (c) => num(c.steps)], ["batch", (c) => String(c.batch)], ["长度", (c) => String(c.length)],
  ["结构", archLabel], ["学习率", lrLabel], ["参数量", (c) => isNum(c.params_M) ? c.params_M.toFixed(2) + "M" : "—"],
  ["种子", (c) => String(c.seed)],
];
const factsOf = (run) => run.kind === "generator" ? FACTS_GEN : run.kind === "result" ? [] : FACTS_DET;
const FACTS = FACTS_DET;
function referenceOf(run) {
  if (run.kind === "result") return null;
  const group = groupOf(run);
  const done = (group?.runs || []).filter((r) => r.state === "完成" && r.id !== run.id && r.kind === run.kind)
    .sort((a, b) => Date.parse(a.started_at)-Date.parse(b.started_at));
  return done[0] || null;
}
function differences(run, ref) {
  if (!ref) return [];
  return factsOf(run).filter(([, f]) => f(run.conditions || {}) !== f(ref.conditions || {})).map(([k]) => k);
}

// Per-epoch validation logged by the trainer (same protocol as the locked evaluation).
const epochRows = (run) => (run.curves?.eval || []).slice().sort((a, b) => a.step-b.step);
const latestEpoch = (run) => epochRows(run).slice(-1)[0] || null;
const lockedScore = (run, epoch) => run.locked?.epochs?.[String(epoch)]?.score ?? null;
// Per-epoch 选模分. Locked evaluation is authoritative; the trainer log only for runs it has not
// re-scored (it does not log its epoch at all when it runs on cleaned-up code).
function epochScore(run, cycle) {
  const locked = run.locked?.epochs?.[String(cycle)];
  if (locked) return {score: locked.score, source: "locked"};
  const live = epochRows(run).filter((x) => x.cycle === cycle).slice(-1)[0];
  return live ? {score: live.score, source: "trainer"} : null;
}
const epochSourceNote = "序号为指标来源：锁定评测 / 训练日志（后者为该 run 的每 epoch 自评，未重做锁定评测）";
// Normalized numbers (server): detector = its locked selection/test (identical to the dinov3 page),
// generator = best evaluation in the training log, result = runs/dashboard_results.json.
const selScore = (run) => run.sel?.score ?? null;
const totalScore = (run) => run.total?.score ?? null;
const selectedEpoch = (run) => isGen(run) ? (run.sel?.step ?? null) : run.locked?.selected_epoch ?? null;
// Locked test record: detector = dinov3 locked evaluation; generator = its evaluation/comparison.json.
const testRecord = (run) => run.locked || run.test_record || null;
// Validation curve on the optimizer-step axis: detector epochs × updates per epoch, generator
// evaluations at their logged step (curve rows carry cycle = step), results have none.
function evalPoints(run) {
  if (isGen(run)) return epochRows(run).map((x) => [x.step, x.score]);
  if (!isDet(run)) return [];
  const per = (run.conditions?.updates_target || 0)/(run.conditions?.cycles || 1);
  const cycles = run.locked?.epochs ? Object.keys(run.locked.epochs).map(Number)
    : epochRows(run).map((x) => x.cycle).filter((c) => c != null);
  return [...new Set(cycles)].sort((a, b) => a-b).map((c) => [c*per, epochScore(run, c)?.score]);
}
