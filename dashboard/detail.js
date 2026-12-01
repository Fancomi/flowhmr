/* Page 3: one experiment in full. Detector runs show epochs; generator runs show their
   evaluations (every eval_every steps, x = step); result entries show their registered numbers. */
const SOURCE_COLORS = {tracknetv2: "#6b7785", professional: "#7b5cb8", field: "#058970"};
const DETAIL_CHARTS = {
  val_score: "选模分（每 epoch）", val_sources: "各数据源 误检 / 漏检（每 epoch）",
  train_loss: "训练损失", train_lr: "实际学习率", train_wps: "训练吞吐",
};

// Per-epoch validation of a run: every epoch that has a locked record (authoritative) or a
// trainer log row (same formula, for runs whose code no longer logs it), tagged with its source.
function epochPoints(run) {
  const out = new Map();
  (run.curves?.eval || []).forEach((x) => { if (x.cycle != null) out.set(x.cycle, {epoch: x.cycle, ...x, src: "trainer"}); });
  Object.entries(run.locked?.epochs || {}).forEach(([e, v]) => out.set(Number(e), {epoch: Number(e), ...v, src: "locked"}));
  return [...out.values()].sort((a, b) => a.epoch-b.epoch);
}

function detailSeries(run, ref) {
  const peers = [run, ref].filter(Boolean);
  const k = S.chart;
  if (k.startsWith("train_")) {
    const col = {train_loss: 2, train_lr: 3, train_wps: 4}[k];
    const series = peers.flatMap((r) => {
      const rows = Object.values(r.curves?.train || {})[0] || [];
      const pts = rows.map((x) => [S.axis === "time" ? x[1] : x[0], x[col]]);
      return k === "train_loss" ? lossSeries(r, colorOf(r.id), r.id).map((s) => ({...s, opacity: (s.opacity ?? 1)*(r === run ? 1 : 0.55)}))
        : [{name: r.id, color: colorOf(r.id), points: pts, opacity: r === run ? 1 : 0.55}];
    });
    return {series, log: k === "train_loss", zero: k !== "train_loss",
      yFmt: k === "train_wps" ? (v) => v.toFixed(0) : (v) => v.toExponential(1),
      tipFmt: k === "train_wps" ? (v) => v.toFixed(1) + " 窗口/秒" : (v) => v.toExponential(3),
      xLabel: S.axis === "time" ? "训练器墙钟（分钟）" : "优化器更新步", xName: S.axis === "time" ? "分钟" : "步",
      marks: S.axis === "time" ? [] : epochMarks(run), x0: 0,
      note: {train_loss: S.lossMode === "epoch" ? "epoch 内累计均值：每个 epoch 从零重算，所以在 epoch 交界处断开下跳。"
          : "区间均值：相邻两个记录点之间那批窗口的平均 focal BCE，跨 epoch 连续；平滑为指数滑动平均，浅色为原始值。",
        train_lr: "optimizer 实际使用值（主参数组）。DINOv3 编码器组为该值 × encoder_lr_scale。",
        train_wps: "每 10 次更新记录一次，单卡窗口/秒。"}[k]};
  }
  const common = isGen(run)
    ? {xLabel: "优化器更新步（评估点）", xName: "步", zero: true, snapRatio: 0.06, empty: "第 1 次评估后出现"}
    : {xLabel: "epoch", xName: "epoch", zero: true, xFmt: (v) => String(Math.round(v)), snapRatio: 0.2,
       xTicks: Array.from({length: run.conditions?.cycles || 4}, (_, i) => i+1), empty: "第 1 个 epoch 结束后出现"};
  if (k === "val_score") {
    return {...common, series: peers.map((r, i) => ({name: `${r.id} 选模分`, color: "#2f6fb5", markers: true, opacity: i ? 0.35 : 1,
      dash: i ? "6 4" : null, points: epochPoints(r).map((x) => [x.epoch, x.score])})), yFmt: (v) => pct(v, 1), tipFmt: (v) => pct(v),
      note: "选模分（蓝）越低越好；虚线淡色为对照实验。"};
  }
  const series = peers.flatMap((r) => SOURCES.flatMap(([key, label]) => {
    const pts = epochPoints(r), o = r === run ? 1 : 0.35;
    return [{name: `${r.id} · ${label} 误检`, color: SOURCE_COLORS[key], opacity: o, markers: true, points: pts.map((x) => [x.epoch, x.sources?.[key]?.fdr])},
      {name: `${r.id} · ${label} 漏检`, color: SOURCE_COLORS[key], opacity: o, dash: "6 4", markers: true, points: pts.map((x) => [x.epoch, x.sources?.[key]?.miss])}];
  }));
  return {...common, series, yFmt: (v) => pct(v, 0), tipFmt: (v) => pct(v),
    note: "颜色区分数据源；实线误检，虚线漏检；淡色为对照实验。选模分 = 三个源 (误检+漏检) 的平均。"};
}

function epochTable(run) {
  const sel = selectedEpoch(run), gen = isGen(run);
  const artifact = (e) => (run.artifacts || []).find((a) => a.name === `step${e}.pt` || a.name.endsWith(`cycle${e}.pt`));
  const rows = epochPoints(run);
  const modes = (x) => gen && x.modes ? `<small class="src">${esc(Object.entries(x.modes).map(([m, v]) => `${m} ${pct(v)}`).join(" · "))}</small>` : "";
  if (gen) return `${legend()}<div class="table-wrap"><table><thead><tr><th>step</th><th class="num"><span class="k-sel">选模分</span><small>验证集 · ${esc(run.decode_mode || "")}</small></th>${sourceHead("验证集")}<th>检查点</th></tr></thead><tbody>
    ${rows.map((x) => {
      const a = artifact(x.epoch), picked = String(sel) === String(x.epoch);
      return `<tr class="${picked ? "picked" : ""}"><td>${num(x.epoch)}${picked ? ` <span class="tag ok">选中</span>` : ""}</td>
        <td class="num" data-metric="score">${kSel(x.score)}${modes(x)}</td>${sourceCells(x, "验证集")}<td>${a ? `<code>${esc(a.path)}</code>` : "—"}</td></tr>`;
    }).join("") || `<tr><td colspan="7" class="muted">日志中尚无评估</td></tr>`}</tbody></table></div>
    <p class="note">每 ${esc(run.conditions?.eval_every ?? "?")} 步一次评估，全部来自训练日志 log.jsonl，验证集与公式同检测器的选模分（三个源 误检+漏检 的平均）。
      选模分取 ${esc(run.decode_mode || "")} 解码（有 pointer 头时为 ptr，否则 snap）；小字为同一步其余解码方式的分数。选中 = 选模分最低（并列取早）。多球列训练日志未记录。</p>`;
  return `${legend()}<div class="table-wrap"><table><thead><tr><th>epoch</th><th class="num"><span class="k-sel">选模分</span><small>验证集</small></th>${sourceHead("验证集")}<th>检查点</th></tr></thead><tbody>
    ${rows.map((x) => {
      const a = artifact(x.epoch), picked = String(sel) === String(x.epoch);
      return `<tr class="${picked ? "picked" : ""}"><td>${x.epoch}${picked ? ` <span class="tag ok">选中</span>` : ""}</td>
        <td class="num" data-metric="score">${kSel(x.score)}${x.src === "trainer" ? `<small class="src">训练日志</small>` : ""}</td>${sourceCells(x, "验证集")}<td>${a ? `<code>${esc(a.path)}</code>` : "—"}</td></tr>`;
    }).join("") || `<tr><td colspan="7" class="muted">尚无 epoch 结束</td></tr>`}</tbody></table></div>
    <p class="note">选中 epoch = 选模分最低（并列取早）。标「训练日志」的行只有训练器每 epoch 自评、没有锁定评测记录，和其余行同一口径。</p>`;
}

// Four-way outcome view: 正确 + 误检 + 漏检 + 双球错误 = 100% (scripts/protocol.py outcome_shares).
const OUTCOMES = [["correct", "正确", "#058970"], ["false", "误检", "#c2562f"], ["miss", "漏检", "#a7650a"],
                  ["double", "双球错误", "#7b5cb8"]];
const shareBar = (sh) => sh ? `<div class="sharebar">${OUTCOMES.map(([k, l, c]) =>
  `<i style="width:${(100*sh[k]).toFixed(2)}%;background:${c}" title="${l} ${pct(sh[k])}"></i>`).join("")}</div>` : "";
const shareCells = (sh) => OUTCOMES.map(([k]) => `<td class="num">${sh ? pct(sh[k]) : "—"}</td>`).join("");
const shareHead = (scope) => OUTCOMES.map(([, l, c]) => `<th class="num" title="${scope}"><span style="color:${c}">■</span> ${l}<small>${scope}</small></th>`).join("");

function sharesBlock(run) {
  const rows = epochPoints(run), sel = selectedEpoch(run);
  const mine = `<div class="table-wrap"><table><thead><tr><th>epoch（验证集）</th>${shareHead("验证集")}<th>构成</th></tr></thead><tbody>
    ${rows.map((x) => `<tr class="${String(sel) === String(x.epoch) ? "picked" : ""}"><td>${x.epoch}${String(sel) === String(x.epoch) ? ` <span class="tag ok">选中</span>` : ""}</td>
      ${shareCells(x.shares)}<td class="bar-cell">${shareBar(x.shares)}</td></tr>`).join("")
      || `<tr><td colspan="6" class="muted">尚无 epoch 结束</td></tr>`}</tbody></table></div>`;
  const all = runs().filter((r) => r.locked?.test?.shares)
    .sort((a, b) => b.locked.test.shares.correct-a.locked.test.shares.correct);
  const board = `<div class="table-wrap"><table><thead><tr><th>全部实验（锁定测试）</th>${shareHead("测试集")}<th>构成</th><th class="num"><span class="k-total">总分</span></th></tr></thead><tbody>
    ${all.map((r) => `<tr class="${r.id === run.id ? "picked" : ""}"><td><b>${esc(r.id)}</b><small>epoch ${selectedEpoch(r)}</small></td>
      ${shareCells(r.locked.test.shares)}<td class="bar-cell">${shareBar(r.locked.test.shares)}</td><td class="num">${kTotal(r.locked.test.score)}</td></tr>`).join("")
      || `<tr><td colspan="7" class="muted">尚无锁定测试</td></tr>`}</tbody></table></div>`;
  const src = run.locked?.test?.shares?.sources;
  const per = src ? `<details><summary>本实验锁定测试按数据源拆开</summary><div class="table-wrap"><table><thead><tr><th>数据源</th>${shareHead("测试集")}<th>构成</th></tr></thead><tbody>
    ${SOURCES.map(([k, l]) => `<tr><td>${l}</td>${shareCells(src[k])}<td class="bar-cell">${shareBar(src[k])}</td></tr>`).join("")}</tbody></table></div></details>` : "";
  return `${mine}${board}${per}
    <p class="note">每个计分事件只属于一类：正确 = 点与球配上；误检 = 多出来的点；漏检 = 没被找到的球；双球错误 = 在有 ≥2 颗标注球的帧上发生的误检或漏检（从误检、漏检里单独拿出来）。
    各类占比 = 该类事件数 / (正确+误检+漏检)，先在每个数据源内算，再对 TrackNetV2、Professional_R3、Round3 现场三个源取平均，所以四类相加 = 100%。
    这只是另一种展示，不参与选 epoch；双球帧只出现在 Round3 现场，平均后双球错误占比会变小，按数据源拆开可看原值。</p>`;
}

function testBlock(run) {
  const L = testRecord(run);
  if (!L?.test && run.total) return `<div class="table-wrap"><table><thead><tr><th class="num"><span class="k-total">总分</span><small>测试集</small></th>${sourceHead("测试集")}</tr></thead>
    <tbody><tr><td class="num" data-metric="total">${kTotal(run.total.score)}</td>${sourceCells(run.total, "测试集")}</tr></tbody></table></div>
    <p class="note">来源：${esc(run.provenance || run.origin || "")}</p>`;
  if (!L?.test) return `<p class="muted">锁定测试尚未产出（测试集未打开 / locked）。${run.evaluation_status?.stage ? `评测状态：${esc(run.evaluation_status.stage)}。` : ""}</p>`;
  const row = (label, m) => `<tr><td>${esc(label)}</td><td class="num">${num(m?.balls)}</td><td class="num">${num(m?.tp)}</td>
    <td class="num">${num(m?.fp)}</td><td class="num">${num(m?.fn)}</td><td class="num">${pair(m)}</td><td class="num">${pct(m?.f1)}</td></tr>`;
  return `<div class="table-wrap"><table><thead><tr><th class="num"><span class="k-total">总分</span><small>测试集</small></th>${sourceHead("测试集")}</tr></thead>
    <tbody><tr><td class="num" data-metric="total">${kTotal(L.test.score)}</td>${sourceCells(L.test, "测试集")}</tr></tbody></table></div>
    <details><summary>各测试集计数</summary><div class="table-wrap"><table><thead><tr><th>测试集</th><th class="num">球</th><th class="num">TP</th>
    <th class="num">FP</th><th class="num">FN</th><th class="num">误检 / 漏检</th><th class="num">F1</th></tr></thead><tbody>
    ${Object.entries(L.by_split || {}).map(([s, m]) => row(testLabel(s), m)).join("")}</tbody></table></div></details>
    ${L.record_mismatch ? `<p class="note warn">归档的总分与逐测试集计数重算结果不一致，页面显示的是归档值；请重跑评测核对。</p>` : ""}
    <p class="note">${isGen(run) ? "step" : "epoch"} ${L.selected_epoch ?? selectedEpoch(run) ?? "—"} · 来源 <code>${esc(L.source)}</code>${L.trained_dataset_id && L.trained_dataset_id !== L.dataset_id ? ` · 训练清单 ${esc(L.trained_dataset_id.slice(0,8))}，评测清单 ${esc(L.dataset_id.slice(0,8))}（标签修复后重评）` : ""}</p>`;
}

function conditionsBlock(run, ref) {
  const c = run.conditions || {}, rc = ref?.conditions || {};
  const rows = run.kind === "result"
    ? Object.keys(c).filter((k) => k !== "kind").map((k) => [k, (x) => String(x[k] ?? "—")])
    : factsOf(run).concat([["GPU", (x) => x.gpu || "—"], ["精度", (x) => x.precision || "—"]]);
  return `<div class="table-wrap"><table><thead><tr><th>条件</th><th>${esc(run.id)}</th>${ref ? `<th>对照 ${esc(ref.id)}</th>` : ""}</tr></thead><tbody>
    ${rows.map(([k, f]) => {
      const a = f(c), b = ref ? f(rc) : null;
      return `<tr class="${ref && a !== b ? "differs" : ""}"><td>${esc(k)}</td><td>${esc(a)}</td>${ref ? `<td>${esc(b)}</td>` : ""}</tr>`;
    }).join("")}</tbody></table></div>
    ${ref ? `<p class="note">高亮行为与对照不同的条件。</p>` : ""}`;
}

// Result entries (runs/dashboard_results.json): validation numbers, baseline they improve on.
function resultBlock(run) {
  const v = run.sel, base = run.baseline || {};
  return `<div class="panel"><div class="title"><h2><span class="k-sel">选模分</span> · 验证集</h2><small>${esc(v?.at || "")}</small></div>
    ${legend()}<div class="table-wrap"><table><thead><tr><th class="num"><span class="k-sel">选模分</span><small>验证集</small></th>${sourceHead("验证集")}</tr></thead>
    <tbody><tr><td class="num" data-metric="score">${v ? kSel(v.score) : "—"}</td>${sourceCells(v, "验证集")}</tr></tbody></table></div>
    ${isNum(base.selection) || isNum(base.total) ? `<p class="note">未经该处理的基线：选模分 ${isNum(base.selection) ? kSel(base.selection) : "—"} · 总分 ${isNum(base.total) ? kTotal(base.total) : "—"}${base.label ? `（${esc(base.label)}）` : ""}</p>` : ""}
    <p class="note">这是一条结果登记，没有训练曲线；数值来源：${esc(run.provenance || "—")}</p></div>`;
}

function renderDetail() {
  const id = S.detailRun || S.data.current_run || runs()[0]?.id;
  const run = runById(id);
  const el = $("page-detail");
  if (!run) { el.innerHTML = `<div class="panel"><p class="muted">没有该实验：${esc(id)}</p></div>`; return; }
  const ref = referenceOf(run), res = run.kind === "result";
  const stages = Object.entries(run.stage_durations || {}).filter(([, v]) => v >= 30).sort((a, b) => b[1]-a[1]);
  const total = stages.reduce((a, [, v]) => a+v, 0) || 1;
  const options = runs().slice().sort((a, b) => Date.parse(b.started_at)-Date.parse(a.started_at))
    .map((r) => `<option value="${esc(r.id)}" ${r.id === run.id ? "selected" : ""}>${esc(r.id)} · ${esc(shortRound(r))}</option>`).join("");
  el.innerHTML = `
  <div class="panel hero">
    <div class="hero-head"><div><select id="detail-run">${options}</select>
      <h1>${esc(shortRound(run))}</h1><small class="muted">${esc(run.id)} · 启动 ${time(run.started_at)}（UTC+8）· ${esc(run.origin)} · <code>${esc(run.path)}</code></small></div>
      ${stateTag(run)}</div>
    ${run.note ? `<p class="note">${esc(run.note)}</p>` : ""}
  </div>
  ${res ? resultBlock(run) : `<div class="panel"><div class="title"><h2>曲线</h2>
    <div class="controls"><select id="chart-metric">${Object.entries(DETAIL_CHARTS).map(([k, v]) => `<option value="${k}" ${S.chart === k ? "selected" : ""}>${v}</option>`).join("")}</select>
      <select id="chart-axis" ${S.chart.startsWith("train_") ? "" : "disabled"}><option value="step" ${S.axis === "step" ? "selected" : ""}>横轴：更新步</option><option value="time" ${S.axis === "time" ? "selected" : ""}>横轴：墙钟</option></select>
      ${S.chart === "train_loss" ? lossControls() : ""}
      ${ref ? `<small>同时绘制对照 ${esc(ref.id)}（淡色）</small>` : ""}</div></div>
    <div id="detail-chart" class="plot tall"></div><p class="note" id="chart-note"></p></div>
  <div class="panel"><div class="title"><h2>${isGen(run) ? "逐次评估" : "逐 epoch"}</h2></div>${epochTable(run)}</div>`}
  ${isDet(run) ? `<div class="panel"><div class="title"><h2>四类占比（正确 + 误检 + 漏检 + 双球错误 = 100%）</h2><small>越高的「正确」越好</small></div>${sharesBlock(run)}</div>` : ""}
  <div class="panel"><div class="title"><h2>锁定测试</h2></div>${testBlock(run)}</div>
  <div class="panel"><div class="title"><h2>训练条件</h2>${ref ? `<small>对照：本组最早完成的 ${esc(ref.id)}</small>` : ""}</div>${conditionsBlock(run, ref)}</div>
  <div class="charts">
    <div class="panel"><div class="title"><h2>时间分布</h2><small>按训练器事件累计；略去 30 秒以下的阶段</small></div>
      ${stages.map(([k, v]) => `<div class="bar"><span>${esc(k)}</span><div class="track"><i style="width:${(100*v/total).toFixed(1)}%"></i></div><span>${dur(v)}</span></div>`).join("")}</div>
    <div class="panel"><div class="title"><h2>产物</h2></div>
      ${(run.artifacts || []).map((a) => `<div class="artifact"><b>${esc(a.role)}</b><code>${esc(a.path)}</code><small>${bytes(a.bytes)} · sha256 ${esc((a.sha256 || "").slice(0, 12))}</small></div>`).join("") || `<p class="muted">尚无检查点</p>`}</div>
  </div>
  <div class="panel"><div class="title"><h2>记录</h2><small>原始文件；关键事件（略去逐 10 步进度行，仅保留最新一条）</small></div>
    <div class="links">${(run.files || []).map((n) => `<a target="_blank" href="/api/file?id=${encodeURIComponent(run.id)}&name=${encodeURIComponent(n)}">${esc(n)}</a>`).join("")}</div>
    <div class="log">${(run.logs || []).slice(-30).reverse().map((l) => `<div><time>${time(l.time)}</time><b>${esc(l.kind)}</b>
      <code>${l.step != null ? "step " + num(l.step) : ""}${l.evaluation ? " · " + esc(l.evaluation) : ""}${l.partial_loss != null ? " · loss " + Number(l.partial_loss).toExponential(3) : ""}${l.error ? " · " + esc(l.error) : ""}</code></div>`).join("")}</div></div>`;
  $("detail-run").addEventListener("change", (e) => { location.hash = `#/detail/${encodeURIComponent(e.target.value)}`; });
  if (res) return;
  $("chart-metric").addEventListener("change", (e) => { S.chart = e.target.value; renderDetail(); });
  $("chart-axis").addEventListener("change", (e) => { S.axis = e.target.value; renderDetail(); });
  const spec = detailSeries(run, ref);
  const draw = () => lineChart($("detail-chart"), {...detailSeries(run, ref), height: 300, zoomId: "detail-"+S.chart+S.axis});
  draw();
  bindLossControls(el, (full) => full ? renderDetail() : draw());
  $("chart-note").textContent = spec.note || "";
}
