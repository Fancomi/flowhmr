/* Page 1: the runs training now (or the most recent run). Several concurrent runs get a switcher;
   the charts overlay all of them so a controlled pair can be compared at a glance. */
const liveIds = () => (S.data.current_runs || [S.data.current_run]).filter((id) => runById(id));
function currentRun() {
  const ids = liveIds();
  return runById(ids.includes(S.currentPick) ? S.currentPick : ids[0]) || null;
}

function runTabs(run) {
  const ids = liveIds();
  if (ids.length < 2 && run.locked?.test) return "";
  if (ids.length < 2) return "";
  return `<div class="runtabs">${ids.map((id) => {
    const r = runById(id), b = (r.branches || [])[0] || {}, g = S.data.monitor?.runs?.[id]?.last;
    const pctDone = b.target ? 100*(b.step || 0)/b.target : 0;
    const e = r.sel || latestEpoch(r);
    const t = r.total;
    const where = isGen(r) ? `${num(b.step)}/${num(b.target)} 步` : `第 ${b.cycle || 0}/${b.cycles_target || "?"} epoch`;
    return `<button class="runtab ${id === run.id ? "on" : ""}" data-run="${esc(id)}">
      <i style="background:${colorOf(id)}"></i><b>${esc(shortRound(r))}</b><small>${esc(id)}${g ? ` · GPU${esc(g.gpu)}` : ""} · ${esc(r.state)}</small>
      <span>${r.state === "运行中" ? `${where} · ${pctDone.toFixed(1)}% · ${isNum(r.throughput_windows_per_second) ? r.throughput_windows_per_second.toFixed(1) + " 窗口/秒" : "—"} · 剩余 ${r.eta ? dur(r.eta.seconds) : "—"}` : `用时 ${dur(r.elapsed_seconds)} · ${t ? "已完成锁定评测" : "未完成锁定评测"}`}</span>
      <span>选中 ${esc(r.sel?.at || "—")} · 选模分 ${e ? kSel(e.score) : "—"} · 总分 ${t ? kTotal(t.score) : "—"}</span></button>`;
  }).join("")}</div>`;
}

function renderCurrent() {
  const run = currentRun();
  const el = $("page-current");
  if (!run) { el.innerHTML = `<div class="panel"><p class="muted">没有任何实验记录。</p></div>`; return; }
  const c = run.conditions || {};
  const b = (run.branches || [])[0] || {};
  const done = b.target ? Math.min(100, 100*(b.step || 0)/b.target) : 0;
  const gpu = S.data.monitor?.runs?.[run.id]?.last;
  const siblings = liveIds().filter((id) => id !== run.id).map(runById).filter((r) => r.kind === run.kind);
  const ref = siblings[0] || referenceOf(run);   // concurrent runs of the same kind are each other's reference
  const diff = differences(run, ref);
  const best = groupOf(run)?.best || null;
  const evalStage = run.evaluation_status?.stage;
  const live = latestEpoch(run);                 // last epoch validated during training
  const locked = run.locked;                      // final locked evaluation, if done
  const sel = selectedEpoch(run);
  const gen = isGen(run), det = isDet(run);
  const val = run.sel || (det ? live : null);
  const valLabel = det ? (locked ? `锁定选中 epoch ${sel}` : live ? `第 ${live.cycle} 个 epoch 结束 · ${time(live.time)}` : "第 1 个 epoch 结束后出现")
    : gen ? (run.sel ? `选模分最低的评估：${run.sel.at}（共 ${epochRows(run).length} 次评估）` : "第 1 次评估后出现")
    : "结果登记（runs/dashboard_results.json）";
  const test = run.total;
  const testSub = test ? (test.at ? `${test.at} · 写锁后推理` : "测试集") : det && evalStage && evalStage !== "completed"
    ? `评测状态：${esc(evalStage)}` : det ? "训练结束后自动运行" : "测试集未打开 / locked";
  // Which experiments the loss chart draws: the current one by default, any subset on request.
  const pickable = () => runs().filter((r) => Object.values(r.curves?.train || {}).some((rows) => (rows || []).length));
  const lossShown = () => {
    const ids = S.lossPick ? [...S.lossPick] : [run.id];
    return ids.map(runById).filter((r) => r && Object.values(r.curves?.train || {}).some((rows) => (rows || []).length));
  };
  const lossPicker = () => {
    const cands = pickable();
    if (cands.length < 2) return "";
    const picked = new Set(lossShown().map((r) => r.id));
    return `<div class="pickbox"><span class="pick-label">显示实验（已选 ${picked.size}/${cands.length}，默认只显示当前实验）</span>
      <div class="picklist">${cands.map((r) => `<label class="pick">
        <input type="checkbox" class="loss-pick" data-run="${esc(r.id)}" ${picked.has(r.id) ? "checked" : ""}>
        <i style="background:${colorOf(r.id)}"></i><span>${esc(r.id)}</span></label>`).join("")}
      <button class="pick-reset">只看当前</button></div></div>`;
  };

  const coreCard = (title, cls, h, extra, scope, metric) => `<div class="q core ${cls}" data-metric="${metric}"><label>${esc(title)}</label>
      <b class="${cls}" data-value>${pct(h?.score)}</b>
      <table class="mini"><tr>${SOURCES.map(([, l]) => `<th>${l}<small>${scope}</small></th>`).join("")}<th>多球<small>${scope} 参考</small></th></tr>
      <tr>${SOURCES.map(([k]) => `<td data-scope="${scope}" data-source="${k}">${pair(h?.sources?.[k])}</td>`).join("")}<td class="muted" data-multi>${pair(h?.multi)}</td></tr></table>
      <small>${extra}</small></div>`;

  el.innerHTML = `${runTabs(run)}
  <div class="panel hero">
    <div class="hero-head">
      <div><small class="muted">${esc(run.id)} · 启动 ${time(run.started_at)}（UTC+8）· ${esc(run.origin)}</small>
        <h1>${esc(shortRound(run))}</h1></div>
      ${stateTag(run)}
    </div>
    <div class="facts">
      <span><label>结构</label>${esc(archLabel(c))}</span>
      <span><label>初始化</label>${esc(initLabel(c))}</span>
      <span><label>学习率</label>${esc(lrLabel(c))}</span>
      <span><label>数据</label>${esc(run.dataset?.label || "—")}</span>
    </div>
    ${ref ? `<p class="cmp ${diff.length ? "warn" : "ok"}">对照 <b>${esc(ref.id)}</b>（${esc(shortRound(ref))}）：${diff.length
      ? `条件不同项 <b>${esc(diff.join("、"))}</b>；其余（${esc(factsOf(run).map(([k]) => k).filter((k) => !diff.includes(k)).join("、"))}）一致。结论只能写作「同一验证/测试集上的表现」。`
      : "训练条件一致，可直接比较。"}</p>` : ""}
  </div>

  <div class="kpis">
    <div class="panel kpi"><label>进度</label><b>${num(b.step)} <small>/ ${num(b.target)} 次更新</small></b>
      <div class="track"><i style="width:${done.toFixed(1)}%"></i></div>
      <small>${gen ? `${b.cycles_done || 0} / ${b.cycles_target || "?"} 次评估` : `第 ${b.cycle || 0} / ${b.cycles_target || "?"} 个 epoch`} · ${done.toFixed(1)}%</small></div>
    <div class="panel kpi"><label>已用 / 剩余</label><b>${dur(run.elapsed_seconds)} <small>/ ${run.eta ? dur(run.eta.seconds) : run.state === "完成" ? "已完成" : "暂不可估"}</small></b>
      <small>${run.eta ? `预计 ${time(new Date(Date.now()+run.eta.seconds*1000).toISOString(), false)} 训练结束（含每 epoch 验证与保存，不含锁定评测）` : ""}</small></div>
    <div class="panel kpi"><label>吞吐 / GPU</label><b>${isNum(run.throughput_windows_per_second) ? run.throughput_windows_per_second.toFixed(1) : "—"} <small>窗口/秒</small></b>
      <small>${gpu ? `GPU${esc(gpu.gpu)} 利用率 ${gpu.device?.utilization_percent ?? "—"}% · 显存 ${num(gpu.device?.memory_used_mib)} / ${num(gpu.device?.memory_total_mib)} MiB` : "无 GPU 采样"}</small></div>
    <div class="panel kpi"><label>新鲜度</label><b>${ago(run.progress_age_seconds)}</b>
      <small>最近一次真实推进（阈值 ${run.stale_threshold_seconds} 秒）· 采集 ${ago(S.data.collector?.age_seconds)}</small></div>
  </div>

  <div class="panel">
    <div class="title"><h2>质量</h2><small>${esc(valLabel)}</small></div>
    ${legend()}
    <div class="qgrid two">
      ${coreCard("选模分 · 验证集", "k-sel", val, "验证集上三个数据源的 误检 / 漏检", "验证集", "score")}
      ${coreCard("总分 · 锁定测试", "k-total", test, testSub, "测试集", "total")}
    </div>
    <p class="note">${esc(SCOPE_HINT)}。</p>
    <details><summary>两个分数怎么算</summary><p class="note">${esc(metricText())}</p></details>
    ${test ? "" : `<p class="note">本实验尚未完成锁定测试。</p>`}
    ${best && best.run !== run.id ? `<details><summary>${best.by === "total" ? "本组总分最低" : "本组选模分最低"}</summary><p class="note">${esc(best.run)}${best.at ? ` · ${esc(best.at)}` : ""} · ${best.by === "total" ? `总分 ${kTotal(best.score)}（测试集）` : `选模分 ${kSel(best.score)}（验证集）`} <a href="#/history">历史实验</a></p></details>` : ""}
  </div>

  <div class="charts">
    <div class="panel"><div class="title"><h2>训练损失</h2>${lossControls()}</div>${lossPicker()}<div id="cur-loss" class="plot"></div>
      <p class="note">对数轴。检测器为 focal BCE，生成器为流匹配损失（两者量纲不同，不要跨类比较）。区间均值 = 相邻两个记录点之间那批窗口的平均损失；epoch 内累计均值（仅检测器）每个 epoch 从零重算，所以在 epoch 交界处断开下跳。</p></div>
    <div class="panel"><div class="title"><h2><span class="k-sel">选模分</span> ${gen ? "每次评估" : "每 epoch"}</h2><small>验证集 · 越低越好 · 实线为当前选中，虚线为对照 · 锁定评测与训练日志若都有则取锁定</small></div><div id="cur-f1" class="plot"></div></div>
  </div>
  <p class="foot"><a href="#/detail/${encodeURIComponent(run.id)}">查看 ${esc(run.id)} 的全部曲线、epoch、产物与日志 →</a>
    ${liveIds().length && !run.live ? ` · 其余实验见 <a href="#/history">历史实验</a>` : ""}</p>`;

  const peers = [run, ...siblings, ...(siblings.length ? [] : [ref])].filter(Boolean);
  const x1 = Math.max(...peers.map((r) => r.conditions?.updates_target || 0));
  const drawLoss = () => {
    const shown = lossShown();
    lineChart($("cur-loss"), {zoomId: "cur-loss",
      series: shown.flatMap((r) => lossSeries(r, colorOf(r.id), r.id).map((s) => ({...s, opacity: s.opacity ?? (r === run ? 1 : .75)}))),
      log: true, yFmt: (v) => v.toExponential(0), tipFmt: (v) => v.toExponential(3), xLabel: "优化器更新步",
      xName: "步", x0: 0, x1: Math.max(...shown.map((r) => r.conditions?.updates_target || 0), 0) || x1,
      marks: epochMarks(run), empty: "尚无训练记录"});
  };
  drawLoss();
  bindLossControls(el, (full) => full ? renderCurrent() : drawLoss());
  el.querySelectorAll(".loss-pick").forEach((box) => box.addEventListener("change", () => {
    S.lossPick = new Set([...el.querySelectorAll(".loss-pick")].filter((b) => b.checked).map((b) => b.dataset.run));
    drawLoss();
    const badge = el.querySelector(".pick-label");
    if (badge) badge.textContent = badge.textContent.replace(/已选 \d+/, `已选 ${S.lossPick.size}`);
  }));
  el.querySelector(".pick-reset")?.addEventListener("click", () => { S.lossPick = null; renderCurrent(); });
  lineChart($("cur-f1"), {zoomId: "cur-f1",
    series: peers.map((r) => ({name: r.id, color: colorOf(r.id), markers: true, opacity: r === run ? 1 : 0.55,
      points: evalPoints(r)})).map((sr, i) => ({...sr, dash: i ? "6 4" : null})),
    yFmt: (v) => pct(v, 1), xLabel: "优化器更新步", xName: "步", x0: 0, x1, marks: epochMarks(run),
    snapRatio: 0.06, empty: gen ? "第 1 次评估后出现" : det ? "第 1 个 epoch 结束后出现" : "结果登记没有训练曲线"});
  const mixed = peers.filter((r) => isDet(r) && !r.locked?.epochs && epochRows(r).length);
  if (mixed.length) $("cur-f1").insertAdjacentHTML("beforeend",
    `<p class="srclabel">虚线/含点的 run 中，${mixed.map((r) => esc(r.id)).join("、")} 只有训练器每 epoch 自评（没有锁定评测记录），口径相同。</p>`);
  el.querySelectorAll(".runtab").forEach((b) => b.addEventListener("click", () => {
    S.currentPick = b.dataset.run; renderCurrent();
  }));
}
