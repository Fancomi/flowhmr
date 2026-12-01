/* Page 2: every experiment, grouped as configs/dashboard.json says (detectors from the dinov3 repo,
   rule trajectory layer, generator training runs, generator decode results). Same columns and
   colours as the dinov3 page, plus 训练算力, deltas to the pinned reference line and a muted
   背景帧误报 column. */
const SORTS = {
  started: (r) => Date.parse(r.started_at) || null, round: (r) => shortRound(r), state: (r) => r.state,
  score: (r) => selScore(r), total: (r) => totalScore(r),
  elapsed: (r) => r.elapsed_seconds ?? null,
  compute: (r) => r.compute?.windows_seen ?? null,
};
function sorted(list) {
  const f = SORTS[S.sort.key] || SORTS.started, dir = S.sort.dir;
  return list.slice().sort((a, b) => {
    const x = f(a), y = f(b);
    if (x === null || x === undefined) return (y === null || y === undefined) ? 0 : 1;
    if (y === null || y === undefined) return -1;
    return dir*(typeof x === "number" ? x-y : String(x).localeCompare(String(y), "zh-CN"));
  });
}

function bestBlock(group) {
  const b = group.best;
  if (!b) return `<p class="muted">本组尚无评测结果。</p>`;
  const byTotal = b.by === "total";
  return `<div class="best">
    <div><label>${byTotal ? "本组总分最低（测试集）" : "本组选模分最低（验证集 · 测试集未打开）"}</label><b>${esc(b.run)}${b.at ? ` · ${esc(b.at)}` : ""}</b>
      <small>${esc(shortRound(runById(b.run) || {id: b.run}))}</small></div>
    ${byTotal
      ? `<div><label>总分 · 测试</label>${kTotal(b.score)}<small>该实验被选中处的选模分 ${b.validation ? kSel(b.validation.score) : "—"}（验证集，另一套数据）</small></div>
         ${SOURCES.map(([k, l]) => `<div><label>${l}（测试）</label><b>${pair(b.test?.sources?.[k])}</b><small>误检 / 漏检 · 和总分同一测试集</small></div>`).join("")}`
      : `<div><label>选模分 · 验证</label>${kSel(b.score)}<small>总分：测试集未打开 / locked</small></div>
         ${SOURCES.map(([k, l]) => `<div><label>${l}（验证）</label><b>${pair(b.validation?.sources?.[k])}</b><small>误检 / 漏检 · 和选模分同一验证集</small></div>`).join("")}`}
  </div>`;
}

function statusSub(run) {
  const b = run.branches?.[0] || {};
  if (run.kind === "result") return "";
  return `<small>${b.cycles_done ?? 0}/${b.cycles_target ?? "?"} ${isGen(run) ? "次评估" : "epoch"}${isGen(run) ? ` · ${num(b.step)}/${num(b.target)} 步` : ""}</small>`;
}

function runRow(run, ref, scope) {
  const t = run.total, v = run.sel, R = REF(), isRef = R && R.run === run.id;
  const diff = differences(run, ref);
  const cond = `<small class="facts-inline">${esc(condLine(run))}</small>
      ${run.kind === "result" ? (run.provenance ? `<small class="facts-inline">来源：${esc(run.provenance)}</small>` : "")
        : ref ? (diff.length ? `<span class="diff">与 ${esc(ref.id)} 不同：${esc(diff.join("、"))}</span>` : `<span class="same">与 ${esc(ref.id)} 条件一致</span>`) : `<span class="same">本组参照</span>`}`;
  const h = scope === "验证集" ? v : t;
  const selSub = v ? (v.at || "") : run.state === "运行中" ? "训练中" : isDet(run) ? "无锁定评测" : "无评估";
  return `<tr class="row ${isRef ? "refrow" : ""}" data-run="${esc(run.id)}" tabindex="0">
    <td><b>${esc(shortRound(run))}</b>${isRef ? ` <span class="tag ref">参照线</span>` : ""}<small>${esc(run.id)} · ${esc(run.kind === "generator" ? "本仓库训练日志" : run.kind === "result" ? "结果登记" : (run.live ? "dinov3 实时记录" : "dinov3 归档记录"))}</small></td>
    <td>${time(run.started_at)}</td>
    <td>${stateTag(run)}${statusSub(run)}</td>
    <td>${cond}</td>
    <td class="compute">${computeLines(run).map((x, i) => i ? `<small>${esc(x)}</small>` : esc(x)).join("")}</td>
    <td class="num" data-metric="score">${v ? kSel(v.score) : "—"}${v && !isRef ? delta(v.score, R?.sel) : ""}<small>${esc(selSub)}</small></td>
    <td class="num" data-metric="total">${t ? kTotal(t.score) + (isRef ? "" : delta(t.score, R?.total)) : `—<small>测试集未打开 / locked</small>`}</td>
    ${sourceCells(h, scope)}
    <td class="num">${dur(run.elapsed_seconds)}</td>
    <td class="num muted" data-metric="bg">${pct(h?.background_fpr)}</td>
  </tr>`;
}

function tableHead(scope, sortable = true) {
  const th = (key, label, cls = "") => !sortable || !key ? `<th class="${cls}">${label}</th>`
    : `<th class="${cls} sortable" data-sort="${key}">${label}${S.sort.key === key ? `<span class="sort" title="当前排序">${S.sort.dir < 0 ? "▼" : "▲"}</span>` : ""}</th>`;
  return `<thead><tr>${th("round", "实验")}${th("started", "启动（UTC+8）")}${th("state", "状态")}
    <th>训练条件</th>${th("compute", "训练算力<small>更新 × batch · 见过的窗口 · 墙钟 · GPU</small>")}${th("score", `<span class="k-sel">选模分</span><small>验证集 · 被选中的 epoch/step · Δ 对参照线</small>`, "num")}${th("total", `<span class="k-total">总分</span><small>测试集 · Δ 对参照线</small>`, "num")}${sourceHead(scope)}${th("elapsed", "用时", "num")}<th class="num muted">背景帧误报<small>${scope} · 参考</small></th></tr></thead>`;
}

function groupBlock(group, scope) {
  const ref = (group.runs || []).filter((r) => r.state === "完成" && r.kind !== "result")
    .sort((a, b) => Date.parse(a.started_at)-Date.parse(b.started_at))[0] || null;
  return `<div class="panel group">
    <div class="title"><h2>${esc(group.label)}</h2><span class="tag ok">${esc(group.tag || "同一评测契约 · 可横向比较")}</span></div>
    <p class="note">${esc(group.data_label || "")}${group.note ? " · " + esc(group.note) : ""}</p>
    ${bestBlock(group)}
    <div class="table-wrap"><table>${tableHead(scope)}
      <tbody>${sorted(group.runs || []).map((r) => runRow(r, r === ref || r.kind === "result" ? null : referenceOf(r), scope)).join("")
        || `<tr><td colspan="13" class="muted">本组暂无记录</td></tr>`}</tbody></table></div>
  </div>`;
}

function refPanel(scope) {
  const R = REF(), run = R && runById(R.run);
  if (!run) return "";
  return `<div class="panel refline"><div class="title"><h2>参照线</h2><small>${esc(R.label || R.run)}</small></div>
    <div class="table-wrap"><table>${tableHead(scope, false)}
      <tbody>${runRow(run, null, scope)}</tbody></table></div>
    <p class="note">其余各行 <span class="k-sel">选模分</span> / <span class="k-total">总分</span> 下方的
      <span class="delta good">−x pp</span> / <span class="delta bad">+x pp</span> 为相对这一行的差（百分点；更低 = 更好，绿；更高 = 更差，红）。</p></div>`;
}

function renderHistory() {
  const groups = S.data.groups || [], scope = S.srcScope;
  const src = S.data.sources_of_truth || {};
  $("page-history").innerHTML = `<div class="panel">${legend()}<p class="note">${esc(metricText())}</p>
    <p class="note">检测器各行直接读取 <code>${esc(src.dinov3_repo || "")}</code> 的 run 目录，由其 <code>${esc(src.dinov3_server || "")}</code> 与 <code>${esc(src.protocol || "")}</code> 计算，
      数值与该仓库看板一致；生成器各行的选模分取自训练日志中按同一验证集与公式算出的评估；轨迹层与解码结果登记在 <code>${esc(src.results_file || "")}</code>。</p>
    <div class="controls scopebar"><span class="muted">各数据源列：</span>
      ${["测试集", "验证集"].map((s) => `<button type="button" class="scope-pick ${s === scope ? "on" : ""}" data-scope="${s}">${s}</button>`).join("")}
      <small class="muted">${esc(SCOPE_HINT)}；测试集未打开的行在「测试集」视图中为 —。</small></div></div>`
    + refPanel(scope) + groups.map((g) => groupBlock(g, scope)).join("");
  $("page-history").querySelectorAll("th[data-sort]").forEach((th) => th.addEventListener("click", () => {
    const key = th.dataset.sort;
    S.sort = S.sort.key === key ? {key, dir: -S.sort.dir} : {key, dir: key === "started" ? -1 : 1};
    renderHistory();
  }));
  $("page-history").querySelectorAll(".scope-pick").forEach((b) => b.addEventListener("click", () => {
    S.srcScope = b.dataset.scope; renderHistory();
  }));
  $("page-history").querySelectorAll("tr.row").forEach((tr) => {
    const go = () => { location.hash = `#/detail/${encodeURIComponent(tr.dataset.run)}`; };
    tr.addEventListener("click", go);
    tr.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });
  });
}
