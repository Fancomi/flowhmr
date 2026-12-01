/* Minimal SVG line chart drawn at the real container width (no stretched text).

   Zoom (opt.zoomId set): drag across the plot to zoom into that x range; a plain click inside an
   epoch band (between two opt.marks) zooms into that epoch; double-click or 「重置缩放」 resets.
   The zoom range lives in S.zoom[opt.zoomId], so periodic refreshes keep it. */
function lineChart(el, opt) {
  const all = (opt.series || []).map((s) => ({...s, points: (s.points || []).filter((p) => isNum(p[0]) && isNum(p[1]))}))
    .filter((s) => s.points.length);
  if (!all.length) { el.innerHTML = `<div class="empty">${esc(opt.empty || "尚无数据")}</div>`; return; }
  const zoom = opt.zoomId ? S.zoom[opt.zoomId] : null;
  const series = zoom ? all.map((s) => ({...s, points: s.points.filter((p) => p[0] >= zoom[0] && p[0] <= zoom[1])}))
    .filter((s) => s.points.length) : all;
  if (!series.length) { delete S.zoom[opt.zoomId]; return lineChart(el, opt); }
  const W = Math.max(280, el.clientWidth || 600), H = opt.height || 240, L = 58, R = 22, T = 12, B = 36;
  const log = !!opt.log;
  const xs = series.flatMap((s) => s.points.map((p) => p[0]));
  let ys = series.flatMap((s) => s.points.map((p) => p[1]));
  if (log) ys = ys.filter((v) => v > 0);
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (zoom) { [x0, x1] = zoom; } else {
    if (opt.x0 !== undefined) x0 = Math.min(x0, opt.x0);
    if (opt.x1 !== undefined) x1 = Math.max(x1, opt.x1);
  }
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  if (!log) {
    if (opt.zero) y0 = Math.min(0, y0);
    const pad = (y1-y0 || Math.abs(y1) || 1)*0.08; y0 -= opt.zero && y0 === 0 ? 0 : pad; y1 += pad;
  }
  if (y0 === y1) { y0 *= 0.9; y1 *= 1.1; }
  const ty = (v) => log ? Math.log10(v) : v, ly0 = ty(y0), ly1 = ty(y1);
  const sx = (x) => L + (x-x0)/(x1-x0)*(W-L-R);
  const sy = (y) => H-B - (ty(Math.max(y, log ? 1e-12 : -Infinity))-ly0)/(ly1-ly0)*(H-T-B);
  const fmtY = opt.yFmt || ((v) => String(v));
  const fmtX = opt.xFmt || ((v) => num(Math.round(v)));
  let yt = Array.from({length: 5}, (_, i) => y0+(y1-y0)*i/4);
  if (log) {
    yt = [];
    for (let e = Math.ceil(ly0); e <= Math.floor(ly1); e++) yt.push(10**e);
    if (yt.length < 2) yt = [10**ly0, 10**ly1];
  }
  const xt = (opt.xTicks || Array.from({length: 6}, (_, i) => x0+(x1-x0)*i/5)).filter((v) => v >= x0 && v <= x1);
  const grid = yt.map((v) => `<line x1="${L}" x2="${W-R}" y1="${sy(v)}" y2="${sy(v)}" class="grid"/>
      <text x="${L-6}" y="${sy(v)+4}" text-anchor="end">${esc(fmtY(v))}</text>`).join("")
    + xt.map((v) => `<text x="${sx(v)}" y="${H-B+15}" text-anchor="middle">${esc(fmtX(v))}</text>`).join("")
    + (opt.marks || []).filter((m) => m.x >= x0 && m.x <= x1).map((m) => `<line x1="${sx(m.x)}" x2="${sx(m.x)}" y1="${T}" y2="${H-B}" class="mark"/>
      <text x="${sx(m.x)+3}" y="${T+10}" class="mark-label">${esc(m.label)}</text>`).join("");
  const paths = series.map((s) => {
    const d = s.points.map((p, i) => `${i ? "L" : "M"}${sx(p[0]).toFixed(1)},${sy(p[1]).toFixed(1)}`).join("");
    const dots = s.markers ? s.points.map((p) => `<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="3" fill="${s.color}" opacity="${s.opacity || 1}"/>`).join("") : "";
    return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="${s.width || 1.6}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} opacity="${s.opacity || 1}"/>${dots}`;
  }).join("");
  const hint = opt.zoomId ? `<div class="zoombar">${zoom
    ? `<span>显示 ${esc(opt.xName || "")} ${esc(fmtX(x0))} – ${esc(fmtX(x1))}</span><button class="zoom-reset">重置缩放</button>`
    : `<span>拖选区域放大${(opt.marks || []).length ? "，或单击某个 epoch 区段" : ""}；双击复原</span>`}</div>` : "";
  el.innerHTML = `${hint}<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opt.title || "")}">
    ${grid}${paths}<rect class="brush" x="0" y="${T}" width="0" height="${H-B-T}" visibility="hidden"/>
    <line class="cross" x1="0" x2="0" y1="${T}" y2="${H-B}" visibility="hidden"/>
    <text x="${(L+W-R)/2}" y="${H-4}" text-anchor="middle">${esc(opt.xLabel || "")}</text></svg>
    <div class="legend">${[...new Map(series.filter((s) => !s.noLegend).map((s) => [s.name, s])).values()].map((s) => `<span><svg width="22" height="8"><line x1="1" x2="21" y1="4" y2="4" stroke="${s.color}" stroke-width="2.4" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""} opacity="${s.opacity || 1}"/></svg>${esc(s.name)}</span>`).join("")}</div>`;
  const svg = el.querySelector("svg"), cross = el.querySelector(".cross"), tip = $("tooltip");
  svg.addEventListener("mousemove", (ev) => {
    const r = svg.getBoundingClientRect(), px = ev.clientX-r.left;
    if (px < L || px > W-R) { cross.setAttribute("visibility", "hidden"); tip.hidden = true; return; }
    const xv = x0+(px-L)/(W-L-R)*(x1-x0);
    cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
    const nearest = new Map();
    series.filter((s) => !s.noTip).forEach((s) => s.points.forEach((p) => {
      const d = Math.abs(p[0]-xv), cur = nearest.get(s.name);
      if (!cur || d < cur.d) nearest.set(s.name, {d, p, color: s.color});
    }));
    const span = (x1-x0)*(opt.snapRatio ?? 0.04);
    const rows = [...nearest.entries()].filter(([, v]) => v.d <= span).map(([name, v]) =>
      `<div><span><i style="background:${v.color}"></i>${esc(name)}</span><b>${esc((opt.tipFmt || fmtY)(v.p[1]))}</b>`
      + `<small>${esc(opt.xName || "")} ${esc(fmtX(v.p[0]))}</small></div>`).join("");
    if (!rows) { tip.hidden = true; return; }
    tip.innerHTML = rows; tip.hidden = false;
    tip.style.left = Math.min(window.innerWidth-tip.offsetWidth-10, ev.clientX+14) + "px";
    tip.style.top = Math.max(6, ev.clientY-tip.offsetHeight-10) + "px";
  });
  svg.addEventListener("mouseleave", () => { cross.setAttribute("visibility", "hidden"); tip.hidden = true; });
  if (!opt.zoomId) return;
  const toX = (px) => x0+(Math.min(W-R, Math.max(L, px))-L)/(W-L-R)*(x1-x0);
  const local = (ev) => ev.clientX-svg.getBoundingClientRect().left;
  const brush = el.querySelector(".brush");
  const apply = (range) => { if (range) S.zoom[opt.zoomId] = range; else delete S.zoom[opt.zoomId]; lineChart(el, opt); };
  let start = null;
  svg.addEventListener("mousedown", (ev) => { start = local(ev); ev.preventDefault(); });
  svg.addEventListener("mousemove", (ev) => {
    if (start === null) return;
    const a = Math.max(L, Math.min(start, local(ev))), b = Math.min(W-R, Math.max(start, local(ev)));
    brush.setAttribute("x", a); brush.setAttribute("width", b-a); brush.setAttribute("visibility", "visible");
  });
  window.addEventListener("mouseup", function up(ev) {
    window.removeEventListener("mouseup", up);
    if (start === null) return;
    const a = start, b = local(ev); start = null;
    brush.setAttribute("visibility", "hidden");
    if (Math.abs(b-a) > 6) return apply([toX(Math.min(a, b)), toX(Math.max(a, b))]);
    if (ev.detail > 1) return;  // part of a double-click
    const edges = [x0, ...(opt.marks || []).map((m) => m.x).filter((x) => x > x0 && x < x1), x1];
    const xv = toX(b);
    if (edges.length < 3) return;
    const i = edges.findIndex((x, k) => k < edges.length-1 && xv >= x && xv <= edges[k+1]);
    if (i >= 0) apply([edges[i], edges[i+1]]);
  });
  svg.addEventListener("dblclick", () => apply(null));
  el.querySelector(".zoom-reset")?.addEventListener("click", () => apply(null));
}

/* TensorBoard-style debiased exponential moving average; weight 0 = raw. */
function smoothPoints(points, weight) {
  if (!weight) return points;
  let v = 0, n = 0;
  return points.map(([x, y]) => { v = weight*v+(1-weight)*y; n += 1; return [x, v/(1-weight**n)]; });
}

// Epoch boundaries as vertical guides on step axes.
function epochMarks(run) {
  if (!isDet(run)) return [];   // generators evaluate every eval_every steps, no epochs
  const per = (run.conditions?.updates_target || 0)/(run.conditions?.cycles || 1);
  return per ? Array.from({length: (run.conditions.cycles || 0)-1}, (_, i) => ({x: per*(i+1), label: `ep${i+2}`})) : [];
}

// Training-loss series. "interval" (default): exact mean loss of the windows between two log
// points, continuous across epochs, optionally EMA-smoothed (raw drawn faintly underneath).
// "epoch": the trainer's running mean since the start of the epoch (restarts at every epoch, so
// it is drawn per epoch and drops at each boundary).
function lossSeries(run, color, name) {
  const rows = Object.values(run.curves?.train || {})[0] || [];
  const x = (r) => S.axis === "time" ? r[1] : r[0];
  if (S.lossMode === "epoch") {
    const byEpoch = {};
    rows.forEach((r) => (byEpoch[r[5]] = byEpoch[r[5]] || []).push([x(r), r[2]]));
    return Object.values(byEpoch).map((points) => ({name, color, points}));
  }
  const raw = rows.filter((r) => isNum(r[7]) && r[7] > 0).map((r) => [x(r), r[7]]);
  if (!S.smooth) return [{name, color, points: raw}];
  return [{name: name+" · 原始", color, points: raw, opacity: .18, noTip: true, noLegend: true, width: 1},
          {name, color, points: smoothPoints(raw, S.smooth)}];
}

// Controls shown next to every training-loss chart.
function lossControls() {
  return `<span class="lossctl"><select class="loss-mode">
      <option value="interval" ${S.lossMode !== "epoch" ? "selected" : ""}>区间均值（连续）</option>
      <option value="epoch" ${S.lossMode === "epoch" ? "selected" : ""}>epoch 内累计均值</option></select>
    <label>平滑 <input type="range" class="loss-smooth" min="0" max="0.99" step="0.01" value="${S.smooth}" ${S.lossMode === "epoch" ? "disabled" : ""}>
    <output>${Number(S.smooth).toFixed(2)}</output></label></span>`;
}
function bindLossControls(root, redraw) {
  root.querySelector(".loss-mode")?.addEventListener("change", (e) => { S.lossMode = e.target.value; redraw(true); });
  const slider = root.querySelector(".loss-smooth");
  slider?.addEventListener("input", (e) => {
    S.smooth = Number(e.target.value);
    e.target.nextElementSibling.textContent = S.smooth.toFixed(2);
    redraw(false);
  });
}
