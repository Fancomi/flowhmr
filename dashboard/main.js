/* Routing, refresh loop and the always-visible header state. */
function route() {
  const [, page = "current", id] = location.hash.split("/");
  S.page = ["current", "history", "detail"].includes(page) ? page : "current";
  if (S.page === "detail" && id) S.detailRun = decodeURIComponent(id);
  document.querySelectorAll("#nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === S.page));
  document.querySelectorAll(".page").forEach((p) => { p.hidden = p.id !== "page-" + S.page; });
}

function renderHeader() {
  const c = S.data.collector || {};
  const stale = c.stale || S.error;
  $("fresh").className = stale ? "warn" : "";
  $("fresh").textContent = S.error ? `取数失败，显示 ${time(new Date(S.fetched).toISOString())} 的结果`
    : `采集 ${time(c.last_success_at, false)}（${ago(c.age_seconds)}）`;
  const alarms = S.data.alarms || [];
  $("alarms").innerHTML = alarms.slice(0, 5).map((a) => `<div class="notice warn"><b>${esc(a.run || "")} · ${esc(a.source)}</b>：${esc(String(a.error).slice(0, 300))}
    <small>${a.first_at ? "首次 " + time(a.first_at) : ""}${a.count > 1 ? ` · ${a.count} 次` : ""}</small></div>`).join("");
}

function render() {
  if (!S.data) return;
  route();
  const y = window.scrollY;
  renderHeader();
  if (S.page === "current") renderCurrent();
  else if (S.page === "history") renderHistory();
  else renderDetail();
  window.scrollTo(0, y);
}

async function load() {
  $("refresh").disabled = true;
  try {
    const res = await fetch("/api/dashboard", {cache: "no-store"});
    if (!res.ok) throw new Error("HTTP " + res.status);
    S.data = await res.json();
    S.fetched = Date.now(); S.error = null; $("banner").hidden = true;
    render();
  } catch (err) {
    S.error = err;
    $("banner").hidden = false;
    $("banner").textContent = "取数失败，保留上次成功结果：" + err.message;
    if (S.data) renderHeader();
  } finally {
    $("refresh").disabled = false;
  }
}

let timer = null;
const schedule = () => { clearInterval(timer); if ($("auto").checked) timer = setInterval(load, 5000); };
$("refresh").addEventListener("click", load);
$("auto").addEventListener("change", schedule);
window.addEventListener("hashchange", () => { window.scrollTo(0, 0); render(); });
let resizeTimer = null;
window.addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(render, 200); });
route();
load().then(schedule);
