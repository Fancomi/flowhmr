"""Read-only dashboard for this repo, aligned with the dinov3 repo's dashboard (scripts/dashboard.sh, :8010).

Detector runs are READ IN PLACE from the dinov3 repo (default ../sport360_tracknetv5_dinov3): its
scripts/dashboard_server.py is imported read-only (no bytecode written) and its own Store /
summarize / locked_metrics produce every detector number, so 选模分 / 总分 / per-source values are the
same objects its page shows. Nothing is copied from that repo.

Added next to them, from this repo (read only):
  * generator runs runs/gen_*/ (args.json + log.jsonl; 总分 only if <run>/evaluation/comparison.json
    exists, same schema as dinov3's comparison.json),
  * runs/dashboard_results.json: decoded / post-processed results (rule trajectory layer, vote decodes).

Every run gets the same normalized fields: kind, sel {score, sources, multi, background_fpr, at},
total (same or null = 测试集未打开), compute (训练算力). The page is the dinov3 frontend, copied to
dashboard/ and adapted. Never loads weights, never runs inference, never writes outside runs/dashboard/.
"""
import sys
sys.dont_write_bytecode = True  # importing the dinov3 modules must not create __pycache__ there

import argparse
import glob
import importlib.util
import json
import os
import threading
import time
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT/"dashboard"
STATIC_SCRIPTS = ("core.js", "chart.js", "current.js", "history.js", "detail.js", "main.js")
SETTINGS = json.loads((ROOT/"configs/dashboard.json").read_text(encoding="utf-8"))
DINO_ROOT = Path(os.environ.get("DINOV3_REPO") or (ROOT/SETTINGS["dinov3_repo"])).resolve()


def load_dinov3_server():
    """Import <dinov3>/scripts/dashboard_server.py under a private name (it inserts its own scripts/
    into sys.path and imports its protocol.py). Its paths derive from its own __file__, not the cwd."""
    path = DINO_ROOT/"scripts/dashboard_server.py"
    spec = importlib.util.spec_from_file_location("dinov3_dashboard_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert Path(module.ROOT).resolve() == DINO_ROOT, (module.ROOT, DINO_ROOT)
    return module


D = load_dinov3_server()
P = D.P  # the dinov3 repo's protocol.py: the only definition of 选模分 / 总分
GEN_FILES = ("args.json", "log.jsonl", "stdout.log", "evaluation/comparison.json")
LOCK = threading.RLock()
DETECTORS = {}          # path -> D.Store
GEN_CACHE = {}          # path -> (key, parsed)
PUBLISHED = {"dashboard": None}
COLLECTOR = {"started_at": None, "last_attempt_at": None, "last_success_at": None,
             "error": None, "poll_seconds": SETTINGS["poll_seconds"]}
STOP = threading.Event()
GROUP_KEYS = {g["key"]: g for g in SETTINGS["groups"]}
GROUP_BY_LABEL = {g["label"]: g["key"] for g in SETTINGS["groups"]}
GROUP_BY_LABEL.update({"规则轨迹层": "track_layer", "生成器解码结果": "gen_decode"})


def utc():
    return datetime.now(timezone.utc).isoformat()


def iso(timestamp):
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


def rel(path):
    """Path relative to this repo; the dinov3 repo shows as ../sport360_tracknetv5_dinov3/..."""
    resolved = Path(path).resolve()
    for base, prefix in ((ROOT, ""), (ROOT.parent, "../")):
        try:
            return prefix+resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return str(path)


def background_fpr(sources):
    """Pooled background-frame false-alarm rate over the three sources (needs per-source counts)."""
    neg = hit = 0
    for value in (sources or {}).values():
        counts = (value or {}).get("counts")
        if not counts:
            return None
        neg += counts.get("negative_frames", 0)
        hit += counts.get("background_fp_frames", 0)
    return hit/neg if neg else None


def scored(summary, at=None, mode=None):
    """Normalized {score, sources, multi, background_fpr, at, mode} of a protocol summary()."""
    if not summary:
        return None
    return {"score": summary["score"], "sources": summary.get("sources"), "multi": summary.get("multi"),
            "background_fpr": background_fpr(summary.get("sources")), "at": at, "mode": mode,
            "shares": summary.get("shares")}


# ---------------------------------------------------------------- detectors (dinov3 repo, read only)

def discover_detectors():
    for spec in D.SETTINGS["run_roots"]:
        base = D.ROOT/spec["path"]
        for path in sorted(base.iterdir()) if base.is_dir() else []:
            # Same rule as the dinov3 collector: a run id appears once, the live runs/ copy wins.
            if (not path.is_dir() or path.name.startswith(("_", ".")) or
                    any(s.id == path.name for s in DETECTORS.values()) or
                    not ((path/"events.jsonl").exists() or (path/"config.json").exists())):
                continue
            DETECTORS[str(path)] = D.Store(path, "dinov3 仓库 · "+spec["origin"], spec["live"])
    for key, store in list(DETECTORS.items()):
        if not store.root.is_dir():
            del DETECTORS[key]


def detector_run(store, now):
    store.refresh()
    run = D.summarize(store, now)
    run["locked"] = D.locked_metrics(store.root)
    run["evaluation_status"] = D.evaluation_status(store.root)
    if run["locked"] and run["locked"].get("dataset_id"):
        run["group"] = run["locked"]["dataset_id"]
    run["contract_group"] = run["group"]
    run["contract_group_label"] = D.SETTINGS["groups"].get(run["group"], {}).get("label", run["group"])
    run["group"] = "detector"
    run["kind"] = "detector"
    run["path"] = rel(store.root)
    for artifact in run["artifacts"]:
        artifact["path"] = rel(store.root/artifact["name"])
    run["conditions"]["kind"] = "detector"
    locked = run["locked"]
    if locked:
        e = locked["selected_epoch"]
        run["sel"] = scored(locked["epochs"].get(str(e)), at=f"epoch {e}")
        run["total"] = scored(locked["test"], at=f"epoch {e}")
    else:
        run["sel"] = run["total"] = None
    c, b = run["conditions"], (run["branches"] or [{}])[0]
    done = b.get("cycles_done") or 0
    run["compute"] = {
        "kind": "detector", "updates": b.get("step"), "updates_target": c.get("updates_target"),
        "batch": c.get("batch_size"), "effective_batch": c.get("effective_batch"),
        "windows_seen": (c.get("epoch_samples") or 0)*done or None,
        "frames_per_window": 3, "epochs_done": done, "epochs": c.get("cycles"),
        "wall_hours": run["elapsed_seconds"]/3600 if run.get("elapsed_seconds") else None,
        "gpu": c.get("gpu"), "params_M": None}
    return run


# ---------------------------------------------------------------- generator runs (this repo)

def read_jsonl(path):
    rows = []
    with open(path, "rb") as handle:
        data = handle.read()
    end = data.rfind(b"\n")
    for line in data[:end+1].splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return rows


def as_bool(v):
    return str(v).lower() in ("true", "1", "yes")


def read_comparison(root):
    """<run>/evaluation/comparison.json in the dinov3 schema (contract.protocol, selected_epoch,
    tests {split: metrics with counts}, optional total) -> locked test summary, or None."""
    path = Path(root)/"evaluation/comparison.json"
    try:
        comparison = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    if comparison.get("contract", {}).get("protocol") != P.PROTOCOL:
        return None
    computed = P.total_score(comparison["tests"])
    test = comparison.get("total") or computed
    test["sources"] = computed["sources"]
    return {"test": test, "selected_epoch": comparison.get("selected_epoch"), "source": rel(path),
            "at": comparison.get("at"),
            "by_split": {s: {k: v.get(k) for k in ("fdr", "miss", "f1", "tp", "fp", "fn", "balls")}
                         for s, v in comparison["tests"].items()},
            "record_mismatch": bool(comparison.get("total")) and
            abs(computed["score"]-comparison["total"]["score"]) > 1e-12}


def generator_run(root, now):
    root = Path(root)
    log, argf = root/"log.jsonl", root/"args.json"
    stat = log.stat()
    key = (stat.st_mtime_ns, stat.st_size, argf.stat().st_mtime_ns)
    cached = GEN_CACHE.get(str(root))
    if not cached or cached[0] != key:
        cached = (key, json.loads(argf.read_text()), read_jsonl(log))
        GEN_CACHE[str(root)] = cached
    _, args, rows = cached
    head = next((r for r in rows if "train_windows" in r), {})
    trains = [r for r in rows if "loss" in r and "step" in r]
    evals = [r for r in rows if "val" in r]
    steps, batch, length = int(args["steps"]), int(args["batch"]), int(args["length"])
    eval_every = int(args.get("eval_every") or 0)
    last_step = trains[-1]["step"] if trains else 0
    minutes = trains[-1].get("min") if trains else None
    age = max(0., now-stat.st_mtime)
    if last_step >= steps:
        state = stage = "完成"
    elif age < SETTINGS["generator_stale_seconds"]:
        state, stage = "运行中", "训练"
    else:
        state, stage = "中断", "已停止"
    mode = "ptr" if any("ptr" in e["val"] for e in evals) else "snap"
    curve, alarms = [], []
    for e in evals:
        v = e["val"].get(mode)
        if not v:
            continue
        sources = {k: {kk: v[k].get(kk) for kk in ("fdr", "miss", "tp")} for k, _ in P.SOURCES}
        check = sum(s["fdr"]+s["miss"] for s in sources.values())/len(sources)
        if abs(check-v["score"]) > 1e-9:
            alarms.append({"source": "log.jsonl", "error": f"step {e['step']} {mode} score {v['score']} "
                           f"≠ 三源 (fdr+miss) 平均 {check}", "first_at": iso(stat.st_mtime), "count": 1})
        curve.append({"time": None, "step": e["step"], "cycle": e["step"], "score": v["score"],
                      "sources": sources, "multi": None, "shares": None,
                      "modes": {m: x.get("score") for m, x in e["val"].items()}})
    best = min(curve, key=lambda x: (x["score"], x["step"])) if curve else None
    sel = {"score": best["score"], "sources": best["sources"], "multi": None, "background_fpr": None,
           "at": f"step {best['step']} · {mode}", "mode": mode, "step": best["step"]} if best else None
    locked = read_comparison(root)
    total = scored(locked["test"], at=f"step {locked['selected_epoch']}") if locked else None
    # Training curve rows in the dinov3 layout: [step, minutes, loss, lr, windows/s, epoch, time, interval loss]
    train_rows, prev = [], None
    for r in trains:
        wps = None
        if prev and r.get("min") is not None and prev.get("min") is not None and r["min"] > prev["min"]:
            wps = (r["step"]-prev["step"])*batch/((r["min"]-prev["min"])*60)
        train_rows.append([r["step"], r.get("min"), r["loss"], r.get("lr"), wps, 0, None, r["loss"]])
        prev = r
    recent = [x for x in train_rows[-12:] if x[4]]
    throughput = sum(x[4] for x in recent)/len(recent) if recent else None
    eta = None
    if state == "运行中" and throughput:
        secs = (steps-last_step)*batch/throughput
        eta = {"seconds": secs, "train_seconds": secs, "validation_seconds": None, "saving_seconds": None,
               "complete": False, "basis": f"近 12 条记录平均 {throughput:.1f} 窗口/秒 × 剩余 {steps-last_step} 步；未计评估",
               "updated_at": iso(stat.st_mtime)}
    started = iso(argf.stat().st_mtime)
    pointer = as_bool(args.get("pointer"))
    overfit = as_bool(args.get("overfit"))
    note = (f"训练 {args.get('train_splits')} · {head.get('clips', '—')} clips · {head.get('train_windows', '—')} 训练窗口"
            f"{' · 过拟合检查（训练集即验证集，选模分不可比）' if overfit else ''}"
            f"{'' if curve else ' · 日志无评估行'}")
    artifacts = []
    for p in sorted(root.glob("*.pt")):
        st = p.stat()
        artifacts.append({"name": p.name, "path": rel(p), "bytes": st.st_size, "modified_at": iso(st.st_mtime),
                          "sha256": None, "role": {"last.pt": "最近一次", "best_ptr.pt": "best (ptr)",
                                                   "best_snap.pt": "best (snap)", "best_raw.pt": "best (raw)"}
                          .get(p.name, "step 快照" if p.name.startswith("step") else p.name)})
    windows = last_step*batch
    conditions = {
        "kind": "generator", "train_splits": args.get("train_splits"), "clips": head.get("clips"),
        "train_windows": head.get("train_windows"), "steps": steps, "batch": batch, "length": length,
        "lr": float(args["lr"]), "wd": args.get("wd"), "warmup": args.get("warmup"), "eval_every": eval_every,
        "sample_steps": args.get("sample_steps"), "drop": args.get("drop"), "dim": int(args["dim"]),
        "n_double": int(args["n_double"]), "n_single": int(args["n_single"]), "slots": int(args["slots"]),
        "pointer": pointer, "ptr_w": args.get("ptr_w"), "partial_mask": as_bool(args.get("partial_mask")),
        "overfit": overfit, "seed": args.get("seed"), "params_M": head.get("params_M"),
        "updates_target": steps, "cycles": (steps//eval_every) if eval_every else None,
        "effective_batch": batch, "gpu": None}
    return {
        "id": root.name, "kind": "generator",
        "round": f"生成器 · dim {conditions['dim']} · {conditions['n_double']}+{conditions['n_single']} 层 · "
                 f"slots {conditions['slots']}{' · pointer' if pointer else ''} · L{length}",
        "note": note, "group": "generator", "origin": "本仓库 runs/", "live": True, "path": rel(root),
        "state": state, "stage": stage, "evaluating": None, "started_at": started,
        "last_report_at": iso(stat.st_mtime), "last_progress_at": iso(stat.st_mtime),
        "report_age_seconds": age, "progress_age_seconds": age,
        "stale_threshold_seconds": SETTINGS["generator_stale_seconds"],
        "elapsed_seconds": minutes*60 if minutes is not None else None,
        "dataset": {"id": None, "label": note},
        "conditions": conditions,
        "branches": [{"id": "main", "label": None, "target": steps, "step": last_step, "cycle": len(curve),
                      "cycles_done": len(curve), "cycles_target": conditions["cycles"], "started": True}],
        "stage_durations": {"训练（含评估）": minutes*60} if minutes else {},
        "throughput_windows_per_second": throughput, "eta": eta, "alarms": alarms, "artifacts": artifacts,
        "cycle_loss": [], "curves": {"train": {"main": train_rows}, "eval": curve},
        "logs": [], "files": [n for n in GEN_FILES if (root/n).exists()], "config": args,
        "locked": None, "evaluation_status": None, "test_record": locked,
        "sel": sel, "total": total, "decode_mode": mode,
        "compute": {"kind": "generator", "updates": last_step, "updates_target": steps, "batch": batch,
                    "effective_batch": batch, "windows_seen": windows, "frames_seen": windows*length,
                    "length": length, "wall_minutes": minutes, "wall_hours": minutes/60 if minutes else None,
                    "gpu": None, "params_M": head.get("params_M")},
    }


# ---------------------------------------------------------------- extra results (runs/dashboard_results.json)

def result_runs():
    path = ROOT/SETTINGS["results_file"]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], []
    except (OSError, ValueError) as exc:
        return [], [{"run": "dashboard_results.json", "source": rel(path), "error": f"读取失败：{exc}",
                     "first_at": utc(), "count": 1}]
    out = []
    for e in data.get("entries", []):
        def norm(block):
            if not block:
                return None
            return {"score": block["score"], "sources": block.get("sources"), "multi": block.get("multi"),
                    "background_fpr": block.get("background_fpr"), "at": block.get("at")}
        group = GROUP_BY_LABEL.get(e.get("group"), e.get("group") if e.get("group") in GROUP_KEYS else "gen_decode")
        out.append({
            "id": e["id"], "kind": "result", "round": e.get("label") or e["id"], "note": e.get("note"),
            "group": group, "origin": rel(path), "live": False, "path": rel(path), "state": "完成",
            "stage": "结果记录", "started_at": e.get("at"), "elapsed_seconds": None,
            "conditions": {"kind": "result", **(e.get("conditions") or {})}, "branches": [],
            "curves": {"train": {}, "eval": []}, "artifacts": [], "alarms": [], "logs": [],
            "files": ["dashboard_results.json"], "locked": None,
            "sel": norm(e.get("selection")), "total": norm(e.get("test")),
            "baseline": e.get("baseline"), "base_run": e.get("base_run"), "provenance": e.get("provenance"),
            "compute": {"kind": "result", "text": e.get("compute")}})
    return out, []


# ---------------------------------------------------------------- page payload

def best_in_group(members):
    tested = [r for r in members if r.get("total")]
    pool, key = (tested, "total") if tested else ([r for r in members if r.get("sel")], "sel")
    if not pool:
        return None
    r = min(pool, key=lambda r: r[key]["score"])
    return {"run": r["id"], "round": r["round"], "by": key, "score": r[key]["score"], "at": r[key].get("at"),
            "test": r.get("total"), "validation": r.get("sel")}


def dashboard():
    now = time.time()
    runs, alarms = [], []
    for store in list(DETECTORS.values()):
        runs.append(detector_run(store, now))
    for path in sorted(glob.glob(str(ROOT/SETTINGS["generator_glob"]))):
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "log.jsonl")) \
                and os.path.exists(os.path.join(path, "args.json")):
            try:
                runs.append(generator_run(path, now))
            except Exception as exc:  # one broken run must not hide the others
                alarms.append({"run": os.path.basename(path), "source": "generator", "error": repr(exc),
                               "first_at": utc(), "count": 1})
    extra, errors = result_runs()
    runs += extra
    alarms += errors
    ref = next((r for r in runs if r["id"] == SETTINGS["reference_run"]), None)
    groups = []
    for spec in SETTINGS["groups"]:
        members = [r for r in runs if r["group"] == spec["key"]]
        members.sort(key=lambda r: r.get("started_at") or "", reverse=True)
        groups.append({"key": spec["key"], "label": spec["label"], "tag": spec.get("tag"),
                       "data_label": spec.get("data_label"), "note": spec.get("note"),
                       "comparable": True, "runs": members, "best": best_in_group(members)})
    training = sorted((r for r in runs if r["state"] == "运行中"), key=lambda r: r.get("started_at") or "")
    if training:
        picks = training
    else:
        ranked = sorted((r for r in runs if r.get("total") and r["kind"] != "result"),
                        key=lambda r: r["total"]["score"])[:SETTINGS.get("recent_runs", 4)]
        picks = ([ref] if ref else [])+[r for r in ranked if r is not ref]
    alarms += [{"run": r["id"], **a} for r in runs for a in r.get("alarms", [])]
    return {"served_at": utc(), "collector": collector_state(), "timezone": SETTINGS["timezone_label"],
            "contract": {**P.CONTRACT, "description": P.DESCRIPTION, "split_labels": P.SPLIT_LABELS},
            "sources_of_truth": {"dinov3_repo": rel(DINO_ROOT), "dinov3_server": rel(DINO_ROOT/"scripts/dashboard_server.py"),
                                 "protocol": rel(DINO_ROOT/"scripts/protocol.py"),
                                 "results_file": SETTINGS["results_file"]},
            "reference": {"run": ref["id"], "round": ref["round"], "label": SETTINGS.get("reference_label"),
                          "sel": (ref.get("sel") or {}).get("score"), "total": (ref.get("total") or {}).get("score"),
                          "at": (ref.get("sel") or {}).get("at")} if ref else None,
            "groups": groups, "runs": runs, "current_run": picks[0]["id"] if picks else None,
            "current_runs": [r["id"] for r in picks], "alarms": alarms, "monitor": D.monitor_block()}


def collector_state():
    state = dict(COLLECTOR)
    last = state["last_success_at"]
    state["age_seconds"] = None if last is None else max(0., time.time()-datetime.fromisoformat(last).timestamp())
    state["stale"] = state["age_seconds"] is None or state["age_seconds"] > 4*SETTINGS["poll_seconds"]
    return state


def collect_once(discovered_at):
    if time.monotonic()-discovered_at > 15:
        discover_detectors()
        discovered_at = time.monotonic()
    value = json.loads(json.dumps(dashboard(), allow_nan=False))
    with LOCK:
        PUBLISHED["dashboard"] = value
        COLLECTOR.update(last_success_at=utc(), error=None)
    return discovered_at


def collector():
    discovered_at = -1e9
    while not STOP.is_set():
        COLLECTOR["last_attempt_at"] = utc()
        try:
            discovered_at = collect_once(discovered_at)
        except Exception as exc:
            with LOCK:
                COLLECTOR["error"] = f"{type(exc).__name__}: {exc}"
            print(traceback.format_exc(), flush=True)
        STOP.wait(SETTINGS["poll_seconds"])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, kind="application/json; charset=utf-8", status=200):
        if not isinstance(body, bytes):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def payload(self, value, status=200):
        return self.send(json.dumps(value, ensure_ascii=False, allow_nan=False), status=status)

    def file_path(self, run_id, name):
        store = next((s for s in DETECTORS.values() if s.id == run_id), None)
        if store is not None:
            return store.root/name if name in D.VIEWABLE else None
        if name == "dashboard_results.json":
            return ROOT/SETTINGS["results_file"]
        for path in glob.glob(str(ROOT/SETTINGS["generator_glob"])):
            if os.path.basename(path) == run_id and name in GEN_FILES:
                return Path(path)/name
        return None

    def do_GET(self):
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/health":
            return self.payload({"service": "shuttle-dashboard", "collector": collector_state()})
        if url.path == "/api/dashboard":
            with LOCK:
                value = PUBLISHED["dashboard"]
            if value is None:
                return self.payload({"error": "采集器尚未完成首次读取", "collector": collector_state()}, 503)
            return self.payload(value)
        if url.path == "/api/file":
            path = self.file_path(query.get("id"), query.get("name", ""))
            if path is None:
                return self.payload({"error": "不允许读取该文件"}, 404)
            if not path.exists():
                return self.payload({"error": "尚未产出"}, 404)
            data = path.read_bytes()
            if len(data) > 8*1024*1024:
                data = b"[only the last 8 MiB shown]\n"+data[-8*1024*1024:]
            return self.send(data, "text/plain; charset=utf-8")
        files = {"/": ("index.html", "text/html"), "/style.css": ("style.css", "text/css")}
        files.update({f"/{name}": (name, "text/javascript") for name in STATIC_SCRIPTS})
        if url.path not in files:
            return self.send("Not found", "text/plain; charset=utf-8", 404)
        name, kind = files[url.path]
        return self.send((STATIC/name).read_bytes(), kind+"; charset=utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=SETTINGS.get("host", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=SETTINGS["port"])
    parser.add_argument("--once", action="store_true", help="collect once, print JSON, exit")
    args = parser.parse_args()
    COLLECTOR["started_at"] = utc()
    if args.once:
        collect_once(-1e9)
        print(json.dumps(PUBLISHED["dashboard"], ensure_ascii=False, indent=1))
        return
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    threading.Thread(target=collector, daemon=True).start()
    print(f"shuttle dashboard http://{args.host}:{args.port}  (dinov3 runs from {DINO_ROOT})", flush=True)
    try:
        server.serve_forever()
    finally:
        STOP.set()
        server.server_close()


if __name__ == "__main__":
    main()
