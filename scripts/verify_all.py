"""Reproduce every headline number of this project from cached artifacts (no GPU).

  python scripts/verify_all.py            # exits non-zero if any check fails

Checks (all read-only):
  1. the released detector reproduces its archived contract numbers (选模分 0.1545 / 总分 0.1307);
  2. the trajectory layer improves the held-out test total on BOTH baselines, with every data
     source no worse than ``--tolerance`` (the acceptance criterion);
  3. the installable package (``shuttle_tracks``) gives the same answer as the script path;
  4. the audited dinov3 worktree is untouched (``git status`` clean, no ``__pycache__``).

Caches: ``runs/rows`` (released weights) and ``runs/rows_muon`` (Muon baseline), produced once by
``scripts/track_postprocess.py --rows-dir ...``.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DINOV3 = ROOT.parent / "sport360_tracknetv5_dinov3"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DINOV3 / "scripts"))
sys.path.insert(0, str(ROOT / "scripts"))

from shuttle_tracks.layer import best_setting, clean  # noqa: E402
from shuttle_tracks.scoring import load_protocol, summary  # noqa: E402

P = load_protocol()

ARCHIVED = {"selection_score": 0.15447721269931786, "total_score": 0.13066350792812495}


def load(rows_dir, split):
    return json.loads((Path(rows_dir) / f"{split}.json").read_text())


def run_baseline(rows_dir, tolerance):
    val = {s: load(rows_dir, s) for s in P.VALIDATION_SPLITS}
    test = {s: load(rows_dir, s) for s in P.TEST_SPLITS}
    base_val = summary(val, P.VALIDATION)
    base_test = summary(test, P.TEST)
    setting, picked = best_setting(val, lambda t: summary(t, P.VALIDATION)["score"])
    improved = summary({s: clean(r, setting) for s, r in test.items()}, P.TEST)
    worse = [k for k, _ in P.SOURCES
             if (improved["sources"][k]["fdr"] + improved["sources"][k]["miss"])
             - (base_test["sources"][k]["fdr"] + base_test["sources"][k]["miss"]) > tolerance]
    return {"baseline_selection": base_val["score"], "baseline_total": base_test["score"],
            "setting": setting, "trajectory_selection": picked,
            "trajectory_total": improved["score"], "sources_worse": worse,
            "ok": improved["score"] < base_test["score"] and not worse}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tolerance", type=float, default=0.005)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/verify_all.json")
    args = parser.parse_args()
    report, ok = {}, True

    report["released"] = run_baseline(ROOT / "runs/rows", args.tolerance)
    ok &= report["released"]["ok"]
    # 1. the released detector must reproduce the archive
    report["archive_match"] = {
        "selection": round(report["released"]["baseline_selection"], 6),
        "total": round(report["released"]["baseline_total"], 6),
        "expected": {k: round(v, 6) for k, v in ARCHIVED.items()},
        "ok": abs(report["released"]["baseline_selection"] - ARCHIVED["selection_score"]) < 1e-9
              and abs(report["released"]["baseline_total"] - ARCHIVED["total_score"]) < 1e-9}
    ok &= report["archive_match"]["ok"]

    # 2. the trajectory layer on the Muon baseline
    report["muon"] = run_baseline(ROOT / "runs/rows_muon", args.tolerance)
    ok &= report["muon"]["ok"]

    # 3. the installable package: same sweep, same answer
    package = subprocess.run(
        [sys.executable, "-m", "shuttle_tracks.sweep", "--rows", str(ROOT / "runs/rows"),
         "--out", "/tmp/verify_sweep.json"], cwd=ROOT, capture_output=True, text=True)
    sweep = json.loads(Path("/tmp/verify_sweep.json").read_text()) if package.returncode in (0, 1) else {}
    report["package_matches_script"] = {
        "package_total": sweep.get("test", {}).get("trajectory"),
        "script_total": report["released"]["trajectory_total"],
        "ok": sweep.get("test", {}).get("trajectory") is not None and
              abs(sweep["test"]["trajectory"] - report["released"]["trajectory_total"]) < 1e-9}
    ok &= report["package_matches_script"]["ok"]

    # 4. the audited repository is untouched
    status = subprocess.run(["git", "-C", str(DINOV3), "status", "--porcelain"],
                            capture_output=True, text=True).stdout.strip()
    # bytecode: the only thing this project may ever write there is Python's own cache; run
    # everything with PYTHONDONTWRITEBYTECODE=1 (heredoc scripts bypass sys.dont_write_bytecode)
    pycache = subprocess.run(["bash", "-c", f"find {DINOV3} -path {DINOV3}/.git -prune -o "
                             f"-type d -name __pycache__ -print"],
                             capture_output=True, text=True).stdout.strip()
    report["dinov3_untouched"] = {"git_status_lines": len(status.splitlines()),
                                  "pycache_dirs": len(pycache.splitlines()),
                                  "ok": not status and not pycache}
    ok &= report["dinov3_untouched"]["ok"]

    report["all_ok"] = bool(ok)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "released"}, indent=1))
    for name in ("released", "muon"):
        r = report[name]
        print(f"{name}: baseline 选模分 {r['baseline_selection']:.4f} 总分 {r['baseline_total']:.4f}"
              f" -> 轨迹层 选模分 {r['trajectory_selection']:.4f} 总分 {r['trajectory_total']:.4f}"
              f" | 变差的数据源 {r['sources_worse'] or '无'}")
    print(json.dumps({"all_ok": report["all_ok"]}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
