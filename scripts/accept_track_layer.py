"""One-command acceptance of the trajectory layer against the contract's own splits.

Steps (all from the decoded-row caches, no GPU):
  1. reproduce the detector's contract numbers -- the baseline the layer is judged against;
  2. pick the trajectory setting on the validation splits only (选模分);
  3. score that single setting on the test splits (held out) -- the number to quote;
  4. verdict: PASS only if the held-out 总分 improves and no data source worsens by more than
     ``--tolerance``.

  bash scripts/verify.sh                      # tests + this, already wired
  python scripts/accept_track_layer.py --out runs/accept_release.json

Exit code: 0 = pass, 1 = fail, 2 = the caches are missing (decode first with
``scripts/track_postprocess.py --test --rows-dir ...``).
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shuttle_tracks.layer import best_setting, clean  # noqa: E402
from shuttle_tracks.scoring import load_protocol, summary  # noqa: E402

P = load_protocol()


def load(rows_dir, split):
    path = Path(rows_dir) / f"{split}.json"
    if not path.exists():
        raise FileNotFoundError(str(path))
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows-dir", type=Path, default=ROOT / "runs/rows")
    parser.add_argument("--tolerance", type=float, default=0.005,
                        help="a source may worsen (fdr + miss) by at most this much")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/accept.json")
    args = parser.parse_args()
    try:
        val = {s: load(args.rows_dir, s) for s in P.VALIDATION_SPLITS}
        test = {s: load(args.rows_dir, s) for s in P.TEST_SPLITS}
    except FileNotFoundError as exc:
        print(json.dumps({"status": "caches-missing", "path": str(exc),
                          "hint": "python scripts/track_postprocess.py --test --rows-dir "
                                  f"{args.rows_dir}"}))
        return 2

    base_val = summary(val, P.VALIDATION)
    base_test = summary(test, P.TEST)
    setting, picked_val = best_setting(
        val, lambda table: summary(table, P.VALIDATION)["score"])
    traj = summary({s: clean(rows, setting) for s, rows in test.items()}, P.TEST)

    sources, ok = {}, traj["score"] < base_test["score"]
    for key, label in P.SOURCES:
        before, after = base_test["sources"][key], traj["sources"][key]
        delta = (after["fdr"] + after["miss"]) - (before["fdr"] + before["miss"])
        sources[label] = {"before": {"fdr": before["fdr"], "miss": before["miss"]},
                          "after": {"fdr": after["fdr"], "miss": after["miss"]},
                          "delta": delta, "ok": delta <= args.tolerance}
        ok = ok and delta <= args.tolerance
    result = {"status": "pass" if ok else "fail", "rows_dir": str(args.rows_dir),
              "contract": P.PROTOCOL,
              "baseline": {"selection_score": base_val["score"],
                           "total_score": base_test["score"]},
              "trajectory": {"setting": setting, "selection_score": picked_val,
                             "total_score": traj["score"],
                             "total_delta": traj["score"] - base_test["score"]},
              "sources_test": sources, "tolerance": args.tolerance}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("status", "baseline", "trajectory")},
                     ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
