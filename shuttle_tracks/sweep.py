"""Sweep the trajectory settings on cached detector rows: pick on validation, report on test.

  python -m shuttle_tracks.sweep --rows runs/rows            # released detector's cache
  python -m shuttle_tracks.sweep --rows runs/rows_muon --out runs/sweep_muon.json

Reads ``<rows>/<split>.json`` (``decode_rows`` output, as written by
``scripts/track_postprocess.py``), scores with the dinov3 worktree's own ``protocol`` and prints
the baseline / trajectory 选模分 and 总分. The test splits are only scored for the setting the
validation splits chose, so the printed test number is out-of-sample.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_DIR = Path(os.environ.get("SHUTTLE_PROTOCOL_DIR") or (
    ROOT.parent / "sport360_tracknetv5_dinov3" / "scripts"))   # see shuttle_tracks.scoring
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROTOCOL_DIR))

import protocol as P  # noqa: E402
from shuttle_tracks.layer import best_setting, clean  # noqa: E402


def load(rows_dir, split):
    return json.loads((Path(rows_dir) / f"{split}.json").read_text())


def score_table(table):
    counts = {}
    for split, rows in table.items():
        for r in rows:
            w, h = r["size"]
            sx, sy = w / P.INPUT_HW[1], h / P.INPUT_HW[0]
            P.match_frame(counts.setdefault(split, {}),
                          [[x * sx, y * sy] for x, y in r["points"]],
                          [[x * sx, y * sy] for x, y in r["balls"]], r["partial"])
    return {split: P.rates(c) for split, c in counts.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default=str(ROOT / "runs/rows"))
    parser.add_argument("--out", default=str(ROOT / "runs/sweep.json"))
    args = parser.parse_args()
    missing = [s for s in P.VALIDATION_SPLITS + P.TEST_SPLITS
               if not (Path(args.rows) / f"{s}.json").exists()]
    if missing:
        print(json.dumps({"status": "caches-missing", "rows": args.rows, "missing": missing,
                          "hint": "python scripts/track_postprocess.py --test --rows-dir "
                                  f"{args.rows}"}))
        return 2
    val = {s: load(args.rows, s) for s in P.VALIDATION_SPLITS}
    test = {s: load(args.rows, s) for s in P.TEST_SPLITS}

    def val_score(table):
        return P.summary(score_table(table), P.VALIDATION)["score"]

    base_val = val_score(val)
    setting, picked_val = best_setting(val, val_score)
    base_test = P.summary(score_table(test), P.TEST)["score"]
    gated = P.summary(score_table({s: clean(rows, setting) for s, rows in test.items()}),
                      P.TEST)["score"]
    result = {"rows": args.rows, "setting": setting,
              "validation": {"baseline": base_val, "trajectory": picked_val},
              "test": {"baseline": base_test, "trajectory": gated},
              "improved": gated < base_test}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if gated < base_test else 1


if __name__ == "__main__":
    sys.exit(main())
