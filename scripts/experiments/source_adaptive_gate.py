"""Per-source trajectory settings: does a source-aware gate beat one global gate?

The trajectory layer uses one setting for every clip. The three contract sources differ a lot
(Round3 现场 false detections ~13%, TrackNetV2 ~4.5%), so a per-source gate is the natural next
knob: keep only tracks that are longer (or closer) where the detector is noisy.

This is a *selection* question and is therefore answered with the same discipline as the global
setting: the per-source settings are chosen on the validation splits of each source only, and the
resulting configuration is scored once on the held-out test splits. Nothing is chosen on test.

  python scripts/source_adaptive_gate.py --rows runs/rows --out runs/source_adaptive.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DINOV3 = ROOT.parent / "sport360_tracknetv5_dinov3"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DINOV3 / "scripts"))

import protocol as P  # noqa: E402
from shuttle_tracks.layer import clean  # noqa: E402

GRID = [{"min_len": m, "fill": 0, "gate": g, "max_gap": k}
        for m, g, k in itertools.product([2, 4, 6, 8, 10], [32.0, 48.0], [2, 4])]


def load(rows_dir, split):
    return json.loads((Path(rows_dir) / f"{split}.json").read_text())


def score_splits(rows_by_split):
    counts = {}
    for split, rows in rows_by_split.items():
        c = counts.setdefault(split, {})
        for r in rows:
            w, h = r["size"]
            sx, sy = w / P.INPUT_HW[1], h / P.INPUT_HW[0]
            P.match_frame(c, [[x * sx, y * sy] for x, y in r["points"]],
                          [[x * sx, y * sy] for x, y in r["balls"]], r["partial"])
    return {split: P.rates(v) for split, v in counts.items()}


def source_score(rows_by_split, source):
    """(FDR + miss) of one source over its splits, counts pooled."""
    splits = [s for s in rows_by_split if any(s in v for v in (P.VALIDATION, P.TEST))]
    rates = score_splits(rows_by_split)
    pool = {}
    for split, r in rates.items():
        if any(split in names for names in (P.VALIDATION[source], P.TEST[source])):
            for k, v in r["counts"].items():
                pool[k] = pool.get(k, 0) + v
    p = P.rates(pool)
    return (p["fdr"] or 0) + (p["miss"] or 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", default=str(ROOT / "runs/rows"))
    parser.add_argument("--out", default=str(ROOT / "runs/source_adaptive.json"))
    args = parser.parse_args()
    val = {s: load(args.rows, s) for s in P.VALIDATION_SPLITS}
    test = {s: load(args.rows, s) for s in P.TEST_SPLITS}

    # 1) one global setting, chosen on all validation splits (the current behaviour)
    best_global, best_value = None, None
    for setting in GRID:
        v = P.summary(score_splits({s: clean(r, setting) for s, r in val.items()}),
                      P.VALIDATION)["score"]
        if best_value is None or v < best_value:
            best_global, best_value = setting, v

    # 2) one setting per source, chosen on that source's validation splits only
    per_source = {}
    for key, _ in P.SOURCES:
        best, value = None, None
        for setting in GRID:
            v = source_score({s: clean(r, setting) for s, r in val.items() if
                              s in P.VALIDATION[key]}, key)
            if value is None or v < value:
                best, value = setting, v
        per_source[key] = {"setting": best, "validation_fdr_plus_miss": value}

    # 3) held-out test: global setting vs per-source settings
    global_test = P.summary(score_splits({s: clean(r, best_global) for s, r in test.items()}),
                            P.TEST)
    adaptive_rows = {}
    for split, rows in test.items():
        owner = next(k for k, _ in P.SOURCES if split in P.TEST[k])
        adaptive_rows[split] = clean(rows, per_source[owner]["setting"])
    adaptive_test = P.summary(score_splits(adaptive_rows), P.TEST)
    base_test = P.summary(score_splits(test), P.TEST)
    result = {"rows": args.rows,
              "global": {"setting": best_global, "val_score": best_value,
                         "test_score": global_test["score"],
                         "test_sources": {k: {"fdr": v["fdr"], "miss": v["miss"]}
                                          for k, v in global_test["sources"].items()}},
              "per_source": per_source,
              "adaptive": {"test_score": adaptive_test["score"],
                           "test_sources": {k: {"fdr": v["fdr"], "miss": v["miss"]}
                                            for k, v in adaptive_test["sources"].items()}},
              "baseline_test": base_test["score"],
              "adaptive_beats_global": adaptive_test["score"] < global_test["score"]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps({k: result[k] for k in ("baseline_test", "global", "adaptive",
                                             "adaptive_beats_global")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
