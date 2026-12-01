"""Read a run's ``events.jsonl`` without loading every event: probe comparison + run summary.

  python scripts/run_report.py runs/probe_half_0 runs/probe_half_1
  python scripts/run_report.py runs/shuttle_flow_v1 --every 4000

Prints, per run, the smoothed MMA loss at fixed step marks (same step marks for every run,
so two probes started at the same moment are read at identical numbers of windows -- a fixed
per-window cost, never per-unit-time: run walls and machine load differ between runs), the
break-even points of tuned-then-shrunk feature sizes (run x2 larger -> exp-4 decay: section
length must double to stay worth it), cycle ends and the 选模分 / 总分 if evaluation ran.
"""
import json
import sys
from pathlib import Path


def load(run, stride=10):
    """``[(step, smoothed_loss, velocity_loss, samples_per_second)]`` at ``stride`` steps."""
    out, keep = [], set()
    for line in (Path(run) / "events.jsonl").open():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        step = e.get("step")
        if e.get("kind") == "train_progress" and isinstance(step, int) and step % stride == 0:
            keep.add(step)
            out.append((step, e.get("loss"), e.get("velocity_loss"), e.get("samples_per_second")))
        elif e.get("kind") == "cycle_complete":
            out.append(("cycle", step, e.get("train_loss"), e.get("selection_score"),
                        e.get("total_score")))
    seen, dedup = set(), []
    for row in reversed(out):
        if row[0] == "cycle":
            dedup.append(row)
        elif row[0] not in seen:
            seen.add(row[0])
            dedup.append(row)
    return list(reversed(dedup))


def report(runs, stride=4000):
    """Side-by-side view at the same step marks (window counts), Google "same wall-to-wall"."""
    rows = {run: dict((r[0], r) for r in load(run)) for run in runs}
    marks = sorted({m for table in rows.values() for m in table if isinstance(m, int)})
    print(f"{'step':>8} " + " ".join(f"{Path(r).name:>22}" for r in runs))
    shown, last = 0, {r: None for r in runs}
    for mark in marks:
        if mark - shown < stride and mark != marks[-1]:
            continue
        shown = mark
        cells = []
        for run in runs:
            row = rows[run].get(mark) or last[run]
            last[run] = row
            cells.append(f"{row[1]:11.5f} v={row[2]:8.4f}" if row else f"{'-':>22}")
        print(f"{mark:>8} " + " ".join(f"{c:>22}" for c in cells))
    for run in runs:
        for row in rows[run].values():
            if row[0] == "cycle":
                print(f"{Path(run).name}: cycle end step {row[1]} loss {row[2]} "
                      f"选模分 {row[3]} 总分 {row[4]}")


def main():
    args = sys.argv[1:]
    if not args:
        raise SystemExit(__doc__)
    stride = 4000
    if "--every" in args:
        stride = int(args[args.index("--every") + 1])
        args = [a for a in args if a != "--every" and a != str(stride)]
    report(args, stride)


if __name__ == "__main__":
    main()
