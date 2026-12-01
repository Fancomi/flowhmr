"""Lock a generator decode chosen on validation, then score the test splits exactly once.

  CUDA_VISIBLE_DEVICES=6 python scripts/lock_test_gen.py --ckpt runs/gen_v4_mix/step13500.pt \
      --thr 0.5 --samples 8 [--layer '{"min_len":3,"fill":0,"gate":48,"max_gap":2}']

Same discipline as the dinov3 worktree's ``evaluate.py``:
  1. ``<run>/evaluation/`` is created exclusively (a second call fails: the test is opened once);
  2. validation is re-decoded with the locked settings and recorded in ``selection.json``;
  3. ``final_test_lock.json`` (checkpoint sha256 + every decode parameter + the number of
     validation evaluations behind the choice) is written BEFORE any test inference;
  4. the sha256 is re-checked, the test splits are decoded, ``comparison.json`` is written in the
     dinov3 schema (the dashboard picks it up as 总分) together with the detector's and the
     rule track layer's test numbers on the same splits, per source.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from shuttle_gen.data import load_split  # noqa: E402
from shuttle_gen.evaluate import generate_votes, votes_to_rows  # noqa: E402
from shuttle_gen.model import ShuttleMMDiT  # noqa: E402
from shuttle_tracks.layer import clean  # noqa: E402
from shuttle_tracks.scoring import counts_for, load_protocol  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False))
    tmp.replace(path)


def metrics(P, table):
    out = {}
    for split, rows in table.items():
        c = counts_for(rows)
        out[split] = dict(P.rates(c), counts=c)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--thr", type=float, required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layer", default="", help="fixed track-layer setting (JSON) chosen on validation")
    p.add_argument("--val-evaluations", type=int, default=None,
                   help="how many validation scorings preceded this choice (recorded, see HANDOFF)")
    p.add_argument("--out", type=Path, help="default: <run>/evaluation")
    args = p.parse_args()
    P = load_protocol()
    out = args.out or args.ckpt.parent / "evaluation"
    try:
        out.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise SystemExit(f"{out} exists: the test set was already opened for this run") from None
    ck_sha = sha256(args.ckpt)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = ShuttleMMDiT(slots=int(a["slots"]), dim=int(a["dim"]), n_double=int(a["n_double"]),
                         n_single=int(a["n_single"]), pointer=True,
                         mm_band=a.get("mm_band")).cuda()
    model.load_state_dict(ck["model"])
    layer = json.loads(args.layer) if args.layer else None
    decode = {"samples": args.samples, "seed": args.seed, "thr": args.thr, "max_balls": P.MAX_BALLS,
              "length": int(a["length"]), "sample_steps": 10, "track_layer": layer}
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()

    def decode_rows(splits):
        clips = {s: load_split(a["cands"], s) for s in splits}
        rows = {}
        for s, c in clips.items():
            v = generate_votes(model, c, samples=args.samples, seed=args.seed, length=int(a["length"]))
            rows[s] = votes_to_rows(c, v, args.thr)
            if layer:
                rows[s] = clean(rows[s], layer)
        return rows

    validation = metrics(P, decode_rows(P.VALIDATION_SPLITS))
    sel = P.selection_score(validation)
    write(out / "selection.json", {"contract": P.CONTRACT, "checkpoint": str(args.ckpt),
                                   "sha256": ck_sha, "decode": decode, "validation": validation,
                                   "selection_score": sel, "at": utc()})
    write(out / "final_test_lock.json", {
        "contract": P.CONTRACT, "checkpoint": str(args.ckpt), "sha256": ck_sha, "step": ck["step"],
        "decode": decode, "selection_score": sel, "validation_evaluations": args.val_evaluations,
        "git_commit": commit, "written_before_test_inference": True, "at": utc()})
    if sha256(args.ckpt) != ck_sha:
        raise SystemExit("checkpoint changed after the lock")
    tests = metrics(P, decode_rows(P.TEST_SPLITS))
    detector = {s: json.loads((ROOT / "runs/rows" / f"{s}.json").read_text()) for s in P.TEST_SPLITS}
    refs = {"detector": P.total_score(metrics(P, detector)),
            "track_layer": P.total_score(metrics(P, {s: clean(r) for s, r in detector.items()}))}
    total = P.total_score(tests)
    worse = {name: [src for src, m in total["sources"].items()
                    if m["fdr"] + m["miss"] > ref["sources"][src]["fdr"] + ref["sources"][src]["miss"]]
             for name, ref in refs.items()}
    write(out / "comparison.json", {
        "contract": P.CONTRACT, "label": f"{args.ckpt.parent.name} step{ck['step']} vote{args.samples} "
                                         f"thr{args.thr}" + (" +layer" if layer else ""),
        "selected_epoch": ck["step"], "checkpoint": {"path": str(args.ckpt), "sha256": ck_sha},
        "decode": decode, "tests": tests, "total": total, "references": refs,
        "sources_worse_than": worse, "at": utc()})
    print(json.dumps({"选模分": sel, "总分": total["score"],
                      "detector": refs["detector"]["score"], "track_layer": refs["track_layer"]["score"],
                      "sources_worse_than": worse}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
