"""Decode a decoder's points once, cache them per split, and score with the trajectory layer.

This script only does what is unique to it: run the *decoder* (any checkpoint) over the contract
splits and write ``<rows-dir>/<split>.json``. Scoring and the trajectory filtering live in
``shuttle_tracks`` (one implementation, shared with ``shuttle_tracks.sweep`` and
``scripts/accept_track_layer.py``) -- an earlier version had three divergent copies.

  python scripts/track_postprocess.py --test --rows-dir runs/rows         # fill the cache
  python scripts/track_postprocess.py --test --rows-dir runs/rows --score # + score it

The cache is what makes the sweeps GPU-free afterwards.
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
DINOV3 = ROOT.parent / "sport360_tracknetv5_dinov3"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DINOV3 / "scripts"))     # fused_decode / model_runtime / train_experiment
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
from fused_decode import decode_rows  # noqa: E402
from model_runtime import make_model  # noqa: E402
from train_experiment import Windows  # noqa: E402

from shuttle_tracks.layer import clean  # noqa: E402
from shuttle_tracks.scoring import load_protocol  # noqa: E402

RELEASED = DINOV3 / "weights/dinov3_round6_ep6.pt"


def decode_split(protocol, model, manifest, cache, split, device):
    # protocol.scoring_view takes the parsed manifest dict, not a path
    if isinstance(manifest, (str, Path)):
        manifest = json.loads(Path(manifest).read_text())
    view = protocol.scoring_view(manifest, (split,))
    dataset = Windows(view, cache, [split], radius=4)
    return decode_rows(model=model, dataset=dataset, workers=8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path,
                        default=DINOV3 / "configs/dataset_shuttle4_round6.json")
    parser.add_argument("--cache", type=Path, default=DINOV3 / "cache/shuttle4_round6_frames")
    parser.add_argument("--splits", default="")
    parser.add_argument("--test", action="store_true",
                        help="decode the locked test splits as well")
    parser.add_argument("--weights", default=str(RELEASED),
                        help="decoder checkpoint; the cache then holds THAT checkpoint's points")
    parser.add_argument("--rows-dir", type=Path, default=ROOT / "runs/rows")
    parser.add_argument("--arch", default="dinov3_sep3",
                        choices=("dinov3_sep3", "tracknetv5"),
                        help="architecture of --weights (tracknetv5 = the original TrackNetV5 "
                             "reference checkpoint, same contract decode)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--score", action="store_true",
                        help="also print selection/total scores of plain vs trajectory layer")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/track_scores.json")
    args = parser.parse_args()
    protocol = load_protocol()
    splits = [s for s in args.splits.split(",") if s] or list(protocol.VALIDATION_SPLITS)
    if args.test:
        splits += [s for s in protocol.TEST_SPLITS if s not in splits]

    weights = Path(args.weights)
    if not weights.is_absolute():
        weights = (ROOT / weights) if (ROOT / weights).exists() else (DINOV3 / weights)
    state = torch.load(weights, map_location=args.device,
                       weights_only=str(weights).endswith("dinov3_round6_ep6.pt"))
    model = make_model(args.arch).to(args.device)
    model.load_state_dict(state.get("model", state), strict=True)
    model.eval()

    rows_dir = Path(args.rows_dir)
    rows_dir.mkdir(parents=True, exist_ok=True)
    for split in splits:
        path = rows_dir / f"{split}.json"
        if path.exists():
            print(json.dumps({"cached": split, "rows": len(json.loads(path.read_text()))}),
                  flush=True)
            continue
        rows = decode_split(protocol, model, args.manifest, args.cache, split, args.device)
        path.write_text(json.dumps(rows))
        print(json.dumps({"decoded": split, "rows": len(rows)}), flush=True)
    if not args.score:
        return 0

    from shuttle_tracks.scoring import summary
    val = {s: json.loads((rows_dir / f"{s}.json").read_text())
           for s in protocol.VALIDATION_SPLITS if (rows_dir / f"{s}.json").exists()}
    test = {s: json.loads((rows_dir / f"{s}.json").read_text())
            for s in protocol.TEST_SPLITS if (rows_dir / f"{s}.json").exists()}
    result = {"rows": str(rows_dir), "weights": str(weights)}
    if val:
        result["validation"] = {"plain": summary(val, protocol.VALIDATION)["score"],
                                "trajectory": summary({s: clean(r) for s, r in val.items()},
                                                      protocol.VALIDATION)["score"]}
    if test:
        result["test"] = {"plain": summary(test, protocol.TEST)["score"],
                          "trajectory": summary({s: clean(r) for s, r in test.items()},
                                                protocol.TEST)["score"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
