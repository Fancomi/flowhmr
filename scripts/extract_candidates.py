"""Run the frozen detector once over the splits and cache candidate tokens (v2 data).

  CUDA_VISIBLE_DEVICES=6 python scripts/extract_candidates.py --splits hard_val,base_val
  -> runs/cands/<split>.json  rows (contract format, ``points`` == runs/rows when same weights)
     runs/cands/<split>.npy   float16 [rows, N_CAND, 3 + 64], same order as the json
Existing splits are skipped. After each split the contract points are compared with
runs/rows/<split>.json if it exists (must be identical).
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from shuttle_traj.detector import DINOV3, RELEASED, FrozenDetector  # noqa: E402

sys.path.insert(0, str(DINOV3 / "scripts"))
from train_experiment import Windows  # noqa: E402

from shuttle_gen.candidates import extract  # noqa: E402
from shuttle_tracks.scoring import load_protocol  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", required=True)
    parser.add_argument("--manifest", type=Path, default=DINOV3 / "configs/dataset_shuttle4_round6.json")
    parser.add_argument("--cache", type=Path, default=DINOV3 / "cache/shuttle4_round6_frames")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/cands")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--weights", type=Path, default=RELEASED,
                        help="detector checkpoint (e.g. an early cycle for less memorised "
                             "train candidates); rows are only checked for the released one")
    args = parser.parse_args()
    protocol = load_protocol()
    manifest = json.loads(args.manifest.read_text())
    detector = FrozenDetector(args.weights).cuda()
    args.out.mkdir(parents=True, exist_ok=True)
    for split in args.splits.split(","):
        if (args.out / f"{split}.npy").exists():
            print(json.dumps({"cached": split}), flush=True)
            continue
        view = protocol.scoring_view(manifest, (split,))
        dataset = Windows(view, args.cache, [split], radius=4)
        rows = extract(detector, dataset, protocol.THRESHOLD, protocol.MAX_BALLS,
                       workers=args.workers)
        cands = np.stack([r.pop("cands") for r in rows])
        info = {"split": split, "weights": str(args.weights), "rows": len(rows),
                "mean_cands": float((cands[..., 2] > 0).sum(1).mean())}
        archived = ROOT / "runs/rows" / f"{split}.json"
        if archived.exists() and args.weights == RELEASED:
            info["points_identical_to_rows"] = rows == json.loads(archived.read_text())
        np.save(args.out / f"{split}.npy", cands)
        (args.out / f"{split}.json").write_text(json.dumps(rows))
        print(json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
