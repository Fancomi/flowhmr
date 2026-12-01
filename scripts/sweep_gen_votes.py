"""Validation-only sweep of the multi-sample pointer vote decode (samples x vote threshold).

  python scripts/sweep_gen_votes.py --ckpt runs/gen_v1_ptr/best_ptr.pt --samples 8
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from shuttle_gen.data import load_split  # noqa: E402
from shuttle_gen.evaluate import generate_votes, votes_to_rows  # noqa: E402
from shuttle_gen.model import ShuttleMMDiT  # noqa: E402
from shuttle_tracks.scoring import load_protocol, summary  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--thr", default="0.125,0.25,0.375,0.5,0.625")
    p.add_argument("--save", type=Path, help="pickle {split: votes} here")
    p.add_argument("--splits", default="validation", help="validation | comma list of splits")
    args = p.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = ShuttleMMDiT(slots=int(a["slots"]), dim=int(a["dim"]), n_double=int(a["n_double"]),
                         n_single=int(a["n_single"]), pointer=True,
                         mm_band=a.get("mm_band")).cuda()
    model.load_state_dict(ck["model"])
    protocol = load_protocol()
    names = protocol.VALIDATION_SPLITS if args.splits == "validation" else args.splits.split(",")
    val = {s: load_split(a["cands"], s) for s in names}
    votes = {s: generate_votes(model, c, samples=args.samples, length=int(a["length"]))
             for s, c in val.items()}
    if args.save:
        pickle.dump(votes, open(args.save, "wb"))
    if args.splits != "validation":
        return 0
    for thr in map(float, args.thr.split(",")):
        s = summary({k: votes_to_rows(val[k], votes[k], thr) for k in val}, protocol.VALIDATION)
        print(json.dumps({"ckpt": str(args.ckpt), "step": ck["step"], "samples": args.samples,
                          "thr": thr, "score": round(s["score"], 4),
                          **{k: (round(v["fdr"], 3), round(v["miss"], 3))
                             for k, v in s["sources"].items()}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
