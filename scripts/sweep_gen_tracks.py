"""Validation-only sweep of trajectory-level vote decoding (per-frame vote OR track support).

  python scripts/sweep_gen_tracks.py --ckpt runs/gen_v4_mix/step13500.pt
Pointers per sample are cached next to --save (pickle {split: [clip][S][F,K]}).
"""
import argparse
import itertools
import json
import pickle
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from shuttle_gen.data import load_split  # noqa: E402
from shuttle_gen.evaluate import combine_rows, generate_pointers, track_votes  # noqa: E402
from shuttle_gen.model import ShuttleMMDiT  # noqa: E402
from shuttle_tracks.scoring import load_protocol, summary  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--save", type=Path, required=True)
    p.add_argument("--thr", default="0.5,0.625,0.75")
    p.add_argument("--seg-thr", default="0.3,0.4,0.5,0.6,1.1")
    p.add_argument("--min-len", default="1,4,8")
    args = p.parse_args()
    protocol = load_protocol()
    val = {s: load_split(ROOT / "runs/cands", s) for s in protocol.VALIDATION_SPLITS}
    if args.save.exists():
        ptrs = pickle.load(open(args.save, "rb"))
    else:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        a = ck["args"]
        model = ShuttleMMDiT(slots=int(a["slots"]), dim=int(a["dim"]), n_double=int(a["n_double"]),
                             n_single=int(a["n_single"]), pointer=True,
                             mm_band=a.get("mm_band")).cuda()
        model.load_state_dict(ck["model"])
        ptrs = {s: generate_pointers(model, c, samples=args.samples, length=int(a["length"]))
                for s, c in val.items()}
        pickle.dump(ptrs, open(args.save, "wb"))
    for ml in map(int, args.min_len.split(",")):
        tv = {s: [track_votes(p, c["cands"].shape[1], ml) for p, c in zip(ptrs[s], val[s])]
              for s in val}
        for thr, st in itertools.product(map(float, args.thr.split(",")),
                                         map(float, args.seg_thr.split(","))):
            rows = {s: combine_rows(val[s], [v for v, _ in tv[s]], [u for _, u in tv[s]], thr, st)
                    for s in val}
            r = summary(rows, protocol.VALIDATION)
            print(json.dumps({"min_len": ml, "thr": thr, "seg_thr": st, "score": round(r["score"], 4),
                              **{k: (round(v["fdr"], 3), round(v["miss"], 3))
                                 for k, v in r["sources"].items()}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
