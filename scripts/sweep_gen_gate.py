"""Validation-only sweep of the per-sample emit gate behind the pointer votes.

A sample's slot counts as a vote for its pointed candidate when ``(vis > 0 or not use_vis)`` and
``p(none) < none_thr``. Default decode = use_vis, none_thr 0.5.

  CUDA_VISIBLE_DEVICES=7 python scripts/sweep_gen_gate.py --ckpt runs/gen_v4_mix/step13500.pt
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from shuttle_gen.data import load_split  # noqa: E402
from shuttle_gen.evaluate import generate, votes_from_pointers, votes_to_rows  # noqa: E402
from shuttle_gen.model import ShuttleMMDiT  # noqa: E402
from shuttle_tracks.scoring import load_protocol, summary  # noqa: E402


def gate(gc, none_thr, use_vis):
    ok = (gc[..., 4] < none_thr) & (gc[..., 3] >= 0)
    if use_vis:
        ok &= gc[..., 2] > 0
    return np.where(ok, gc[..., 3], -1).astype(np.int64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--none-thr", default="0.3,0.4,0.5,0.6,0.7")
    p.add_argument("--thr", default="0.375,0.5,0.625")
    p.add_argument("--cache", type=Path, help="pickle of raw generations {split: [S][clip] gc}")
    args = p.parse_args()
    P = load_protocol()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    val = {s: load_split(a["cands"], s) for s in P.VALIDATION_SPLITS}
    if args.cache and args.cache.exists():
        gens = pickle.load(open(args.cache, "rb"))
    else:
        model = ShuttleMMDiT(slots=int(a["slots"]), dim=int(a["dim"]), n_double=int(a["n_double"]),
                             n_single=int(a["n_single"]), pointer=True,
                             mm_band=a.get("mm_band")).cuda()
        model.load_state_dict(ck["model"])
        gens = {s: [generate(model, c, seed=i, length=int(a["length"]))
                    for i in range(args.samples)] for s, c in val.items()}
        if args.cache:
            pickle.dump(gens, open(args.cache, "wb"))
    for use_vis in (True, False):
        for nt in map(float, args.none_thr.split(",")):
            votes = {s: [votes_from_pointers([gate(g[ci], nt, use_vis) for g in gens[s]],
                                             c["cands"].shape[1])
                         for ci, c in enumerate(val[s])] for s in val}
            for thr in map(float, args.thr.split(",")):
                sm = summary({s: votes_to_rows(val[s], votes[s], thr) for s in val},
                             P.VALIDATION)
                print(json.dumps({"use_vis": use_vis, "none_thr": nt, "thr": thr,
                                  "score": round(sm["score"], 4),
                                  **{k: (round(v["fdr"], 3), round(v["miss"], 3))
                                     for k, v in sm["sources"].items()}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
