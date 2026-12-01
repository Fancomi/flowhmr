"""Validation-only decode sweep for a generator checkpoint (vis threshold x sample steps).

  python scripts/sweep_gen_decode.py --ckpt runs/gen_gate2/best_snap.pt
"""
import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from shuttle_gen.data import load_split  # noqa: E402
from shuttle_gen.evaluate import generate, to_rows  # noqa: E402
from shuttle_gen.model import ShuttleMMDiT  # noqa: E402
from shuttle_tracks.scoring import load_protocol, summary  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--steps", default="10")
    p.add_argument("--vis", default="-0.6,-0.4,-0.2,0.0,0.2")
    p.add_argument("--snap", default="4")
    p.add_argument("--none-thr", default="0.5")
    p.add_argument("--gates", default="vis")
    args = p.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    a = ck["args"]
    model = ShuttleMMDiT(slots=int(a["slots"]), dim=int(a["dim"]), n_double=int(a["n_double"]),
                         n_single=int(a["n_single"]), pointer=a.get("pointer") is True,
                         mm_band=a.get("mm_band")).cuda()
    model.load_state_dict(ck["model"])
    protocol = load_protocol()
    val = {s: load_split(a["cands"], s) for s in protocol.VALIDATION_SPLITS}
    for steps in map(int, args.steps.split(",")):
        gens = {s: generate(model, c, length=int(a["length"]), steps=steps) for s, c in val.items()}
        for thr in map(float, args.vis.split(",")):
            modes = [("raw", None, False)] + [(f"snap{x}", float(x), False)
                                              for x in args.snap.split(",")]
            modes = [m + ("vis", 0.5) for m in modes]
            if model.pointer:
                modes += [(f"ptr/{g}/{nt}", None, True, g, float(nt))
                          for g in args.gates.split(",") for nt in args.none_thr.split(",")]
            for mode, snap, ptr, gate, nt in modes:
                s = summary({k: to_rows(val[k], gens[k], snap, thr, ptr, gate, nt) for k in val},
                            protocol.VALIDATION)
                print(json.dumps({"step": ck["step"], "sample_steps": steps, "vis": thr,
                                  "mode": mode, "score": round(s["score"], 4),
                                  **{k: (round(v["fdr"], 3), round(v["miss"], 3))
                                     for k, v in s["sources"].items()}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
