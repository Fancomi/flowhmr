"""Hybrid gate experiment: validated detector for x/y, this project's flow model for visibility.

The from-scratch localization head of the flow model cannot reach the contract's 10 px from the
1/2-resolution features (three training cycles, 2.0 selection score; see
``AUDIT_ROLLBACK_20261130.md``). This script measures whether the generative half still adds
value on top of the released detector:

  1. decode the released ``dinov3_round6_ep6.pt`` (13.07% total) on every validation split with
     the dinov3 worktree's own ``fused_decode.decode_rows`` -- read-only use of that repo and
     its weights, nothing is written there;
  2. score the points exactly as the contract does (``protocol.rates``/``summary``);
  3. gate the points with the flow model's per-frame slot count: a frame the flow model calls
     all-invisible loses its points, a frame called single-slot keeps only the largest point;
  4. report the selection score of plain baseline vs gated, per source.

A lower gated score means the flow model's visibility/多轨迹 head removes false detections
without losing balls -- the concrete contribution of this project on top of the detector.

  python scripts/hybrid_gate.py --flow-weights runs/shuttle_flow_v3/best.pt \\
      --splits base_val,new_probe,old_probe,r6_val --device cuda
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DINOV3 = ROOT.parent / "sport360_tracknetv5_dinov3"
# Import the dinov3 worktree's contract modules read-only: no bytecode may be written into a
# repository this project is not allowed to touch (an earlier run left __pycache__ behind).
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DINOV3 / "scripts"))

import protocol as P  # noqa: E402  (the dinov3 worktree's contract, read-only)
from fused_decode import decode_rows  # noqa: E402
from model_runtime import make_model as make_detector  # noqa: E402
from train_experiment import Windows  # noqa: E402

from shuttle_traj.data import ClipWindows  # noqa: E402
from shuttle_traj.flow import from_flow  # noqa: E402
from shuttle_traj.model import ShuttleFlowModel  # noqa: E402

DETECTOR_WEIGHTS = DINOV3 / "weights" / "dinov3_round6_ep6.pt"


def load_detector(device):
    model = make_detector("dinov3_sep3").to(device)
    state = torch.load(DETECTOR_WEIGHTS, map_location=device, weights_only=True)
    model.load_state_dict(state.get("model", state), strict=True)
    return model.eval(), state


def decode_split(protocol, manifest, cache, split, device):
    """Points per (clip, frame) from the released detector on one contract split."""
    view = protocol.scoring_view(manifest, (split,))
    dataset = Windows(view, cache, [split], radius=4)
    rows = decode_rows(model=load_detector(device)[0], dataset=dataset, workers=8)
    return rows


def flow_visibility(model, manifest, cache, split, length, steps, device, batch=8):
    """{clip: {frame: (p_visible_max, slot_count)}} from the flow model's sampled latent.

    ``p_visible_max`` is the largest per-slot visibility probability of the frame (the sampled
    latent's visibility channel is in [-1, 1] with +1 = visible); a gate can threshold it instead
    of trusting the hard 0.5 cut, which is what "hard gating" measured above did.
    """
    view = P.scoring_view(manifest, (split,))
    dataset = ClipWindows(view, cache, (split,), length=length, stride=length)
    out, loader = {}, torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=False,
                                                  num_workers=8)
    generator = torch.Generator(device=device).manual_seed(1234)
    with torch.no_grad():
        for b in loader:
            frames = b["frames"].to(device)
            x = model.sample(frames, steps=steps, generator=generator).float().cpu()
            _, _, visible = from_flow(x, slots=model.slots)
            vis = visible.numpy()
            prob = ((x.reshape(*x.shape[:2], model.slots, 3)[..., 2] + 1.0) * 0.5).numpy()
            for i in range(vis.shape[0]):
                clip, start = b["clip"][i], int(b["start"][i])
                per = out.setdefault(clip, {})
                for k in range(vis.shape[1]):
                    per[start + k] = (float(prob[i, k].max()), int(vis[i, k].sum()))
    return out


def score_rows(protocol, rows, gate=None, threshold=None):
    """Contract counts of decoded rows; ``gate`` drops/limits points per (clip, frame).

    ``threshold`` is a visibility probability: a frame whose largest slot probability is below
    it loses its points (the generative head judged the frame negative); ``threshold=None`` with
    a gate keeps the hard behaviour (slot count 0 or >0).
    """
    counts = {}
    for r in rows:
        w, h = r["size"]
        sx, sy = w / protocol.INPUT_HW[1], h / protocol.INPUT_HW[0]
        points = [list(p) for p in r["points"]]
        if gate is not None:
            entry = gate.get(r["clip"], {}).get(r["frame"])
            if entry is None:
                pass
            else:
                prob, slots = entry
                if threshold is not None:
                    if prob < threshold:
                        points = []
                elif slots == 0:
                    points = []
                elif slots == 1 and len(points) > 1:
                    points = points[:1]
        protocol.match_frame(counts, [[x * sx, y * sy] for x, y in points],
                             [[x * sx, y * sy] for x, y in r["balls"]], r["partial"])
    return protocol.rates(counts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow-weights", type=Path, required=True)
    parser.add_argument("--flow-config", type=Path,
                        default=ROOT / "configs/shuttle_flow_round6_v1.json")
    parser.add_argument("--manifest", type=Path,
                        default=DINOV3 / "configs/dataset_shuttle4_round6.json")
    parser.add_argument("--cache", type=Path,
                        default=DINOV3 / "cache/shuttle4_round6_frames")
    parser.add_argument("--splits", default="base_val,new_probe,old_probe,r6_val")
    parser.add_argument("--test", action="store_true",
                        help="score the locked test splits against protocol.TEST instead")
    parser.add_argument("--plain-only", action="store_true",
                        help="decode and score the released detector alone (skip the flow gate)")
    parser.add_argument("--thresholds", default="0.2,0.4,0.6,0.8",
                        help="visibility probability cuts to try (comma separated)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/hybrid_gate.json")
    args = parser.parse_args()
    device = torch.device(args.device)
    manifest = json.loads(args.manifest.read_text())
    if args.test and args.splits == "base_val,new_probe,old_probe,r6_val":
        args.splits = ",".join(P.TEST_SPLITS)
    splits = [s for s in args.splits.split(",") if s]
    sources = P.TEST if args.test else P.VALIDATION

    config = json.loads(args.flow_config.read_text())
    flow = None
    if not args.plain_only:
        flow = ShuttleFlowModel(slots=config["slots"], latent_dim=config["latent_dim"],
                                feat_dim=config["feat_dim"], num_layers=config["layers"],
                                num_heads=config["heads"], max_frames=config["max_frames"],
                                band=config["band"],
                                encoder_stage=config["encoder_stage"]).to(device)
        flow.load_state_dict(torch.load(args.flow_weights, map_location=device,
                                        weights_only=True)["model"])
        flow.eval()

    thresholds = [] if args.plain_only else [float(t) for t in args.thresholds.split(",")]
    # one table per gate setting; None = raw detector, "hard" = the 0.5 visibility cut, else a
    # probability threshold. The three must never share a key (an earlier version let the hard
    # gate overwrite the raw row and silently reported gated numbers as "plain").
    names = ["plain"] + ([] if args.plain_only else ["gate@hard"] + [f"gate@{t}"
                                                               for t in thresholds])
    tables = {name: {} for name in names}
    rows_by_split, gate_by_split = {}, {}
    for split in splits:
        rows_by_split[split] = decode_split(P, manifest, args.cache, split, device)
        tables["plain"][split] = score_rows(P, rows_by_split[split])
        if not args.plain_only:
            gate_by_split[split] = flow_visibility(flow, manifest, args.cache, split,
                                                   config["length"], config["flow_steps"], device)
            tables["gate@hard"][split] = score_rows(P, rows_by_split[split],
                                                    gate_by_split[split])
            for t in thresholds:
                tables[f"gate@{t}"][split] = score_rows(P, rows_by_split[split],
                                                        gate_by_split[split], threshold=t)
        print(json.dumps({"split": split,
                          **{name: {k: round(tables[name][split][k], 4)
                                    for k in ("fdr", "miss", "f1")}
                             for name in tables}}), flush=True)

    out = {"contract": P.PROTOCOL, "flow_weights": str(args.flow_weights),
           "splits": splits, "thresholds": thresholds,
           "selection_score": {}, "sources": {}, "splits_metrics": {}}
    for name, table in tables.items():
        summary = P.summary(table, sources)
        out["selection_score"][name] = summary["score"]
        out["sources"][name] = {k: {"fdr": v["fdr"], "miss": v["miss"]}
                                for k, v in summary["sources"].items()}
        out["splits_metrics"][name] = {s: {k: v[k] for k in ("fdr", "miss", "f1", "tp", "fp",
                                                             "fn", "balls")}
                                       for s, v in table.items()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({"selection_score": {k: round(v, 4)
                                          for k, v in out["selection_score"].items()}},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
