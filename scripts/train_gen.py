"""Train the v2 generator (FlowHMR MM-DiT over frozen-detector candidates).

  # gate 1: fixed-batch overfit (minutes)
  python scripts/train_gen.py --overfit --steps 1500 --out runs/gen_overfit
  # gate 2 / 3: training with validation selection (選模 on validation only)
  python scripts/train_gen.py --steps 20000 --eval-every 2000 --out runs/gen_v1

Validation decodes the four contract validation splits (raw and snap modes) and logs the
contract 选模分; checkpoints: last.pt, best_raw.pt, best_snap.pt. Test splits are not read.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from shuttle_gen.data import GenWindows, load_split  # noqa: E402
from shuttle_gen.evaluate import score, slot_hits  # noqa: E402
from shuttle_gen.model import ShuttleMMDiT, flow_loss  # noqa: E402
from shuttle_tracks.scoring import load_protocol  # noqa: E402


def to_dev(b, dev):
    return {k: v.to(dev, non_blocking=True) for k, v in b.items() if torch.is_tensor(v)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cands", type=Path, default=ROOT / "runs/cands")
    p.add_argument("--train-splits", default="base_train,hard_train")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--length", type=int, default=64)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--sample-steps", type=int, default=10)
    p.add_argument("--drop", type=float, default=0.1)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--n-double", type=int, default=6)
    p.add_argument("--n-single", type=int, default=2)
    p.add_argument("--slots", type=int, default=2)
    p.add_argument("--mm-band", type=int, default=None,
                   help="motion<->motion attention band in frames (FlowHMR: 60); default whole window")
    p.add_argument("--pointer", action="store_true", help="pointer decode head over candidates")
    p.add_argument("--ptr-w", type=float, default=0.1, help="pointer cross-entropy weight")
    p.add_argument("--partial-mask", action="store_true",
                   help="no visibility/pointer target for unlabelled slots on partial frames")
    p.add_argument("--overfit", action="store_true", help="fixed batch from the first train split")
    p.add_argument("--extra-cands", default="",
                   help="comma list of extra candidate dirs (same train splits, other detector "
                        "checkpoints); each train window draws one source uniformly")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    log = open(args.out / "log.jsonl", "a")

    def emit(d):
        print(json.dumps(d), flush=True)
        log.write(json.dumps(d) + "\n")
        log.flush()

    splits = args.train_splits.split(",")
    clips = [c for s in (splits[:1] if args.overfit else splits) for c in load_split(args.cands, s)]
    extra = [[c for s in splits for c in load_split(d, s)]
             for d in args.extra_cands.split(",") if d and not args.overfit]
    train = GenWindows(clips, length=args.length, stride=args.length // 2, train=not args.overfit,
                       drop=0.0 if args.overfit else args.drop, seed=args.seed, slots=args.slots,
                       extra=extra)
    model = ShuttleMMDiT(slots=args.slots, dim=args.dim, n_double=args.n_double,
                         n_single=args.n_single, pointer=args.pointer,
                         mm_band=args.mm_band).to(dev)
    emit({"train_windows": len(train), "clips": len(clips),
          "params_M": sum(p.numel() for p in model.parameters()) / 1e6})
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (
        1 + math.cos(math.pi * min(1.0, s / args.steps))))

    if args.overfit:
        g = torch.Generator().manual_seed(args.seed)
        idx = torch.randperm(len(train), generator=g)[:args.batch].tolist()
        fixed = to_dev({k: torch.stack([train[i][k] for i in idx])
                        for k in ("cands", "cand_mask", "target", "frame_mask", "partial")}, dev)
        batches = iter(lambda: fixed, None)
    else:
        protocol = load_protocol()
        val = {s: load_split(args.cands, s) for s in protocol.VALIDATION_SPLITS}

        def forever():
            epoch = 0
            while True:
                train.set_epoch(epoch)
                yield from DataLoader(train, batch_size=args.batch, shuffle=True, drop_last=True,
                                      num_workers=args.workers, pin_memory=True,
                                      generator=torch.Generator().manual_seed(args.seed + epoch))
                epoch += 1
        batches = forever()

    best = {"raw": math.inf, "snap": math.inf, "ptr": math.inf}
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        batch = next(batches)
        batch = batch if args.overfit else to_dev(batch, dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = flow_loss(model, batch, partial_mask=args.partial_mask, ptr_w=args.ptr_w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == 1:
            emit({"step": step, "loss": float(loss), **parts, "gn": float(gn),
                  "lr": sched.get_last_lr()[0], "min": round((time.time() - t0) / 60, 2)})
        if args.overfit and (step % args.eval_every == 0 or step == args.steps):
            model.eval()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = model.sample(batch["cands"], batch["cand_mask"], batch["frame_mask"],
                                 steps=args.sample_steps)[0].float()
            emit({"step": step, "overfit_eval": slot_hits(x, batch["target"], batch["frame_mask"])})
        if not args.overfit and (step % args.eval_every == 0 or step == args.steps):
            res = score(model, val, protocol.VALIDATION, steps=args.sample_steps,
                        length=args.length)
            ckpt = {"model": model.state_dict(), "args": vars(args) | {"out": str(args.out),
                    "cands": str(args.cands)}, "step": step}
            torch.save(ckpt, args.out / "last.pt")
            torch.save(ckpt, args.out / f"step{step}.pt")
            rec = {"step": step, "val": {}}
            for mode, s in res.items():
                rec["val"][mode] = {"score": s["score"], **{k: {"fdr": v["fdr"], "miss": v["miss"],
                                    "tp": v["tp"]} for k, v in s["sources"].items()}}
                if s["score"] < best[mode]:
                    best[mode] = s["score"]
                    torch.save(ckpt, args.out / f"best_{mode}.pt")
            emit(rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
