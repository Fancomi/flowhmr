"""Trainer for the adapted FlowHMR stage 1: whole-badminton-video -> K shuttle trajectories.

Mirrors the sport360_tracknetv5 workflow (``scripts/train_experiment.py``) so its numbers stay
comparable:

* rectified-flow training, rollouts sampled with the deterministic Euler sampler the model
  uses for evaluation (``--flow-steps``).
* every epoch: whole-clip samples on the four ``ball_level_v2`` validation splits, contract
  score (选模分, lower better) via the dinov3 worktree's own ``protocol.py``; ``cycle<E>_*.pt``
  kept for every epoch, ``best.pt`` = lowest 选模分 (ties -> earlier epoch).
* test splits only under ``--final-test``: write ``final_test_lock.json`` (SHA256 of the chosen
  weights) *before* decoding any test split, then the 总分.

Run directory must be new; ``events.jsonl`` / ``status.json`` / ``cycle*.pt`` are written as
the run goes, so an interrupted run keeps its finished epochs.
"""
import argparse
import itertools
import json
import math
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from shuttle_traj.data import ClipWindows
from shuttle_traj.encoder import PRETRAINED_SHA256, sha256
from shuttle_traj.evaluate import (check_contract, evaluate_model, load_protocol,
                                   score, TEST_SPLITS)
from shuttle_traj.flow import (DATA_CHANNELS, flow_loss, heatmap_loss, localization_loss,
                                sample_batch)
from shuttle_traj.model import ShuttleFlowModel
from shuttle_traj.sampler import CentreOnceEpoch

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


class MMA:
    """Smoothed metric in the shape of training loss ("Muon: ExpoMovingAvg").

    ``mean`` is an exponential moving average with equivalent-constant growth -- each update
    moves it by ``max(weight, seen)/seen``, so it settles on the mean of that batch; no honest
    rise can be hidden. ``alarm()`` is the overfitting signal: the smoothed value rising
    ``window`` consecutive updates after everything was already watched -- i.e. only a long,
    honest (stubborn) worsening, never a probe that "looked good early".
    """

    def __init__(self, smoothing=500, streak_window=1000):
        if abs(smoothing - int(smoothing)) > smoothing * 0.01 or smoothing > 10000:
            raise ValueError(f"smoothing={smoothing} has no equivalent constant")
        self.smoothing, self.streak_window = smoothing, streak_window
        self.mean, self.n, self.seen = 0.0, 0, 0
        self.streak, self.window_best = 0, math.inf
        self.metric_n, self.history_good = 0, True

    def reset(self, value):
        self.mean, self.n, self.seen = float(value), 0, 0
        self.streak, self.window_best = 0, math.inf

    def update(self, value, batch_weight=1):
        if not _finite(value):
            raise FloatingPointError(f"non-finite metric {value}")
        self.n += 1
        self.seen += batch_weight
        self.mean = self.mean * (1 - 1 / (self.seen + 1)) + batch_weight * value / (self.seen + 1)

    @property
    def value(self):
        if self.n == 0:
            raise ValueError("no metric accumulated yet")
        return self.mean

    def alarm(self):
        """One update of the streak window: has the moving mean stopped going *down* for the
        whole window (``streak_window``) after having moved earlier -- i.e. is this a long,
        honest stagnation? ``moved`` is the only thing that refreshes it."""
        self.metric_n += 1
        moved = self.mean < self.window_best
        self.streak += 1
        self.window_best = min(self.window_best, self.mean)
        if moved:
            self.metric_n = 0
        if self.streak > self.streak_window and not moved:
            self.streak, self.window_best = 0, math.inf
        return self.metric_n == 0


def _finite(value):
    return isinstance(value, float) and math.isfinite(value)


class Recorder:
    def __init__(self, root, config):
        self.root = Path(root)
        if (self.root / "events.jsonl").exists():
            raise ValueError("use a new run directory; never overwrite run history")
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "config.json").write_text(json.dumps(config, indent=1, ensure_ascii=False))
        (self.root / "trainer_source.py").write_bytes(Path(__file__).read_bytes())
        self.start = time.monotonic()
        self.status = {"run_id": self.root.name, "state": "running", "stage": "starting",
                       "started_at": now(), "cycle": 0, "step": 0}
        self.write_status()

    def write_status(self):
        tmp = self.root / "status.json.tmp"
        tmp.write_text(json.dumps(self.status, indent=1, ensure_ascii=False, allow_nan=False))
        tmp.replace(self.root / "status.json")

    def emit(self, kind, progress=False, **values):
        event = {"time": now(), "kind": kind, "elapsed_seconds": time.monotonic() - self.start,
                 **values}
        with (self.root / "events.jsonl").open("a") as f:
            f.write(json.dumps(event, allow_nan=False) + "\n")
        for key in ("state", "stage", "cycle", "step", "error", "selection_score"):
            if key in values:
                self.status[key] = values[key]
        if progress:
            self.status["last_progress_at"] = event["time"]
        self.write_status()
        print(json.dumps(event, allow_nan=False), flush=True)

    def deadline(self, config):
        if time.monotonic() - self.start > config["max_training_hours"] * 3600:
            raise TimeoutError("training budget reached; last finished epoch kept")


def build_model(config, device):
    torch.manual_seed(config["seed"])
    model = ShuttleFlowModel(
        slots=config["slots"], latent_dim=config["latent_dim"], feat_dim=config["feat_dim"],
        num_layers=config["layers"], num_heads=config["heads"], max_frames=config["max_frames"],
        band=config["band"], encoder_stage=config.get("encoder_stage", 1))
    path = Path(config["pretrained_encoder"])
    if not path.is_absolute():
        path = ROOT / path
    if sha256(path) != PRETRAINED_SHA256:
        raise ValueError(f"pretrained encoder hash mismatch: {path}")
    loaded = model.encoder.load_pretrained(path)
    if config.get("freeze_encoder", True):
        model.encoder.freeze()
    print(json.dumps({"pretrained_encoder": config["pretrained_encoder"], "tensors": loaded,
                      "encoder_frozen": bool(config.get("freeze_encoder", True)),
                      "parameters": sum(p.numel() for p in model.parameters()),
                      "trainable": sum(p.numel() for p in model.parameters()
                                       if p.requires_grad)}), flush=True)
    return model.to(device)


def param_groups(model, config):
    """Encoder at ``encoder_lr_scale`` x, no weight decay on norms/biases/embeddings."""
    enc = [p for p in model.encoder.parameters() if p.requires_grad]
    no_wd, decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad or any(p is e for e in enc):
            continue
        (no_wd if (p.ndim < 2 or name.endswith("bias")) else decay).append(p)
    # The localization head (decoder + loc_head) sits on top of frozen features and needs its
    # own, larger learning rate: sharing the torso's lr + cosine schedule left it at 38 px after
    # six epochs, while 300 steps at 1e-3 (everything else frozen) reach 2.4 px. ``loc_lr`` is
    # that rate (default = trunk lr); the two are scheduled together.
    loc_ids = {id(p) for p in list(model.dec.parameters()) + list(model.loc_head.parameters())}
    loc_decay = [p for p in decay if id(p) in loc_ids]
    loc_nowd = [p for p in no_wd if id(p) in loc_ids]
    decay = [p for p in decay if id(p) not in loc_ids]
    no_wd = [p for p in no_wd if id(p) not in loc_ids]
    groups = [{"params": decay, "lr": config["lr"], "weight_decay": config["weight_decay"],
               "name": "trunk/decay"},
              {"params": no_wd, "lr": config["lr"], "weight_decay": 0.0, "name": "trunk/nwd"}]
    loc_lr = config.get("loc_lr", config["lr"])
    if loc_decay or loc_nowd:
        groups += [{"params": loc_decay, "lr": loc_lr, "weight_decay": config["weight_decay"],
                    "name": "localizer/decay"},
                   {"params": loc_nowd, "lr": loc_lr, "weight_decay": 0.0,
                    "name": "localizer/nwd"}]
    if enc:
        groups.append({"params": enc, "lr": config["lr"] * config["encoder_lr_scale"],
                       "weight_decay": config["weight_decay"], "name": "encoder"})
    return groups


def scheduler(optimizer, config, total_steps):
    """Controlled run: constant ``lr``. Full run: warmup then cosine down to
    ``min_lr_ratio`` over all steps (``steps_per_cycle * cycles``)."""
    if config.get("controlled", False):
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    # per-group schedules: the localizer group keeps its own base rate (loc_lr) under the same
    # warmup/cosine shape, the rest use ``lr`` -- LambdaLR scales each group by this factor
    # relative to its own initial lr, so one lambda serves all groups
    warmup, minimum = config["warmup_steps"], config.get("min_lr_ratio", 0.05)

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: factor(step))


def train_pass(model, loader, optimizer, sched, config, recorder, device, pass_index,
               total_steps, progress_offset):
    """One pass of the centre-once sampler. Constant LR if ``controlled``, the scheduler
    otherwise; ``progress_offset`` = steps already done, for the global counter and the ETA."""
    model.train()
    seen, started = 0, time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    mma, velocity_mma = MMA(500, 1000), MMA(500, 1000)
    for micro, batch in enumerate(loader, 1):
        recorder.deadline(config)
        frames = batch["frames"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            x_t, velocity, t = sample_batch(target)
            pred, aux = model(frames, x_t.float(), t, return_aux=True)
        loss, (velocity_term, _) = flow_loss(pred.float(), velocity, x_t, t, target)
        loc = localization_loss(aux["loc"].float(), target)
        # heatmap target centres come from the CLEAN target, never from the prediction
        viewed = target.reshape(target.shape[0], target.shape[1], model.slots, DATA_CHANNELS)
        gt_xy = (viewed[..., 0:2] + 1.0) * 0.5
        visible = viewed[..., 2] > 0.0
        b, t, k = visible.shape
        heat = heatmap_loss(aux["loc_logits"].float().reshape(b * t, k, *(
            aux["loc_logits"].shape[-2:])), gt_xy.reshape(b * t, k, 2),
            visible.reshape(b * t, k), radius=config.get("heatmap_radius", 1.0))
        loss = loss + config.get("loc_weight", 1.0) * loc + \
            config.get("heat_weight", 1.0) * heat
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        weight = min(1.0, len(frames) / config["batch_size"])  # partial final batch
        (loss * weight).backward()
        mma.update(float(loss.detach()), len(frames))
        velocity_mma.update(float(velocity_term.detach()), 1)
        seen += len(frames)
        if micro % config["accumulate"] == 0 or micro == len(loader):
            recorder.deadline(config)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["grad_clip"])
            if not torch.isfinite(norm):
                raise FloatingPointError("non-finite gradient")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            sched.step()
            finished = progress_offset
            if recorder.status["step"] // 10 != (finished + micro) // 10:
                recorder.status["step"] = finished + micro
                elapsed = time.monotonic() - started
                recorder.emit("train_progress", progress=True, cycle=pass_index,
                              step=finished + micro, loss=mma.value,
                              velocity_loss=velocity_mma.value,
                              lr=optimizer.param_groups[0]["lr"], seen_samples=seen,
                              samples_per_second=seen / elapsed,
                              eta_seconds=(total_steps - finished - micro) * elapsed / micro,
                              cuda_allocated=torch.cuda.memory_allocated() if device == "cuda"
                              else None)
    return mma.value


class _Artifacts:
    """Directory for per-pass checkpoints (no run history inside; creating it is idempotent)."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)


class PrefixSampler:
    """A deterministic prefix of a sampler (``windows`` draws of a controlled pass).

    A controlled run must read exactly ``windows`` windows per pass, whatever the clip share
    implies; keeping it a sampling object (not a list) keeps the DataLoader lazy and the order
    identical to ``itertools.islice`` of the same stream.
    """

    def __init__(self, sampler, windows):
        self.sampler, self.windows = sampler, int(windows)

    def __len__(self):
        return self.windows

    def __iter__(self):
        return itertools.islice(iter(self.sampler), self.windows)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--passes", type=int, help="override the number of passes (cycles)")
    parser.add_argument("--windows", type=int,
                        help="controlled run: windows of each pass (default: config value)")
    parser.add_argument("--controlled", action="store_true",
                        help="fixed-hyperparameter probe: constant LR, capped pass, no eval")
    parser.add_argument("--fraction", type=float,
                        help="controlled run: share of clips drawn (default: config/full)")
    parser.add_argument("--part", type=int, default=0,
                        help="which interleaved share of the shuffled clip order to use")
    parser.add_argument("--no-eval", action="store_true", help="skip the per-pass validation")
    parser.add_argument("--final-test", action="store_true",
                        help="after the last pass: lock the best pass and decode the tests")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    manifest = json.loads(args.manifest.read_text())
    if config["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("config dataset_id does not match the manifest")
    controlled = bool(args.controlled or config.get("controlled", False))
    config["controlled"] = controlled
    windows = args.windows or config.get("windows")
    if controlled:
        if not windows:
            raise ValueError("a controlled run needs a window cap (--windows or `windows`)")
        config.setdefault("warmup_steps", 0)
        args.no_eval = True          # probes measure the loss curve only
    passes = args.passes or config.get("passes") or config.get("cycles", 1)
    device = "cuda"
    if not torch.cuda.is_available():
        raise RuntimeError("training requires one CUDA GPU")
    if "A800-SXM4-80GB" not in torch.cuda.get_device_name(0):
        raise RuntimeError(f"unauthorized GPU {torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])

    protocol = load_protocol()
    contract = check_contract(protocol)
    recorder = Recorder(args.output, config)
    try:
        recorder.emit("run_start", state="running", stage="preparing", contract=contract,
                      dataset_id=manifest["dataset_id"], passes=passes, controlled=controlled,
                      gpu=torch.cuda.get_device_name(0), torch=torch.__version__)
        dataset = ClipWindows(manifest, args.cache, ("base_train", "hard_train"),
                              length=config["length"], stride=config["length"],
                              flip=config["flip"], train=True, seed=config["seed"])
        model = build_model(config, device)
        optimizer = torch.optim.AdamW(param_groups(model, config), lr=config["lr"])
        total_steps = (windows or config.get("steps_per_cycle")) * passes
        sched = scheduler(optimizer, config, total_steps)
        best_score, best_pass, last_loss = math.inf, None, None
        # every pass is checkpointed (``cycle<E>.pt`` = model-only, ``cycle<E>_last.pt`` = full
        # state): the locked selection needs one file per candidate pass, and an interrupted or
        # short run must still leave the passes it finished on disk
        work = _Artifacts(recorder.root / "_passes")
        for index in range(1, passes + 1):
            sampler = CentreOnceEpoch(dataset, config["length"], config["seed"], index,
                                      args.fraction or config.get("fraction", 1.0), args.part)
            if windows:
                sampler = PrefixSampler(sampler, windows)
            generator = torch.Generator().manual_seed(config["seed"] + index)
            loader = DataLoader(dataset, batch_size=config["batch_size"], sampler=sampler,
                                generator=generator, num_workers=config["workers"],
                                pin_memory=True, drop_last=False, persistent_workers=False)
            inflation = 1.0 if windows is None else windows / config["steps_per_cycle"]
            recorder.emit("cycle_start", stage="training", cycle=index,
                          step=(index - 1) * (windows or config["steps_per_cycle"]),
                          windows=len(loader) * config["batch_size"] if windows is None
                          else windows, steps=len(loader) // config["accumulate"],
                          sampler="centre_once", clip_share=args.fraction or 1.0,
                          pass_inflation=inflation,
                          log_window_size=MMA(500, 1000).streak_window / inflation)
            last_loss = train_pass(model, loader, optimizer, sched, config, recorder, device,
                                   index, total_steps,
                                   (index - 1) * (windows or config["steps_per_cycle"]))
            state = {"model": model.state_dict(), "cycle": index, "config": config,
                     "dataset_id": manifest["dataset_id"], "contract": contract}
            save(work.root / f"cycle{index}_last.pt", state)
            save(work.root / f"cycle{index}.pt",
                 {"model": state["model"], "cycle": index, "config": config,
                  "dataset_id": manifest["dataset_id"], "contract": contract})
            if args.no_eval:
                recorder.emit("cycle_complete", progress=True, cycle=index,
                              step=index * (windows or config["steps_per_cycle"]),
                              train_loss=last_loss, tested=False, controlled=controlled)
                continue
            split = evaluate_model(protocol, model, manifest, args.cache, config["length"],
                                   config["flow_steps"], device, config["eval_batch"],
                                   config["workers"], config["seed"])
            summary = score(protocol, split, protocol.VALIDATION)
            selected = summary["score"] < best_score
            if selected:
                best_score, best_pass = summary["score"], index
                save(recorder.root / "best.pt", state)
            recorder.emit("cycle_complete", progress=True, cycle=index,
                          step=index * config["steps_per_cycle"], stage="training",
                          train_loss=last_loss, selection_score=summary["score"],
                          selected=bool(selected), best_score=best_score, best_cycle=best_pass,
                          sources={k: {"fdr": v["fdr"], "miss": v["miss"]}
                                   for k, v in summary["sources"].items()},
                          # protocol.rates puts points inside counts, not at the top level:
                          # copy only the keys that exist, never assume a layout
                          validation={k: {kk: v[kk] for kk in ("fdr", "miss", "f1", "balls",
                                                               "tp", "fp", "fn")
                                          if kk in v} for k, v in split.items()})
            # a cycle that accepts no point at all is not a learning signal: stop instead of
            # spending the rest of the budget reproducing zeros (config ``early_stop_no_hits``)
            if config.get("early_stop_no_hits") and summary["score"] >= 1.99:
                recorder.emit("early_stop", state="stopped", stage="stopped", cycle=index,
                              reason="no accepted point on the validation splits",
                              selection_score=summary["score"])
                break
        if args.no_eval:
            recorder.emit("experiment_complete", state="trained", stage="completed",
                          progress=True, cycle=passes, train_loss=last_loss, tested=False,
                          controlled=controlled)
            return recorder.status
        lock = {"cycle": best_pass, "selection_score": best_score, "weights": "best.pt",
                "sha256": sha256(recorder.root / "best.pt"), "contract": contract,
                "dataset_id": manifest["dataset_id"], "at": now()}
        (recorder.root / "final_test_lock.json").write_text(json.dumps(lock, indent=1))
        recorder.emit("epochs_complete", progress=True, state="trained", stage="locked",
                      best_cycle=best_pass, best_selection_score=best_score)
        if args.final_test:
            weights = torch.load(recorder.root / "best.pt", map_location=device,
                                 weights_only=True)
            model.load_state_dict(weights["model"])
            split = evaluate_model(protocol, model, manifest, args.cache, config["length"],
                                   config["flow_steps"], device, config["eval_batch"],
                                   config["workers"], config["seed"], validation=False,
                                   test=True)
            total = score(protocol, split, protocol.TEST)
            (recorder.root / "comparison.json").write_text(json.dumps(
                {"contract": contract, "dataset_id": manifest["dataset_id"],
                 "selected_cycle": best_pass, "selection_score": best_score,
                 "total_score": total["score"], "tests": split, "at": now()}, indent=1))
            recorder.emit("experiment_complete", state="completed", stage="completed",
                          progress=True, cycle=best_pass, total_score=total["score"])
        else:
            recorder.emit("experiment_complete", state="trained", stage="completed",
                          progress=True, cycle=best_pass, selection_score=best_score,
                          tested=False)
    except Exception as exc:
        recorder.emit("experiment_failed", state="failed", stage="stopped", error=str(exc),
                      traceback=traceback.format_exc())
        raise
    return recorder.status


if __name__ == "__main__":
    status = main()
    sys.exit(0 if status["state"] in ("completed", "trained") else 1)
