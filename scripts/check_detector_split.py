"""v2 step 0 acceptance: the split detector equals the original dinov3_sep3 forward bit for bit.

  1. CPU fp32: random input + real cached windows, heatmap == original model(x) (torch.equal);
  2. GPU under the evaluation contract (bf16 autocast, channels_last, deterministic cuDNN);
  3. GPU end to end: decode one validation split through the extractor with the contract's own
     ``decode_rows`` and compare with the archived ``runs/rows/<split>.json`` (released weights).
Also checks that the dinov3 worktree is still clean. Writes runs/detector_split.json.

  CUDA_VISIBLE_DEVICES=6 python scripts/check_detector_split.py [--split NAME] [--cpu-only]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from shuttle_traj.detector import DINOV3, RELEASED, FrozenDetector, load_original  # noqa: E402

sys.path.insert(0, str(DINOV3 / "scripts"))  # train_experiment / fused_decode (read-only use)

MANIFEST = DINOV3 / "configs/dataset_shuttle4_round6.json"
CACHE = DINOV3 / "cache/shuttle4_round6_frames"


class HeatmapOnly(nn.Module):
    """decode_rows calls model(x) and expects the heatmap tensor."""

    def __init__(self, extractor):
        super().__init__()
        self.extractor = extractor

    def forward(self, x):
        return self.extractor(x)["heatmap"]


def windows(split, n):
    from shuttle_tracks.scoring import load_protocol
    from train_experiment import Windows
    protocol = load_protocol()
    view = protocol.scoring_view(json.loads(MANIFEST.read_text()), (split,))
    dataset = Windows(view, CACHE, [split], radius=4)
    step = max(1, len(dataset) // n)
    return dataset, torch.stack([dataset[i]["image"] for i in range(0, step * n, step)])


def same(a, b):
    return {"equal": bool(torch.equal(a, b)), "max_abs": float((a.float() - b.float()).abs().max())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/detector_split.json")
    args = parser.parse_args()
    from shuttle_tracks.scoring import load_protocol
    protocol = load_protocol()
    split = args.split or protocol.VALIDATION_SPLITS[0]
    result = {"weights": str(RELEASED), "split": split}

    torch.manual_seed(0)
    dataset, real = windows(split, 4)
    inputs = {"random": torch.rand(2, 9, 288, 512), "real": real}
    original, extractor = load_original(), FrozenDetector()
    extractor.train()  # must stay in eval inside
    with torch.inference_mode():
        result["cpu_fp32"] = {k: same(extractor(x)["heatmap"], original(x)) for k, x in inputs.items()}
    result["trainable_params"] = sum(p.numel() for p in extractor.parameters() if p.requires_grad)
    result["net_training_flag"] = extractor.net.training

    if not args.cpu_only:
        from fused_decode import contract_backend, decode_rows
        dev = torch.device("cuda")
        original, extractor = original.to(dev), extractor.to(dev)
        original.to(memory_format=torch.channels_last)
        extractor.to(memory_format=torch.channels_last)
        with torch.inference_mode(), contract_backend(), \
                torch.autocast("cuda", dtype=torch.bfloat16):
            x = real.to(dev).contiguous(memory_format=torch.channels_last)
            out = extractor(x)
            result["gpu_bf16_contract"] = same(out["heatmap"], original(x))
            result["shapes"] = {"dec": list(out["dec"].shape),
                                **{k: list(v.shape) for k, v in out["merged"].items()}}
        rows = decode_rows(model=HeatmapOnly(extractor), dataset=dataset, workers=8)
        archived = json.loads((ROOT / "runs/rows" / f"{split}.json").read_text())
        result["rows_vs_archive"] = {"rows": len(rows), "archived": len(archived),
                                     "identical": rows == archived}

    status = subprocess.run(["git", "-C", str(DINOV3), "status", "--porcelain"],
                            capture_output=True, text=True).stdout
    result["dinov3_untouched"] = status == "" and not any(DINOV3.rglob("__pycache__"))
    checks = [v["equal"] for v in result["cpu_fp32"].values()]
    checks += [result["trainable_params"] == 0, not result["net_training_flag"],
               result["dinov3_untouched"]]
    if not args.cpu_only:
        checks += [result["gpu_bf16_contract"]["equal"], result["rows_vs_archive"]["identical"]]
    result["all_ok"] = all(checks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    return 0 if result["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
