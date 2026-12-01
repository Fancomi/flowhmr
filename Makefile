# Project entry points (shuttle trajectory work only; upstream FlowHMR has no Makefile).
# runs/ is git-ignored: the row caches below are regenerated, never committed.
PY  ?= /root/miniconda3/envs/dyh312_env/bin/python
GPU ?= 6
export PYTHONDONTWRITEBYTECODE := 1

.PHONY: verify rows rows-released rows-muon sweep

verify:                ## unit tests + full re-check (CPU only; needs runs/rows*)
	PY=$(PY) bash scripts/verify.sh

rows: rows-released rows-muon   ## rebuild both detector row caches (GPU, ~tens of minutes)

rows-released:         ## runs/rows      <- released dinov3 detector
	CUDA_VISIBLE_DEVICES=$(GPU) $(PY) scripts/track_postprocess.py --test --rows-dir runs/rows

rows-muon:             ## runs/rows_muon <- Muon baseline (relative path resolves into ../sport360_tracknetv5_dinov3/runs/)
	CUDA_VISIBLE_DEVICES=$(GPU) $(PY) scripts/track_postprocess.py --test --rows-dir runs/rows_muon \
	    --weights runs/dinov3_r6_muon10_001/mixed/best.pt --score

sweep:                 ## pick on validation, report once on test (CPU)
	$(PY) -m shuttle_tracks.sweep --rows runs/rows
