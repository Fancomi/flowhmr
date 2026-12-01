# Archived experiments (negative results)

These scripts produced the negative results recorded in `HANDOFF.md` §5 and
`AUDIT_ROLLBACK_20261130.md` §§17-24. They are kept so every claim stays reproducible; they are
**not** part of the delivered pipeline and nothing in `scripts/verify.sh` calls them.

| script | question | outcome |
|---|---|---|
| `hybrid_gate.py` | can the flow model's visibility gate the detector's points? | no, miss doubles (0.2016 vs 0.1393) |
| `localizer_lr_probe.py` | does a dedicated localizer lr rescue localization? | no, tp=0 at every checkpoint |
| `train_visibility_head.py` | can a small head on the detector's *trained* encoder find the ball? | no; 1/8 map has no positive peak |
| `roi_localization_probe.py` | is sub-pixel localization learnable at ROI scale? | **yes** (0.6 px held out) |
| `roi_refine_coverage.py` | does ROI refinement change the contract score? | no (tolerance 4 px vs 1.18 px detector error) |
| `grid_roi_bound.py` | detection ceiling of a grid of ROIs with oracle centring | miss 40-66%, not viable |
| `source_adaptive_gate.py` | per-source trajectory settings vs one global setting | 0.1195 > 0.1192, rejected |

Run them from the worktree root, e.g. `python scripts/experiments/roi_localization_probe.py --help`.
