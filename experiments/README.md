# Experiments behind the paper

The scripts that produced every number and figure in `paper/main.tex` and `paper/supplementary.tex`, as they were run
(2026-11-16 to 2026-11-30). They call the pipeline through its own `make` targets and modules; nothing here changes a
result. They were copied on 2026-11-30 from the working folder `runs/tnt_diag/` (not tracked) with three mechanical
changes only: each starts from the repository root wherever it is called from, the Tanks and Temples root is
`${TNT_ROOT}`, and calls between these scripts point into `experiments/`. Results are written under `runs/`, as before.

**Read them as a record, not as a one-click rerun.** They were written for one machine with one GPU, so many begin by
waiting for other jobs (`while systemctl --user is-active ...`) or take a GPU lock (`flock /tmp/me566_gpu.lock`); those
lines only order the work and can be removed. Each script's header says what it measures and why. The full rerun is
several GPU-days.

## Requirements

- The pipeline set up as in the main README (`make setup`; COLMAP 3.9.1 under `~/.local/colmap-3.9.1`).
- Data: Tanks and Temples (photos, laser scans, crops, alignments and reference trajectories) under `$TNT_ROOT`
  (default `/media/megrad/Data_Storage1/datasets/tanks_and_temples`, layout `images/<Scene>/`, `eval/<Scene>/`); DTU
  under `runs/real/dtu_dataset` (the `prepare-dtu` target).
- Church: the official image set has 507 photos against a 644-pose reference trajectory; `eval/Church/Church_COLMAP_SfM.log`
  must be the trajectory restricted to the photos (photo NNNNNN = pose NNNNNN-1), as described in `docs/LOG.md`
  (2026-11-30).
- Peers and scorers (third party, see `THIRD_PARTY_NOTICES.md`): PGSR in `third_party/PGSR` with its environment
  `~/.venvs/me566-2dgs`; Gomez et al.'s scorer in `third_party/TNTUniScanEvals` (commit 141d571); our planar-Gaussian
  environment `~/.venvs/me566-pgsr`; AmbiSuR's truncation only for one ablation row (`~/.venvs/me566-gsplat-trunc`).

## Map from the paper to the scripts

| Paper | Script(s) |
|---|---|
| Table I, DTU test scans, both camera protocols | `final_campaign.sh` (DTU branch; it reuses each scan's first-pass build) |
| Table II, DTU all 15 scans scored like the peers | `dtu_grid.sh` |
| Table III, Tanks and Temples, development scenes, ours | `final_dev.sh` (with `cvseed_dev.sh`, `leakfree_mesh.sh`, `judge_ref.sh`, `graze_dev.sh`, `spec_chain.sh`, which it sources) |
| Table III, test scenes (Meetingroom, Courthouse, Church), ours and PGSR | `final_campaign.sh` (`TNT_SCENES` selects scenes) |
| Table III, PGSR on the development scenes | `pgsr_tnt.sh` (`ARM=U` our cameras, `ARM=G` reference cameras); Barn's three runs `pgsr_barn_repeat.sh`, `pgsr_barn_score.sh` |
| Courthouse and Church with reference cameras, misregistered reference poses left out | `refsubset.sh Courthouse 908 "291-401 794-880"`, `refsubset.sh Church 463 "388-399 427-458"` |
| Scoring (every Tanks and Temples F) | `gomez_uniform.sh`; `trajectory_to_log.py` (our cameras as the scorer's .log), `tnt_log_poses.py` (reference poses as files) |
| Adding four networks to the final recipe; removing the plane search | `judge_all_final.sh`; `judge_better.sh` (its `noS` arm) |
| The laser scan as a depth source (perfect and 1% error) | `judge_better.sh`, `judge_better_tail.sh`, `laser_depth.py` |
| A poor extra candidate is ignored | `judge_agnostic.sh` |
| Fig. 5, every change tried on the Gaussian pass | `peer_ablate.sh`, then `paper/scripts/ablation_heatmap.py` |
| Pose-free baseline (VGGT alone) | `posefree.sh`, `vggt_posefree.py` |
| Timing (photos to trained model, photos to mesh) | `e2e_truck.sh` |
| Fig. 1, from photographs to a mesh | `paper_journey.sh`, `paper_gs.sh` (`paper_rc.sh` made its hand-held row, removed 2026-12-01) (with `paper/scripts/journey.py`, `render_gaussians.py`) |
| Fig. 3, every stage's depth on one photo; known failures (supplement S2, S3) | `stage_figures.sh` (`paper/scripts/stage_panels.py`) |
| Fig. 4, scale versus shape | `paper/scripts/scale_shape.py` (reads Table I's metrics) |
| Fig. 6, each stage's depth against the laser | `paper_progress.sh` (`gap_trace.py`), then `paper/scripts/stage_accuracy.py` |
| Supplement S2, where each method is wrong (Meetingroom) | `paper_errors.sh` (`paper/scripts/error_render.py`) |
| Fig. 7, the hand-held capture | `paper/scripts/handheld.sh` |
| Supplement, renders against PGSR | `paper_renders.sh` (`tnt_eye.py`) |

Every measurement, including the ones that were rejected, is in `docs/LOG.md` with the script that made it; scripts
cited there but not here were exploratory and are kept outside the repository.
