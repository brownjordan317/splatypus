# Notes for a real-time free-viewpoint model

Work from this project that bears on a real-time free-viewpoint video (FVV) model. Started 2026-11-06. Full detail and
the data behind each entry are in `docs/PIPELINE.md`. Results are measured unless marked otherwise, and all of it is on
**static** scenes: nothing here has been tested on moving subjects.

## Not yet researched

- FVV and 4DGS papers themselves have not been surveyed here. The remark that they are mainly judged on image quality,
  often from calibrated multi-camera rigs, is general understanding, not a finding. Check it against the literature.

## Many-frame feed-forward models (search of 2026-11-06, unverified)

From search summaries, not full readings, with protocols that differ between papers. No benchmark found compares them all on
long sequences.

- Accuracy: π³ and VGGT-Ω look strongest; Déjà View (arXiv 2605.30215) reports matching larger models at 117M parameters.
- Very long inputs: Fast3R (1,000+ views, no accuracy numbers found), FlashVGGT, VGGT-Long (chunking with loop closure).
- Streaming, relevant to a live system: StreamVGGT, CUT3R, VGGT-SLAM 2.0.
- Moving scenes: VGGT4D, StreamVGGT, and Any4D, which was the weakest helper on our static dev scenes (4-7 mm).
- DA3 accepts known cameras, which suits a calibrated rig. We run it 16 frames at a time.
- Measured: π³X fits about 63 frames per pass at 1200 x 675 on 24 GB (18 GiB peak), not the 96 assumed. Interleaved groups (every Nth frame) span a capture while fitting.
  On Truck its depth was 28.9 mm median against the laser; seeding our 3k pass with it scored F 55.05.
  That mesh lost a 1 m panel π³X had wrong, which the score hid and the eye caught: check for lost sections, not just F.
  On small objects it is worse than our fused depth (6.5 against 1.8 mm), and slightly worse after the fit; 11-19 s for 43-127 frames.
  Mixing it with our depth did not recover the panel; only PatchMatch did. Few SfM points fall there (12% within 25 mm, 41% overall): probably low texture.
  A short Gaussian fit mostly refines what it starts from, so surface missing from every seed stays missing.

## Our own plane search (started 2026-11-06, `recon/depth/multiview/propagate.py`)

- Multi-view stereo seeded from existing depth, on a Triton kernel: 43 frames at 960 x 720 in 9 s on a 4090, about 0.2 s a frame, against 177 s for COLMAP PatchMatch on the same frames (random start, more iterations). Jeep only: 2.17 px median against 2.22 at 0.5% agreement, with 77% coverage against 90%.
- Each frame can start from its neighbours' results by projection, the idea to test for video. Measured on jeep, as extra iterations after a full search, it did not help (2.54 px with, 2.49 without). That does not test what video needs, which is replacing the search: a frame started from the last one with few iterations of its own.
- On jeep the start hardly matters (fused only 2.53 px, π³X only 2.55), so propagation does most of the work. The cross-view agreement filter sets the accuracy: 2.54 px at 1%, 1.81 px at 0.2%, for 82% and 58% coverage.
- As a seed for the 3k Gaussian pass it is not adopted: four dev scenes tie on shape (0.427 against 0.430) but lose F@1 (65.36 against 66.17) and some surface, though depth is better than PatchMatch's (2.40 against 2.62 px) in 35-101 s. Better depth at the start did not mean a better mesh here. On Truck it reached F 52.06 in 2.5 minutes of search.
- Filling its gaps from π³X was rejected: a wrong filler displaced surface the search had found (Truck panel region 53% to 30%).
- On the same pixels a short Gaussian pass barely changes good depth (1.48 to 1.50 px median on Truck).
- One round of a mesh and Gaussian loop (2026-11-07): the plane search corrects the pass's depth against the photos, and the mesh is built from the corrected depth. Truck F 41.8 (old start) and 52.06 (search-seeded pass) to 61.99, holes 4.4%, close to PGSR's 62.51 at 30k iterations, using a 3k pass plus about 6 minutes of search. On small dev objects it lost surface, because there the pass's depth was already better than the search's. So the photos must decide per region which depth to trust; it is not yet known how.
- Letting a per-pixel photo cost (NCC) choose between the search's depth and the pass's failed: on small objects the pixels it replaced got worse (median 1.5-2.3 px to 2.9-5.2 px), so a high NCC cost did not mark wrong depth there. The more replaced, the better Truck (F up to 61.99) and the worse the dev scenes.
- A Gaussian model's renders of views it never trained on can locate wrong geometry, independent of its own training photos. Being built as the evidence for accepting depth corrections (`recon/depth/acceptance.py`, 2026-11-07): the model says where, a stereo search proposes the fix, held-out photos decide. Relevant to a live system that must check its own geometry against new frames.
- Visual judges calibrated at held-out cameras on Truck (2026-11-07; AUC for finding the worst tenth of true render error, 0.5 = chance): edges 0.68, Difix 0.75, VGGT-Diff 0.78 (about 2.5 min a view), Difix with a reference photo 0.85 (under a second). A real-time system could use the fast one per frame and the slow one as a spot check. Now used at cameras between the photos, where a free-viewpoint system renders most.
- A per-scene learned judge that requires two independent halves of held-out photos to agree was the first rule to lose nothing on any dev scene (DTU ties; Ignatius +1.2 F, Truck +6.6 F).

## Rendering well is not geometry

- 3DGS renders well but scores F1 0.09 on Tanks and Temples geometry (MILo paper, Table 2). Report image and geometry
  metrics separately.
- Geometry at benchmark scale is about pixel-level: Truck's 5 mm threshold is 0.96 px at 1200 px working frames.

## Cameras and lens

- Modelling radial distortion in the solve took Truck's camera error from 9 mm to 2-3 mm against the reference
  trajectory (`LENS=radial`, `recon/cameras/lens.py`). PGSR then scored the same on our cameras as on the reference poses
  (62.51 against 62.40), through our driver and scorer. Its paper reports 66; the 3.5-point difference is unexplained.
- Lens estimation can run away: on DTU's rectified short arcs k2 reached +0.28 to +0.50, and meshes got worse on 10 of 12
  scans. A fixed rig calibrated once would avoid this.
- Refining camera poses jointly with the surface in our pass moved Truck's cameras away from the reference (9 to 14 mm)
  and cost 13 F points: poses bend to fit surface errors.
- Per-frame focal hurts on a fixed lens (Truck 2 mm to 3 mm median, 8 mm to 22 mm worst).

## Training speed and what it costs

| Truck, same cameras | Train time | F1 |
|---|---|---|
| Our pass, 3k iterations, seeded from fused depth | about 2 min | 41.8 |
| Our pass, 3k, seeded from PatchMatch depth | 2 min, plus 19 min of PatchMatch | 54.8 |
| Our pass, 3k, sparse start | 48 s | 11.7 |
| Our pass, 10k, sparse start, planar Gaussians | 4 min | 44.7 |
| PGSR, 30k | 30 min | 62.5 |

- Run-to-run spread of our pass on Truck: 0.9 F points over three seeds.
- A short pass depends on its start. Learned depth is 3-7 cm off outdoors (DA3 32.6 mm, VGGT 73.6 mm median against the
  laser), though good on small objects.
- 30k iterations from the fused start gained nothing (40.5 against 40.2).
- Gaussian counts: 0.8 M at 3k; 3.7 M at 30k with opacity resets. 1920 px at the 30k schedule ran out of 24 GB at 4.1 M.
- Exposure compensation (a gain and offset per photo) costs no time and gave +0.95 on Truck. Its dev tie was measured on
  second fits, so it is weaker evidence.

## Floaters

- Of the small mesh pieces kept on Truck, 53% of faces inside the scored crop are over 25 mm from the laser.
- Detectors compared, floaters removed / good surface lost: under 30 agreeing depth maps 90 / 8%; under 20, 60 / 3.6%;
  a plane sweep over photos, peak over 1% off the piece, 53 / 10%; size under 5,000 faces 45 / 15.5%.
- Photo patches are weak at this scale: a 25 mm floater at 5 m is about a pixel of parallax at 20 degrees.
- A check using the same depth that made a piece is circular and useless (see-through 0.04 everywhere).
- These detectors are measured on one scene. Thresholds must be set elsewhere.
- Depth-view support as a cleanup filter on Truck: F 54.72 with holes 6.3%, against 54.84 and 10.5% with a plain size
  cutoff. A size cutoff relative to the largest piece deletes real surface when a fine voxel fragments the mesh.

## Judging against held-out photos

- A fit matches its own training photos, so those cannot expose what it invented. Hold some out.
- `gaussian_refine.py --hold-out-every N` (added 2026-11-06) writes each Gaussian's effect on photos it never saw: the
  gradient of held-out L1 error by opacity, after matching exposure per photo. It costs one backward pass per photo.
- **That first-order score failed as a floater detector on Truck:** it was positive on 94% of good pieces and 42% of the
  worst floaters. Lower opacity reduces held-out error nearly everywhere, so the sign says little. Do not reuse it
  without a better test. Removing a piece and re-rendering has not been tried.

## Mesh and Gaussian loop (planned, not built)

- The mesh guides the Gaussians, the Gaussians render extra views for the mesh, and the original photos judge.
- A static scene needs only 3D Gaussians, so no time axis is used here. A thesis model on moving scenes would.
- Rendered views add no new measurements: they can recover surface the Gaussians hold and the mesh lost, not surface no
  photo saw.
- Measured on Truck: of laser surface in the mesh's holes, Gaussian centres lie within 25 mm of 37% (97.5% elsewhere) and
  within 10 mm of 5.6%. Centres only, on one scene. So rendered views would recover a minority of holes there, though the
  photos do see that surface. Seeding 5x more Gaussians did not help: 1.9 M Gaussians at a fixed 3,000 iterations scored 47.2
  against 54.8 from a good start, and 40.3 against 41.8 from a bad one.
- A loop judged only by itself can confirm its own errors: keep real photos as the judge, and hold some out entirely.

## Licences to check before publishing thesis code

- PGSR, 2DGS and MILo: research and non-commercial use only. They are comparisons here, not part of the pipeline.
- gsplat: Apache-2.0, used by our pass.
- nvdiffrast: licence to be checked before use.

## 2026-11-12: filtering (EKF / UKF) versus bundle adjustment
Asked whether an EKF or UKF could be combined with COLMAP. Offline, with every photo available, bundle adjustment (joint
nonlinear least squares, relinearised) is the better estimate; filters linearise once and marginalise the past, and
filter-based monocular SLAM is known to be less accurate per unit of compute (Strasdat, Montiel and Davison, "Real-time
monocular SLAM: Why filter?", ICRA 2010). For a real-time free-viewpoint system, where frames arrive in order and a full
bundle adjustment per frame is unaffordable, a filter or a sliding-window optimiser (as in visual-inertial odometry) is the
standard tool, and the right place to fuse an IMU if the capture rig has one. Two ideas carried into the offline project:
per-point uncertainty (the covariance a filter would carry, here from each track's geometry) as weights for sparse-point
anchors, and a motion-smoothness prior in bundle adjustment (the batch form of a filter's motion model) against per-frame
camera jitter.

## RL to match a shifting 3D asset from monocular vision (user idea, 2026-11-13)

The user: "what about using an rl model whos goal is to match a shifting 3d asset based only on monocular vision" - to revisit
after the judge work. Two readings: (1) RL as the judge's decision-maker - discrete choices (which source, keep or revert a
switch, where to look next) rewarded by a delayed, non-differentiable measure of the fused product (e.g. the held-out-view
score, `runs/tnt_diag/heldout_score.py`); (2) an agent keeping its own 3D model matched to a moving or deforming asset seen
by one camera - close to the real-time FVV thesis. Related: next-best-view / active reconstruction with RL (e.g. SCONE,
MACARONS), learned iterative optimisers (RAFT-style refinement), analysis-by-synthesis tracking of deformable objects; the
combination (monocular, moving target, reward from 3D agreement) looks open. Training across many scenes is allowed
(corrected 2026-11-13: an earlier note claimed the project rules it out - it does not; the rules are the dev / test split,
no tuning on single datasets, and per-scene adaptive decisions instead of fixed thresholds; the per-scene judge was a design
choice, and the pipeline already uses many cross-scene models). It must never train on the test scenes and its training data
must be diverse; per scene, the reward can also be the scene's own held-out evidence. A reward is only as good as its measurement: first the held-out-view score must be shown
to track the laser (calibration of 2026-11-13), or an agent would learn to game it as the judges learned to please the
sparse points.

### Mixing scan datasets with a custom posable 3D-asset dataset (user idea, 2026-11-13)

Posable (rigged) assets give exact geometry in every pose and the true per-vertex motion between frames - an exact 3D reward
for an agent matching a shifting asset, which static laser scans cannot give. Usual recipe: synthetic for dense, exact
supervision and dynamics, with randomised lighting, materials, camera noise and blur against the sim-to-real gap; real scans
for realism and as held-out tests, never trained on. They can train a cross-scene model (allowed, if never on the test scenes and with diverse data),
and they can also test measurements: shift a posed asset's surface by a known 0.1 mm, render, and see whether the held-out-view score responds -
the sub-millimetre observability question real scans (+-2 mm TnT, 0.14 mm DTU) cannot settle. Sources (licences first; NC
allowed but isolated and listed in the README): Objaverse / Objaverse-XL (mixed), Mixamo rigs (no redistribution of raw
assets), SMPL-X (NC), DeformingThings4D (research only), Kubric and PointOdyssey (synthetic pipelines with animated content
and dense ground truth), BlendedMVS (real scans re-rendered). The project's former Blender pipeline (Poly Haven, Google Scanned
Objects; recon/inputs/synthetic, recon/inputs/gso, removed when the project narrowed to peer benchmarks) is in git history as a
starting point for a posable-asset generator.
