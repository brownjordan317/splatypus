# How Splatypus works

A ten-minute tour for someone new to the code. The paper (`paper/main.tex`) explains why each part exists and what it
is worth; [PIPELINE.md](PIPELINE.md) documents every option; [LOG.md](LOG.md) holds every measurement, dated.

## The idea in one paragraph

Photographs go in, a mesh comes out, and nothing else is needed: no calibration, no poses, no depth sensor. The cameras
are estimated from the photos. Depth networks guess the depth of each photo, but no network is trusted as given: every
guess, and our own multi-view stereo, becomes a *candidate* that has to agree across views and with the photographs.
A planar Gaussian fit to all the photos then settles the surface, pulled towards each candidate only where that
candidate is consistent, and a TSDF turns the fitted depth into a mesh. Because every candidate meets the same tests,
a new depth model can be dropped in without code changes.

## The stages, in order

Every stage is a Python module run by the Makefile, and every arrow is a file in the run folder (`RUN/`), so each stage
can be rerun, inspected or replaced on its own. `make construct /path/to/images` runs them all.

**Cameras**

| Stage | Module | Writes |
|---|---|---|
| Prepare the photos or video (working frames, full-resolution copies, masks) | `recon.inputs.capture.prepare` | `prepared/` |
| Camera poses and lens: SuperPoint + LightGlue matches, COLMAP | `recon.cameras.solve` | `poses/sparse_txt/` (COLMAP text model) |
| Trajectory export | `recon.cameras.export` | `poses/export/trajectory.csv` |

**First pass: depth from networks, checked across views**

| Stage | Module | Writes |
|---|---|---|
| VGGT, Depth Anything 3 and MoGe depth, each scaled to the sparse points (one process) | `recon.depth.batch` → `multiview.vggt`, `multiview.da3`, `monocular.moge` | `depth/vggt/`, `depth/da3/`, `depth/moge_scene/` |
| Photometric fusion: per pixel, the candidate whose patches match the neighbouring photos best | `recon.depth.fusion.filter` | `depth/fused/` |
| Plane-sweep refinement (±0.6%, slanted patches) | `recon.depth.fusion.refine` | `depth/fused_refined/` |
| Cross-view check (drop depth other views see through) and point clouds | `recon.depth.consistency`, `recon.surface.points` | `depth/consistent/`, `points/` |

**Final recipe: the depth that is meshed** (`make recipe`)

| Stage | Module | Writes |
|---|---|---|
| Consensus check over the whole sequence | `recon.depth.consensus` | `depth/consensus/` |
| π³ depth, a seed for the plane search | `recon.depth.multiview.pi3` | `depth/pi3/` |
| Covisible plane search: our GPU multi-view stereo | `recon.depth.multiview.propagate` | `depth/j_seed_cv/` |
| Outline pass: a short Gaussian fit (3,000 steps) | `recon.depth.gaussian_refine` | `depth/j_full/` |
| SAM 3 finds glass and chrome; their outlines are linked across frames and verified | `recon.depth.specular_detect`, `recon.depth.specular_objects` | `depth/sdet/`, `depth/sobj/` |
| **Planar Gaussian fit** (10,000 steps) with the gated candidates: the plane search, the consensus depth, and any `RECIPE_PRIORS` | `recon.depth.gaussian_refine` (reading guide at the top of the file) | `depth/final/` |
| Evidence anchor: keep fitted depth only where the plane search supports it (whole scenes) | `recon.depth.anchor` | `depth/final_anc/` |

**Meshing**

| Stage | Module | Writes |
|---|---|---|
| Adaptive tiled TSDF: each region's voxel follows its own pixel footprint | `recon.surface.tsdf` | `work/scene.ply` |
| Object extraction (mask votes), cleanup, denoising | `recon.surface.object`, `.clean`, `.denoise` | `mesh/object.ply`, `mesh/scene.ply` |
| Light copy (background trimmed, faces merged within the pixel footprint) | `recon.surface.simplify` | `mesh/scene_light.ply` (the benchmark scores use a copy made the same way, `scene_light2.ply`) |

## The one idea to understand: gated candidates

In the Gaussian fit, each candidate depth map `D_c` pulls the rendered depth `D` towards it, but every pixel's pull is
weighed by two gates: a *static* gate, how well that candidate agrees with itself across the six nearest views, and a
*dynamic* gate, how close it is to what the fit currently renders (within about 0.5%). A candidate that is wrong
somewhere loses its vote there instead of dragging the surface off. Nothing in the gates depends on which model made
the candidate, which is why adding four more networks changed no score beyond noise, removing the plane search cost
every scene, and a better source (the laser scan) raised the weakest one. Code: `Priors` in
`recon/depth/gaussian_refine.py`; equation (2) in the paper.

## Adding your own depth model

Run it on `RUN/prepared/frames/`, then `python3 -m recon.depth.import_depth` (it scales your depth to the camera solve
as the built-in networks are scaled), then `make construct ... RECIPE_PRIORS='mine=DIR'`. The README's "Adding a depth
model" has the exact commands.

## How results are measured

- **DTU** (15 scans, laser references): the official Chamfer distance in millimetres, plus a *shape* Chamfer after a
  scaled alignment and the *size error* that alignment removed (`recon.evaluation.metrics.dtu`). With estimated
  cameras the scale is unknown, so shape and size are reported apart.
- **Tanks and Temples** (laser references): F-score with Gomez et al.'s uniform surface sampling
  (`third_party/TNTUniScanEvals`, run unmodified), which does not reward dense meshes.
- **Every result twice:** with the cameras we estimate, and with the dataset's calibrated or reference cameras.
- **Development and test:** decisions only on DTU scans 24, 37, 63 and Tanks and Temples Truck, Ignatius (plus Barn and
  Caterpillar for diagnosis); the other DTU scans, Meetingroom, Courthouse and Church are run once.

## Where to go next

- `recon/`: one package per stage, in pipeline order (`inputs`, `masks`, `cameras`, `depth`, `surface`,
  `evaluation`); every module starts with a docstring saying what it does and what it reads and writes.
- `Makefile`: the stage graph (`make help` lists the targets).
- `experiments/README.md`: which script produced each number and figure in the paper.
- `tests/`: mirrors `recon/`; `make test` runs it.
