<p align="center"><img src="docs/assets/logo.png" alt="Splatypus logo" width="140"></p>

<h1 align="center">Splatypus</h1>
<p align="center"><b>Calibration-free surface reconstruction from photographs</b><br>
<i>photos or a video in, a mesh out: no calibration, no poses, no depth sensor</i></p>

<p align="center"><b><a href="https://brownjordan317.github.io/splatypus/">🌐 Project page</a></b>: the method animated on
real data, interactive comparisons with PGSR, figures and gallery</p>

---

Splatypus turns a folder of photographs or a video into a mesh. It estimates the cameras and lens itself (SuperPoint +
LightGlue matching, COLMAP). Depth comes from several networks (VGGT, Depth Anything 3, MoGe, π³), photometric fusion
and our own GPU plane search. Every depth source is only a *candidate*: a planar Gaussian fit against all the photos
settles the surface, pulled towards each candidate only where it agrees across views. An evidence anchor removes
unsupported background, and an adaptive tiled TSDF meshes the result. It is an offline pipeline, not a live SLAM
tracker.

| | |
|---|---|
| **No calibration** | Cameras and lens come from the images. Tanks and Temples mean F 57.2 with our estimated cameras, above every published peer with the dataset's reference cameras (best: PGSR 52, Gomez et al. uniform sampling, six scenes). Every result is reported under both camera protocols. |
| **Accurate** | Ahead of PGSR on 6 of 7 Tanks and Temples scenes under both camera protocols, all three test scenes included. DTU 0.456 mm Chamfer (calibrated), ahead of PGSR (0.52) and every published peer listed; the DiGS preprint reports 0.46. |
| **Fast** | Tanks and Temples Truck, 251 photos, one RTX 4090: 39 min from photographs to mesh (25 min to the trained model), camera estimation and every depth network included. |
| **Any depth network** | No per-model weight. Adding π³, MoGe, Depth Anything 3 and VGGT to the final recipe changed no development score beyond noise; removing the plane search cost every scene. Your own model takes one command ([§5](#5-adding-a-depth-model)). |

## Contents

1. [Results](#1-results)
2. [How it works](#2-how-it-works)
3. [Quick start](#3-quick-start)
4. [Your own capture](#4-your-own-capture)
5. [Adding a depth model](#5-adding-a-depth-model)
6. [Benchmarks](#6-benchmarks)
7. [Code map](#7-code-map)
8. [Licences of components](#8-licences-of-components)
9. [Credits](#9-credits)

New to the code? [docs/OVERVIEW.md](docs/OVERVIEW.md) is a ten-minute tour.

## 1. Results

### DTU

Mean Chamfer distance (mm, lower is better), all 15 scans, scored with DTUeval-python's own sampling as published
methods report it:

| Method | Cameras | Chamfer |
|---|---|---|
| 3DGS | calibrated | 1.96 |
| SuGaR | calibrated | 1.33 |
| VolSDF | calibrated | 0.86 |
| NeuS | calibrated | 0.84 |
| 2DGS | calibrated | 0.80 |
| GOF | calibrated | 0.74 |
| Neuralangelo | calibrated | 0.61 |
| QGS | calibrated | 0.54 |
| PGSR | calibrated | 0.52 |
| DiGS (preprint) | calibrated | 0.46 |
| **Splatypus** | calibrated | **0.456** |
| **Splatypus** | **estimated from the images** | 0.752 |

- Peers report DTU only with its calibrated cameras, so the like-for-like comparison is the calibrated column. No peer
  number with estimated cameras exists to compare the 0.752 against.
- On the 12 scans never used for development: 0.436 mm calibrated, 0.699 mm estimated. After a scaled alignment the shape
  Chamfer is 0.418 mm estimated against 0.414 calibrated, within 0.02 mm on every test scan: estimated cameras cost scale
  and placement, not shape.

### Tanks and Temples

F-score (%, higher is better) with Gomez et al.'s uniform surface sampling, against PGSR re-run on the same machine with
the same images and cameras:

| Scene | Split | Ours, estimated cameras | PGSR, estimated cameras | Ours, reference cameras | PGSR, reference cameras |
|---|---|---|---|---|---|
| Truck | dev | **65.87** | 61.43 | **65.91** | 62.81 |
| Ignatius | dev | **84.55** | 82.44 | **84.13** | 79.26 |
| Caterpillar | dev | **57.28** | 46.91 | **55.18** | 45.76 |
| Barn | dev | 49.82 | **53.14** | 61.92 | **66.01** |
| Meetingroom | test | **40.85** | 33.00 | **37.96** | 33.84 |
| Courthouse | test | **44.85** | 28.57 | **36.39** | 25.14 |
| Church | test | **49.12** | 42.96 | **49.17** | 41.80 |

- Development scenes were used for design decisions. Test scenes were run once.
- Identical runs of our pipeline differ by up to 2.4 F (Truck), so smaller differences are ties.
- The official reference trajectories of Courthouse (frames 291–401 and 794–880) and Church (frames 388–399 and
  427–458) contain misregistered segments. Leaving those frames out for both methods gives Courthouse 39.47 against
  25.55 and Church 49.92 against 45.05.
- Over the six scenes in Gomez et al.'s table, our reference-camera mean is 56.9, against 52 for PGSR and 48 for
  Gaussian Wrapping as published there.

### Drop-in test

F-score change against the recipe as it was before its last change (2026-12-11), on the Tanks and Temples development scenes (our cameras / reference cameras).
Run-to-run noise: Truck 2.4, Ignatius 0.7, Caterpillar 2.0, Barn 1.3.

| Change | Truck | Ignatius | Caterpillar | Barn |
|---|---|---|---|---|
| + π³, MoGe, Depth Anything 3, VGGT | −0.6 / −0.1 | +0.1 / +0.2 | −1.1 / −0.1 | −1.0 / +0.3 |
| − our plane search | −4.5 / −5.2 | −1.6 / −2.1 | −9.4 / −8.6 | −3.2 / −5.0 |
| + laser scan as a candidate (our cameras) | tie | tie | +1.9 | +7.9 |

Adding four networks stays within noise on every scene and protocol; with one candidate kept per pixel, DTU Chamfer moves
by at most 0.006 mm. Removing the strongest source costs every scene. A better source is used where it is better: the
laser scan lifts Barn from 50.20 to 58.08 (measured before the recipe's last change), above PGSR's 53.14.

## 2. How it works

Every stage is a Python module run by the Makefile, and every arrow is a file in the run folder, so each stage can be
rerun, inspected or replaced on its own. The [project page](https://brownjordan317.github.io/splatypus/#how) shows each
stage on real data.

| Stage | What it does | Module |
|---|---|---|
| **1. Cameras** | SuperPoint + LightGlue matches, COLMAP poses and lens; focal refined per frame | `recon.cameras.solve` |
| **2. Depth candidates** | VGGT, Depth Anything 3 and MoGe depth, each grounded to the SfM points with the same scale-and-shift fit | `recon.depth.batch` |
| | Photometric fusion (per-pixel NCC winner), plane-sweep refinement (±0.6%, slanted patches), cross-view check | `recon.depth.fusion`, `recon.depth.consistency` |
| | Consensus check over the whole sequence; π³ seed; covisible GPU plane search (ours) | `recon.depth.consensus`, `recon.depth.multiview` |
| **3. Gated Gaussian fit** | Planar Gaussian fit (10,000 steps, PGSR's losses) against every photo; each candidate pulls only where it passes the static gate (agrees across the six nearest views) and the dynamic gate (within about 0.5% of what the fit renders); SAM 3 outlines for glass and chrome | `recon.depth.gaussian_refine` |
| | Evidence anchor: keep fitted depth only where the plane search supports it (whole scenes) | `recon.depth.anchor` |
| **4. Mesh** | Adaptive tiled TSDF (each region's voxel follows its own pixel footprint), object extraction, cleanup, light copy | `recon.surface.tsdf`, `recon.surface.simplify` |

Against the laser scan, no network alone gets more than 21% of the pixels within the benchmark's threshold; the fit,
pulled towards whichever candidate agrees across views, gets 29–47%.

## 3. Quick start

> **Needs:** Linux · a CUDA GPU (24 GB was used for everything above) · Python 3.12 with CUDA-enabled PyTorch ·
> COLMAP 3.9.1 (`~/.local/colmap-3.9.1`, or set `COLMAP=`)

```bash
make setup                          # one-time: Python dependencies and model weights
make setup-gaussian                 # one-time: the gsplat environment for the Gaussian fit
make construct /path/to/images      # photos or a video -> mesh
make test                           # the unit tests
```

The mesh lands in `runs/scans/<name>/mesh/`. Models whose dependencies conflict run in their own environments (SAM 3:
`SAM3_PYTHON`, default `~/.venvs/me566-sam3`).

## 4. Your own capture

```bash
make construct /path/to/images                   # or: make construct video.mp4
make construct /path/to/images SCAN_SCENE=1      # a whole scene, no object masks
```

| Topic | Default | Change it with |
|---|---|---|
| **Frames** | Image folders are sorted numerically. Video is sampled at 6 fps, keeping the sharpest frame per window. Working frames are at most 1200 px; full-resolution copies are kept for matching, photometric checks and texture. | `SCAN_FPS`, `SCAN_START` / `SCAN_END` (s), `SCAN_MAX_EDGE` |
| **Cameras** | Focal length refined per frame (phone lenses refocus). | `PER_FRAME_FOCAL=` for one shared focal |
| **Scale** | Arbitrary: the median scene depth is normalised to 6.5 units. | — |
| **Masks** | [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) masks the most prominent object. | `SCAN_MASKS=dir` · `SCAN_MASK_COMMAND='prog {frames} {output}'` · `SCAN_COMPLETE_MASKS=1` · `SCAN_REFINE_MASKS=1` (SAM-HQ) · `SCAN_SCENE=1` (none) |
| **Speed** | Full recipe. | `SCAN_BASE_ONLY=1` stops after the first pass: much faster, patchier on glossy or textureless objects |
| **Intermediates** | Deleted at the end. | `KEEP_INTERMEDIATE=1` |

Masks slightly too generous cost far less than masks slightly too tight.

**Outputs** in `runs/scans/<name>/`:

```text
mesh/object.ply        the object
mesh/object.glb        textured
mesh/scene.ply         the whole scene
mesh/scene_light.ply   background trimmed, faces merged within the pixel footprint
points/                coloured point clouds
```

PLYs use 32-bit positions and normals with 8-bit vertex colours.

## 5. Adding a depth model

Any network that predicts per-photo depth (or disparity), at any scale and resolution, becomes one more gated candidate,
with no code changes:

```bash
# 1. keep the working frames and camera solve
make construct /path/to/images KEEP_INTERMEDIATE=1

# 2. run your model on RUN/prepared/frames/, one map per frame with the same stem:
#    MY_DEPTH/<frame>.npy  (.npz, 16-bit .png, .tif, .exr; 0 = no depth)

# 3. ground it like the built-in networks (scale-and-shift to the camera solve's points;
#    frames that miss the points by more than 3% are left out)
python3 -m recon.depth.import_depth RUN/prepared MY_DEPTH --model RUN/poses/sparse_txt --output-dir RUN/depth/mine
#    add --space inverse for disparity-like output

# 4. retrain the final pass with the new candidate
rm -rf RUN/depth/final RUN/depth/final_anc RUN/recipe.json
make construct /path/to/images RECIPE_PRIORS='mine=RUN/depth/mine'     # several: RECIPE_PRIORS='a=DIR_A b=DIR_B'
```

The fit reads `<frame>_grounded.npy` in map units, so any tool can also write that file directly. The gate settings are
the `--prior*` options of `python3 -m recon.depth.gaussian_refine --help`.

## 6. Benchmarks

**DTU.** `make prepare-dtu DTU_SOURCE=/path/to/dtu` builds the scans. The source folder holds the NeuS release
(`neus/dtu_scan<N>/`) and the official evaluation data (`Points/`, `SampleSet/`). Then, per scan:

```bash
make recipe SCENE=scan24 RUN=runs/real/dtu/scan24 DATA=runs/real/dtu_dataset SEQ_ROOT=runs/real/dtu_benchmark PER_FRAME_FOCAL=
make evaluate-dtu SCENE=scan24 RUN=runs/real/dtu/scan24 DATA=runs/real/dtu_dataset SEQ_ROOT=runs/real/dtu_benchmark \
    PER_FRAME_FOCAL= OBJECT_DEPTH_INPUT=runs/real/dtu/scan24/depth/final
```

`recon.evaluation.metrics.dtu` reports the official Chamfer (`--sampling grid` for DTUeval-python's own sampling), the
shape Chamfer after a scaled alignment, and the size error that alignment removed.

**Tanks and Temples.** Whole-scene reconstruction (`OBJECT_TSDF=scene`, `TSDF_ARGS="--adaptive-voxel --bounds-cameras
1.1 --tiles 0"`), scored on `mesh/scene_light.ply` with Gomez et al.'s uniform-sampling evaluation
([TNTUniScanEvals](https://github.com/diego1401/TNTUniScanEvals), not included). For the reference-camera protocol,
`recon.cameras.reference` substitutes the benchmark's reference trajectory (`--skip-missing` leaves out frames without a
reference pose).

## 7. Code map

| Package | What is in it |
|---|---|
| `recon/inputs/` | your image folder or video (`capture/`), DTU preparation (`dtu/`) |
| `recon/masks/` | object masks: `birefnet` (automatic), `sam_hq` (edge refinement) |
| `recon/cameras/` | `matching` (SuperPoint + LightGlue), `sfm` (COLMAP), `solve`, `export`, `reference` |
| `recon/depth/` | `batch`, `grounding`, `import_depth` (any model as a candidate), `monocular/`, `multiview/` (VGGT, DA3, π³, the plane search), `fusion/`, `consistency`, `consensus`, `gaussian_refine` (the fit; reading guide at its top), `anchor`, `specular_*` (SAM 3 outlines) |
| `recon/surface/` | `tsdf` (adaptive tiled TSDF), `object`, `clean`, `denoise`, `points`, `texture`, `simplify`, `preview` |
| `recon/evaluation/` | `metrics/` (DTU, Tanks and Temples, poses), `diagnostics/`, `benchmark/`, `baselines/` |
| `recon/apps/` | entry points: `construct`, `view_ply` |
| `recon/common/` | cameras, COLMAP text models, PLY I/O, progress display |

`tests/` mirrors `recon/` (`make test`). The `Makefile` is the stage graph (`make help`). `third_party/` (peer
checkouts) and `runs/` (data, weights and outputs) are not tracked.

## 8. Licences of components

The default pipeline uses models with **non-commercial** licences, and anyone running it inherits those terms. Weights
are downloaded by `make setup` and never committed. Each non-commercial model sits in its own module and stage, so it can
be swapped for a commercially licensed alternative. Code from non-commercial repositories is called as a separate
dependency and never copied into this project. Adapted code is credited where it is used and in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

| Component | Stage | Licence | Commercial alternative |
|---|---|---|---|
| COLMAP | Poses | BSD-3-Clause | — |
| LightGlue | Matching | Apache-2.0 | — |
| SuperPoint weights | Keypoints | Magic Leap, non-commercial | ALIKED (BSD-3-Clause), DISK (Apache-2.0) |
| VGGT-1B | Depth | CC BY-NC 4.0 | VGGT-1B-Commercial, DA3-Base (Apache-2.0) |
| DA3-Giant (code Apache-2.0) | Depth | CC BY-NC 4.0 | DA3-Base (Apache-2.0) |
| MoGe-3 | Background depth | MIT | — |
| π³X (code BSD-3-Clause) | Seed for the plane search | CC BY-NC 4.0 weights | — |
| SAM 3 | Glass and chrome outlines in the final recipe | SAM License (Meta) | — |
| BiRefNet | Automatic masks | MIT | — |
| SAM-HQ | Optional mask refinement | Apache-2.0 | — |
| gsplat | The Gaussian fit | Apache-2.0 | — |
| libigl, xatlas, pyfqmr | Watertight closure, UV unwrapping, simplification | MPL-2.0, MIT, MIT | — |
| Open3D, PyTorch, SciPy, rich, tqdm, halo | Fusion, utilities | MIT / BSD | — |
| PGSR, 2DGS (`recon/evaluation/baselines`) | Comparisons only | Research / non-commercial | — |

## 9. Credits

- **Structure from motion and stereo:** COLMAP (Schönberger and Frahm, CVPR 2016; Schönberger et al., ECCV 2016).
  SuperPoint (DeTone et al., CVPRW 2018), LightGlue (Lindenberger et al., ICCV 2023). PatchMatch Stereo (Bleyer et al.,
  BMVC 2011), plane sweep (Collins, CVPR 1996), visibility-based depth fusion (Merrell et al., ICCV 2007).
- **Depth networks:** VGGT (Wang et al., CVPR 2025), Depth Anything 3 (Lin et al., 2025), MoGe (Wang et al., CVPR 2025),
  π³ (Wang et al., ICLR 2026). Scale-and-shift alignment after MiDaS (Ranftl et al., TPAMI 2022).
- **Gaussian surface fitting:** 3D Gaussian Splatting (Kerbl et al., SIGGRAPH 2023), gsplat (Ye et al., JMLR 2025),
  PGSR (Chen et al., TVCG 2024), whose losses our planar fit reimplements.
- **Segmentation:** SAM 3 (Carion et al., ICLR 2026), BiRefNet (Zheng et al., CAAI AIR 2024), SAM-HQ (Ke et al.,
  NeurIPS 2023).
- **Meshing:** TSDF fusion (Curless and Levoy, SIGGRAPH 1996), Open3D (Zhou et al., 2018), Taubin smoothing (SIGGRAPH
  1995), bilateral normal filtering (Zheng et al., TVCG 2011; Sun et al., TVCG 2007).
- **Evaluation:** DTU (Jensen et al., CVPR 2014; Aanæs et al., IJCV 2016; images and cameras from the NeuS release, Wang
  et al., NeurIPS 2021), Tanks and Temples (Knapitsch et al., SIGGRAPH 2017), uniform-sampling F-score (Gomez et al.,
  arXiv 2604.07337, 2026). Alignment: Umeyama (TPAMI 1991), ICP (Besl and McKay, TPAMI 1992).
