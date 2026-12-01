<p align="center"><img src="docs/assets/logo.png" alt="Splatypus logo" width="160"></p>

# Splatypus: calibration-free surface reconstruction from photographs

Splatypus turns a folder of photographs or a video into a mesh, with no calibration, poses or depth sensor. It estimates
the cameras and lens itself (SuperPoint + LightGlue matching, COLMAP). Depth comes from several networks (VGGT, Depth
Anything 3, MoGe, π³), photometric fusion and our own GPU plane search. A planar Gaussian fit then refines that depth
against every photo. An evidence anchor removes unsupported background, and an adaptive tiled TSDF meshes the result.
It is an offline pipeline, not a live SLAM tracker.

- **No calibration needed.** Every result below is reported twice: with cameras estimated from the images, and with the
  dataset's calibrated or reference cameras, as published methods use.
- **Any depth network can be added.** Each depth source is only a *candidate*, trusted per pixel by its own agreement
  across views and with the current fit, with no weight tuned per model. Adding four more networks to the final recipe
  changed no development score beyond the measured noise; removing the strongest source cost every scene. Bringing your
  own model takes one command and one `make` variable ([Adding a depth model](#adding-a-depth-model)).
- **Fast to a trained model.** On Tanks and Temples Truck (251 photos, one RTX 4090), photographs to the trained model,
  camera estimation and every depth network included, takes 24 minutes.

New to the code? [docs/OVERVIEW.md](docs/OVERVIEW.md) is a ten-minute tour.

## Results

**DTU**, mean Chamfer distance (mm, lower is better), all 15 scans, scored with DTUeval-python's own sampling as
published methods report it:

| Method | Cameras | Chamfer |
|---|---|---|
| 3DGS | calibrated | 1.96 |
| SuGaR | calibrated | 1.33 |
| NeuS | calibrated | 0.84 |
| 2DGS | calibrated | 0.80 |
| GOF | calibrated | 0.74 |
| Neuralangelo | calibrated | 0.61 |
| PGSR | calibrated | 0.53 |
| **Splatypus** | calibrated | **0.456** |
| **Splatypus** | **estimated from the images** | 0.752 |

On the 12 scans never used for development: 0.436 mm calibrated, 0.699 mm estimated. After a scaled alignment the shape
agrees within 0.02 mm between the two camera protocols on every test scan: the difference is scale and placement, not
shape.

**Tanks and Temples**, F-score (%, higher is better) with Gomez et al.'s uniform surface sampling, against PGSR re-run on
the same machine with the same images and cameras:

| Scene | Split | Ours, estimated cameras | PGSR, estimated cameras | Ours, reference cameras | PGSR, reference cameras |
|---|---|---|---|---|---|
| Truck | dev | **65.34** | 61.43 | **66.21** | 62.81 |
| Ignatius | dev | **84.77** | 82.44 | **84.28** | 79.26 |
| Caterpillar | dev | **56.36** | 46.91 | **54.19** | 45.76 |
| Barn | dev | 50.20 | **53.14** | 60.92 | **66.01** |
| Meetingroom | test | **38.91** | 33.00 | **36.73** | 33.84 |
| Courthouse | test | **42.28** | 28.57 | **27.44** | 25.14 |
| Church | test | **43.94** | 42.96 | **44.61** | 41.80 |

Development scenes were used for design decisions; test scenes were run once. Identical runs of our pipeline differ by
up to 2.4 F (Truck), so smaller differences are ties. The official reference trajectories of Courthouse (frames 291–401
and 794–880) and Church (frames 388–399 and 427–458) contain misregistered segments; leaving those frames out for both
methods gives Courthouse 39.26 against 25.55 and Church 44.47 against 45.05. Over the six scenes in Gomez et al.'s
table, our reference-camera mean is 55.0, against 52 for PGSR and 48 for Gaussian Wrapping as published there.

## Quick start

Needs Linux, a CUDA GPU (24 GB was used for everything above), Python 3.12 with CUDA-enabled PyTorch, and COLMAP 3.9.1
(`~/.local/colmap-3.9.1`, or set `COLMAP=`).

```bash
make setup                          # one-time: Python dependencies and model weights
make setup-gaussian                 # one-time: the gsplat environment for the Gaussian fit
make construct /path/to/images      # photos or a video -> mesh
make test                           # the unit tests
```

`make construct` runs the whole method: cameras and lens from the images; the first pass (VGGT, Depth Anything 3 and
MoGe depth, photometric fusion, plane-sweep refinement, the cross-view check); then the final recipe (`make recipe`:
consensus check, π³ seed, covisible plane search, SAM 3 outlines, the planar Gaussian fit with its gated depth
candidates, the evidence anchor on whole scenes) and the adaptive TSDF. The mesh lands in `runs/scans/<name>/mesh/`.
SAM 3 runs in its own environment (`SAM3_PYTHON`, default `~/.venvs/me566-sam3`), as do the other models whose
dependencies conflict.

## Reconstruct your own capture

```bash
make construct /path/to/images        # or: make construct video.mp4
make construct /path/to/images SCAN_SCENE=1      # a whole scene, no object masks
```

- **Frames:** an image folder is sorted numerically. A video is sampled at `SCAN_FPS` (default 6), keeping the sharpest
  frame of each window; `SCAN_START=` / `SCAN_END=` (seconds) use part of it. Working frames are resized to at most
  `SCAN_MAX_EDGE` (1200); full-resolution copies are kept for matching, photometric checks and texture.
- **Cameras:** intrinsics and poses are estimated from the images. Phone lenses refocus during capture, so the focal
  length is refined per frame; for a fixed-focus camera set `PER_FRAME_FOCAL=` to keep one shared focal.
- **Scale:** the mesh has arbitrary scale (the camera model is normalised to a median scene depth of 6.5 units).
- **Masks:** by default [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) masks the most prominent object in every frame.
  Alternatives: `SCAN_MASKS=/path/to/masks` (your own binary masks, same file stems), `SCAN_MASK_COMMAND='program {frames}
  {output}'` (any external mask generator), `SCAN_COMPLETE_MASKS=1` (fill parts your masks miss with BiRefNet foreground),
  `SCAN_REFINE_MASKS=1` (refine edges with SAM-HQ), `SCAN_SCENE=1` (no masks). Masks slightly too generous cost far less
  than masks slightly too tight.
- **Outputs** (`runs/scans/<name>/`): `mesh/object.ply`, `mesh/object.glb` (textured), `mesh/scene.ply`,
  `mesh/scene_light.ply` (background trimmed, faces merged within the pixel footprint) and coloured point clouds in
  `points/`. PLYs use 32-bit positions and normals with 8-bit vertex colours. Intermediates are deleted at the end unless
  `KEEP_INTERMEDIATE=1`.
- `SCAN_BASE_ONLY=1` stops after the first pass: much faster, but patchier on glossy or textureless objects.

## Adding a depth model

Any network that predicts per-photo depth (or disparity), at any scale and resolution, can be added as one more
candidate for the final Gaussian fit, without code changes:

1. Build a run with `KEEP_INTERMEDIATE=1` (for example `make construct /path/to/images KEEP_INTERMEDIATE=1`), so its
   working frames and camera solve stay on disk.
2. Run your model on the working frames, `RUN/prepared/frames/<frame>.png`, and save one map per frame with the same
   stem: `MY_DEPTH/<frame>.npy` (or `.npz`, 16-bit `.png`, `.tif`, `.exr`). Zero or invalid values mean "no depth".
3. Import it. This grounds every frame to the camera solve's sparse points exactly as the built-in networks are
   grounded (a robust scale-and-shift fit; frames that miss the points by more than 3% are left out):
   ```bash
   python3 -m recon.depth.import_depth RUN/prepared MY_DEPTH --model RUN/poses/sparse_txt --output-dir RUN/depth/mine
   #   add --space inverse for disparity-like output
   ```
4. Give it to the final pass, beside the two default candidates (the plane search and the consensus depth):
   ```bash
   rm -rf RUN/depth/final RUN/depth/final_anc RUN/recipe.json     # retrain the final pass with the new candidate
   make construct /path/to/images RECIPE_PRIORS='mine=RUN/depth/mine'
   ```
   Several models: `RECIPE_PRIORS='a=DIR_A b=DIR_B'`.

Every candidate meets the same gates (agreement across neighbouring views, closeness to the current fit), so a model
that is wrong somewhere loses its vote there instead of pulling the surface off. The format the fit reads is
`<frame>_grounded.npy` in map units, which any other tool may also write directly. The gates are the `--prior*` options
of `python3 -m recon.depth.gaussian_refine --help`.

## Benchmarks

- **DTU:** `make prepare-dtu DTU_SOURCE=/path/to/dtu` builds the scans; the folder holds the NeuS release
  (`neus/dtu_scan<N>/`) and the official evaluation data (`Points/`, `SampleSet/`). Then, per scan, `make recipe SCENE=scan24 RUN=runs/real/dtu/scan24
  DATA=runs/real/dtu_dataset SEQ_ROOT=runs/real/dtu_benchmark PER_FRAME_FOCAL=` and `make evaluate-dtu` with the same
  variables and `OBJECT_DEPTH_INPUT=RUN/depth/final`. `recon.evaluation.metrics.dtu` reports the official Chamfer
  (`--sampling grid` for DTUeval-python's own sampling), the shape Chamfer after a scaled alignment, and the size error
  that alignment removed.
- **Tanks and Temples:** whole-scene reconstruction (`OBJECT_TSDF=scene`, `TSDF_ARGS="--adaptive-voxel --bounds-cameras
  1.1 --tiles 0"`), scored with Gomez et al.'s uniform-sampling evaluation
  ([TNTUniScanEvals](https://github.com/diego1401/TNTUniScanEvals), not included) on `mesh/scene_light.ply`.
  `recon.cameras.reference` substitutes the benchmark's reference trajectory for the reference-camera protocol
  (`--skip-missing` leaves out frames without a reference pose).

## Code layout

| Path | Component |
|---|---|
| `recon/inputs/` | Inputs: `capture/` (your image folder or video), `dtu/` (benchmark preparation) |
| `recon/masks/` | Object masks: `birefnet` (automatic, or completion of supplied masks), `sam_hq` (boundary refinement) |
| `recon/cameras/` | Calibration and poses: `matching` (SuperPoint + LightGlue), `sfm` (COLMAP), `solve`, `export`, `reference` |
| `recon/depth/` | Depth: `grounding`, `import_depth` (any model's depth as a candidate), `monocular/` (MoGe), `multiview/` (VGGT, DA3, π³, the plane search `propagate`), `fusion/`, `consistency` and `consensus` (cross-view checks), `gaussian_refine` (the planar Gaussian fit with gated candidates; reading guide at the top), `anchor` (evidence anchor), `specular_detect` / `specular_objects` (SAM 3 outlines) |
| `recon/surface/` | Meshing: `tsdf` (adaptive tiled TSDF), `object` (mask votes), `clean`, `denoise`, `points`, `texture`, `simplify` (light scene mesh), `preview` (viewing copies of very large meshes) |
| `recon/evaluation/` | Measurement: `metrics/` (DTU, Tanks and Temples, poses), `diagnostics/`, `benchmark/`, `baselines/` |
| `recon/apps/` | Entry points (`construct`, `view_ply`) |
| `recon/common/` | Shared helpers: cameras, COLMAP text models, PLY I/O, progress display |
| `tests/` | Unit tests, mirroring `recon/` (`make test`) |
| `Makefile` | The stage graph: setup, reconstruction, evaluation and test commands (`make help`) |

`third_party/` (peer checkouts) and `runs/` (data, weights and outputs) are not tracked.

## Licences of components

The default pipeline uses models with **non-commercial** licences; anyone running it inherits those terms. Weights are
downloaded by `make setup` and never committed. Each non-commercial model sits in its own module and stage, so it can be
swapped for a commercially licensed alternative. Code from non-commercial repositories is called as a separate
dependency, never copied into this project. Code adapted from other projects is credited where it is used and in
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

## Credits

The methods, models and datasets this project builds on:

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
