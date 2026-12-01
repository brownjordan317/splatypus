<p align="center"><img src="paper/figures/logo/splatypus_256.png" alt="Splatypus logo" width="160"></p>

# Splatypus: calibration-free surface reconstruction from photographs

Splatypus turns a folder of photographs or a video into a mesh. It needs no calibration, poses or depth sensor. It
estimates the cameras and lens itself (SuperPoint + LightGlue matching, COLMAP). Depth comes from several networks
(VGGT, Depth Anything 3, MoGe, π³), photometric fusion and our own GPU plane search. A planar Gaussian fit then refines
that depth against every photo. An evidence anchor removes unsupported background, and a tiled TSDF meshes the result.
It is an offline pipeline, not a live SLAM tracker. The method and every result are in the paper (`paper/main.tex`,
supplement `paper/supplementary.tex`). New to the code: [docs/OVERVIEW.md](docs/OVERVIEW.md) is a ten-minute tour;
`docs/PIPELINE.md` is the engineering reference and `docs/LOG.md` the dated record of every measurement.

**Any depth network can be added.** Each depth source enters only as a candidate, trusted per pixel by its own agreement
across views and with the current fit, with no weight tuned per model. Adding π³, MoGe, Depth Anything 3 and VGGT to the
final recipe changed no development score beyond the measured noise, on 14 of 14 scene and camera-protocol pairs; removing
the strongest source (the plane search) cost all 8 Tanks and Temples pairs; and a better source (the laser scan, as a
diagnosis) raised Barn by 7.9 F. Bringing your own model takes one command and one `make` variable: see
[Adding a depth model](#adding-a-depth-model).

**Results** (DTU Chamfer, Tanks and Temples F-score; every result under both camera protocols: cameras estimated from the
images, and the dataset's calibrated or reference cameras):
- **DTU, the 12 test scans:** mean Chamfer 0.436 mm with the calibrated cameras, 0.699 mm with ours. The shape after a
  scaled alignment is the same under both protocols; the gap is scale.
- **Tanks and Temples:** above PGSR (re-run on the same machine, same evaluation) on Truck, Ignatius, Caterpillar and
  Meetingroom under both protocols, and on Courthouse with our cameras (42.28 against 28.57). It trails PGSR on Barn.

To reconstruct your own capture, run `make construct /path/to/images` (see [Reconstruct your own capture](#reconstruct-your-own-capture)).
Every number and figure in the paper maps to a script in [`experiments/`](experiments/README.md). The base stages were first
developed on MobileBrick, which is no longer a benchmark here; that history is in `docs/LOG.md`.

## Quick start

Needs a CUDA GPU, Python with CUDA-enabled PyTorch, and COLMAP 3.9.1 (`~/.local/colmap-3.9.1`, or set `COLMAP=`). From the
project root:

```bash
make setup                          # one-time: Python dependencies and model weights
make setup-gaussian                 # one-time: the gsplat environment for the Gaussian fit
make construct /path/to/images      # photos or a video -> mesh (cameras, depth, the final recipe, meshing)
make test                           # the unit tests
```

`make construct` runs the whole method of the paper: cameras and lens from the images, the first pass (VGGT, Depth
Anything 3 and MoGe depth, photometric fusion and refinement, the cross-view check), then the final recipe (`make recipe`:
consensus check, π³ seed, covisible plane search, SAM 3 outlines, the planar Gaussian fit with its gated depth
candidates, the evidence anchor on whole scenes) and the tiled TSDF. The mesh lands in `runs/scans/<name>/mesh/`. Each
stage and option is described in [docs/PIPELINE.md](docs/PIPELINE.md).

## Adding a depth model

Any network that predicts per-photo depth (or disparity), at any scale and resolution, can be added as one more
candidate for the final Gaussian fit, without code changes:

1. Build a run with `KEEP_INTERMEDIATE=1` (for example `make construct /path/to/images KEEP_INTERMEDIATE=1`), so its
   working frames and camera solve stay on disk.
2. Run your model on the working frames, `RUN/prepared/frames/<frame>.png`, and save one map per frame with the same
   stem: `MY_DEPTH/<frame>.npy` (or `.npz`, 16-bit `.png`, `.tif`, `.exr`). Zero or invalid values mean "no depth".
3. Import it, which grounds every frame to the camera solve's sparse points exactly as the built-in networks are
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
that is wrong somewhere loses its vote there instead of pulling the surface off; see the paper's method section and
`--prior*` in [docs/PIPELINE.md](docs/PIPELINE.md). The format the fit reads is `<frame>_grounded.npy` in map units,
which any other tool may also write directly.

## Reproducing the paper

[`experiments/README.md`](experiments/README.md) maps every table and figure in `paper/main.tex` to the script that
produced it, with the data and environments they need. Build the paper with `latexmk -pdf main.tex supplementary.tex`
in `paper/`.

### Progress output

Every stage prints a coloured `▶ <stage>` label, then tqdm bars for per-frame and per-pair loops and halo spinners for long steps without measurable progress (COLMAP verification and refinement, model loading); COLMAP mapping shows registered images as a bar. Each stage ends with one green ✓ summary line; full details stay in its JSON report. `make benchmark` shows a live rich table of every scene's stage and elapsed time, then the summary table. `VERBOSE=1` also prints the underlying commands. When output goes to a file, or with `NO_PROGRESS=1`, bars and spinners become one plain line when a step starts and one when it ends, which is what the per-scene benchmark logs contain.

### Output layout

`make construct` writes to `runs/scans/<name>/` (benchmark scenes to the `RUN=dir` you give), separate from the prepared inputs. After the last target on the command line finishes, intermediates are deleted and each scene keeps only:

```text
<run>/
  mesh/       finished meshes for Blender: object.ply (the object) and scene.ply (full scene
              with background); comparison arms add moge*, vggt_full*, dense*
  points/     coloured point clouds with normals: object.ply and scene.ply
  metrics/    benchmark scores (object_dtu.json for DTU; Tanks and Temples scores are written by its scorer)
  poses/      sparse_txt/ (cameras, poses, sparse points), export/trajectory.csv, export_object/landmarks.ply
```

Every score from every run is gathered into one table, `runs/scores.csv` (`python3 -m recon.evaluation.scores` refreshes it; rows of deleted runs are kept). Load it with `pandas.read_csv('runs/scores.csv')`.

Object meshes are about 1-5 MB. Full-scene meshes are 10-60 MB each. They keep only surface that at least `SCENE_MIN_VIEWS=3` frames observed; surface seen by one or two frames was mostly floaters and ray-aligned shards at the capture's edge. They also drop pieces smaller than 5% of the main surface and fill tears up to four TSDF voxels across, without smoothing. Raise `SCENE_MIN_VIEWS` (for example to 5) for a cleaner but smaller scene; on jeep the object mesh was identical at 1, 3, and 5. Set `SCENE_MESHES=` (empty) to skip the full-scene meshes.

Point clouds come from the consistency-filtered depth. A pixel is kept only if at least three other views see a surface at the same depth (within 1%). Kept pixels are averaged into voxels: 1/500 of the object's diagonal for `object.ply` and four times that for `scene.ply`, so each cloud is roughly 0.5-1M points (about 10-25 MB) at any map scale. The object cloud uses the same mask vote as the object mesh. It is slightly noisier but more complete. On jeep it scored a 0.90 mm median against the 0.77 mm mesh, but covered 81% of the reference within 2 mm against 70%. On DTU scan24 its chamfer was 0.81 mm against the mesh's 0.66 mm, with better completeness (0.59 against 0.73 mm). Set `POINT_CLOUDS=` (empty) to skip them.

All final PLYs use 32-bit float positions and normals plus 8-bit RGB vertex colours. Open3D's default doubles made files twice as large. In Blender, colours import as a colour attribute: set the viewport shading colour to *Attribute*, or feed a *Color Attribute* node into Base Color. Pruned stages count as done, so rerunning a finished scene rebuilds nothing. Set `KEEP_INTERMEDIATE=1` to keep `depth/` (per-frame depth maps for each stage), `work/` (full-scene and uncleaned object meshes), and the COLMAP database. Run several targets in one command (`make reconstruct reconstruct-vggt`) so shared stages are computed once before pruning. Over many scenes, `make benchmark` runs every scene's depth models in one process first (each model loaded once for the whole batch and dropped after the last scene that needs it; `--no-depth-batch` turns this off), and each run's `depth/depth_batch.json` reports model loading and inference time separately. `make construct` uses the same `poses/`, `depth/`, `work/`, `mesh/` names and also prunes `depth/` and `work/` at the end unless `KEEP_INTERMEDIATE=1` (this said it kept them until 2026-11-24; it did not).

## Watertight, textured asset (`make asset`, optional)

The reconstructed mesh is a surface, not a solid: it is open where no view saw the object, and the
texture is blank wherever the photos only see the surface edge-on. Two optional stages finish it.

```bash
make refine-gaussian SCENE=jeep RUN=runs/real/jeep KEEP_INTERMEDIATE=1   # also writes the Gaussians
make asset SCENE=jeep RUN=runs/real/jeep KEEP_INTERMEDIATE=1
```

**Closing the mesh** (`make watertight`) takes the finished mesh as it is and computes its generalised
winding number, bounded by the visual hull from the masks so the closure cannot bulge out through a large
opening such as the base an object stands on. Nothing is re-meshed from the depth. On the development
scenes this closes the mesh — no boundary edges, edge- and vertex-manifold, orientable — and costs 2.7 to
3.7 points of the official F1 score, because enclosing a surface scanned from outside necessarily
thickens it. Where the mesh is too open for the winding number to tell inside from outside the stage
**refuses and says so** rather than returning a solid blob; one of the five development scenes is refused,
and `ASSET_MESH=$(FINAL_MESH)` textures the open mesh instead.

**Filling the texture** uses the fitted Gaussians. The photos leave about 8% of the surface unpainted
even when every frame is projected, against the 1.1% that genuinely no view observed, so the limit is the
photos' usable coverage rather than the capture's. Rendering the Gaussian model from cameras that face
the mesh squarely covers that surface; the renders are used only where the photos have nothing, which
keeps the photos' detail:

| jeep texture | surface with no colour | sharpness (Laplacian std) |
| --- | --- | --- |
| photos, every frame | 8.0% | 23.2 |
| splat renders only | 0.9% | 20.0 |
| **photos, gaps filled from renders** | **0.7%** | **23.9** |

The closed mesh is decimated to `ASSET_MAX_FACES` (100,000) before texturing, because it carries several
times the open mesh's faces and a fixed atlas then spreads too thin: at 100k the texture is 13% sharper
than at 300k for 0.75 points more unpainted surface. Raise it for coverage, lower it for detail.

Every texel's origin is recorded beside the asset in `asset_source.png` (0 unpainted, 1 photographed,
2 mirrored, 3 rendered) and summarised in `asset.json`, because a filled texel is inferred rather than
observed. On a closed motorcycle asset 82% of the texture is photographed, 16% rendered from the fitted
Gaussians and 2% mirrored; judge accuracy on the photographed share. `--mirror-fill` adds the mirroring
step, which helps little on an asymmetric object and costs some sharpness, so it is off by default.

Both stages need the gsplat environment (`make setup-gaussian`) and libigl; see
[docs/LOG.md](docs/LOG.md) for the methods that did not work, including hole filling and
Poisson reconstruction, which both leave the mesh open.

### Texture bake and highlights

The object mesh is denoised after cleanup by bilateral normal filtering, which flattens the millimetre bumps of depth noise on flat panels while keeping creases and studs; `DENOISE=` turns it off. Textures are baked on the GPU (`recon/surface/texture.py --bake gpu`, the default): every texel is projected into the photographs, depth-tested against the mesh and blended by viewing angle. Against photographs held out of the texturing, it is more accurate than Open3D's CPU projection on all 18 MobileBrick scenes and leaves less surface blank; `--bake open3d` keeps the old path. `HIGHLIGHT_FREE=1` textures the asset from specular-free photographs (`make highlights`): each frame's highlights are replaced by the colour the other frames agree on, aligned by the reconstructed depth, so glare is removed without greying white parts.

## Scene-first with 3D segmentation (`make segment`, experimental)

Reconstruct the whole scene with **no masks**, then cut the object out in 3D. The masks become supervision
for labelling the fitted Gaussians instead of deciding which pixels every stage may use, so a mask that
clips the object in one frame is outvoted by the others rather than deleting that surface.

```bash
# white masks in a copy of the sequence, scene TSDF for the object, the optimiser on top
make refine-gaussian SCENE=jeep SEQ_ROOT=<white-mask sequences> RUN=runs/real/jeep_sf OBJECT_TSDF=scene KEEP_INTERMEDIATE=1
make segment         SCENE=jeep SEQ_ROOT=<white-mask sequences> RUN=runs/real/jeep_sf OBJECT_TSDF=scene SEGMENT_MASKS=<real masks>
```

The cut (`recon/surface/segment.py`) labels every Gaussian in closed form — the rendered mask is linear in
the labels, so the optimum decouples per Gaussian (after FlashSplat, reimplemented) — in a few seconds on
the existing fit, and writes `mesh/object_segmented.ply`. Not the default: across the four development
scenes it averages about +0.3 official F1 over a same-day masked run, with the strict F@1 netting to zero
and big_ben losing thin surface for a reason not yet found (docs/LOG.md).

## Reconstruct your own capture

For a folder of JPG or PNG images, or a video:

```bash
make construct /path/to/images        # or: make construct video.mp4, or SCAN=path
```

The capture is prepared under `runs/scans/<name>/prepared/`:
- **Frames:** an image folder is sorted numerically. A video is sampled at `SCAN_FPS` (default 6), keeping the sharpest frame of each window. `SCAN_START=` / `SCAN_END=` (seconds) use only part of a video, e.g. `SCAN_END=58` to drop the camera walking away at the end.
- **Working frames** are resized to at most `SCAN_MAX_EDGE` (1200).
- **Full-resolution copies** go to `full/`, for feature matching, photometric fusion and texture.

The final recipe used for the benchmarks then runs on it (`make recipe`): cameras, depth, fusion and refinement, cross-view check and point clouds, then the consensus check, π³ seed, plane searches, SAM 3 object outlines and the Gaussian pass, on whole-scene captures (`--scene`) an evidence check that drops depth no view's stereo supports (sky, open background), and finally TSDF, cleanup, point clouds and texture from the Gaussian pass's depth. It needs the gsplat environment (`make setup-gaussian`) and SAM 3's (`~/.venvs/me566-sam3`, `SAM3_PYTHON`). On a 60 s phone video the recipe adds about 40 minutes to the first pass. `SCAN_BASE_ONLY=1` stops at the first pass (`make reconstruct`, meshes straight from the fused depth): much faster, but on the test capture the object came out patchy where the recipe gave a closed, smooth shell. Outputs land in `runs/scans/<name>/` (`SCAN_OUTPUT` changes this): `mesh/object.ply`, `mesh/object.glb` (textured), `mesh/scene.ply` and `points/`.

A capture's COLMAP scale is arbitrary, while the pipeline's settings are in map units. So the camera model is rescaled until the median scene depth is 6.5 units (`NORMALIZE_DEPTH`), about where MobileBrick and DTU sit. The mesh still has **arbitrary scale**.

Object masks:
- **By default**, [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) masks the most prominent object in every frame (`prepared/masks_birefnet/`). It runs in its own environment, `~/.venvs/me566-birefnet` (`BIREFNET_PYTHON`; torch 2.7.1+cu128, transformers 5.21.0, huggingface_hub 2.3.0, timm 1.0.30), falling back to the main Python. `prepared/masks/` holds all-white placeholders used only for whole-scene depth; the object masks are the folder named above (or `masks_supplied/`). That suits a capture centred on one object; see [Automatic masks](#automatic-masks-birefnet) for how it compares with hand-made masks.
- **`SCAN_MASKS=/path/to/masks`:** your own masks, one binary mask per source image with the same file stem (image folders). Supply masks when the most prominent thing in view is not the object you want, or is only part of it.
- **`SCAN_MASK_COMMAND='program {frames} {output}'`:** any external mask generator (a video object segmentation tool, for example). It runs once, with `{frames}` replaced by the prepared frames folder and `{output}` by the folder it must fill with one binary `NNNNNNNN.png` per frame. This also works for videos.
- **`SCAN_COMPLETE_MASKS=1`:** fills in parts your masks miss (a tracker dropping wheels, say) with BiRefNet foreground that overlaps them. Other prominent things in view are left out.
- **`SCAN_REFINE_MASKS=1`:** refines your masks' edges with SAM-HQ (`make setup-masks` first). It only accepts boundary changes that keep at least 85% overlap.
- **`SCAN_SCENE=1`:** no masks. The whole frame is treated as the object, and the scene is reconstructed.

Run `make setup` once first; construction uses cached model weights and a CUDA GPU.

## Inputs and capture

Reconstruction needs only RGB frames and object masks. Camera intrinsics are estimated from the images (one shared focal length; `INTRINSICS=dataset` uses a dataset's own cameras for comparison). Poses are solved on the full-resolution originals with up to 2048 keypoints from each of two scales (`FEATURE_SCALES=1,0.5`, `MAX_KEYPOINTS=2048`; 4096 per scale doubled mapping time with no accuracy gain): fine keypoints add precision where detail is distinctive, while coarse ones stay matchable on repetitive texture such as patterned rugs.

**Focal length is estimated per frame.** Phone lenses refocus during capture, changing the focal length by about 1%, which a single shared focal cannot follow; on MobileBrick's iPhone captures a shared focal triples camera-pose error. After solving with one shared focal, each frame's focal is refined against its own observations. On fixed-focus cameras this invents about 1% of drift and costs some pose accuracy (DTU scan24: 0.98 to 1.53 mm); set `PER_FRAME_FOCAL=` to keep one shared focal for such cameras. Dataset intrinsics are never used unless you pass `INTRINSICS=dataset` for a comparison.

## Masks

`make reconstruct` uses existing SAM-HQ refined masks at `sam_hq/masks/` when available; otherwise it uses the MobileBrick supplied masks at `masks/`. You can select any prepared binary mask directory with `MASKS=/path/to/masks`. All masks must match the frame size and use eight-digit PNG names.

To refine masks produced by a separate tracker, run `make setup-masks` once, then:

```bash
make refine-masks TRACKED_MASKS=/path/to/tracked/masks
make rebuild-object MASKS=runs/real/mobilebrick_benchmark/london_bus/sam_hq/masks
```

The [SAM-HQ](https://github.com/SysCV/sam-hq) adapter uses tracker masks as prompts and limits changes to their boundaries. It never uses reference masks as prompts. For isolated geometry work, the dataset's supplied masks let you skip tracking entirely. Source checkouts under `third_party/` are kept unmodified.

### Automatic masks (BiRefNet)

Masks are grown by 2 px (at a 960 px frame width, scaled to the real width; `SCAN_MASK_DILATE=0` turns it
off). Reconstruction is far more forgiving of a mask slightly too generous than one slightly too tight: on
jeep, with the depth held fixed, eroding the masks by 2 px costs 12.6 points of the official F1 score and
by 10 px costs 59, while dilating by 2 px gains 0.2 and by 10 px costs 0.8. Erosion does not distort the
surface, it deletes it — the shape median barely moves either way — and the mask vote and the TSDF's
weighting already discard surplus background. If you supply your own masks, err on the generous side.

`python3 -m recon.masks.birefnet FRAMES --output DIR` writes one mask per frame from BiRefNet, a high-resolution foreground segmenter (MIT). Add `--guide MASKS` to complete existing masks instead: only foreground pieces that overlap the supplied mask of the same frame are kept. The model code is fetched from Hugging Face and pinned to a reviewed revision; `make setup` downloads it.

Against the datasets' own masks, BiRefNet's masks averaged IoU 0.93 over the 18 MobileBrick scenes (0.86–0.97) and 0.99 on 11 of the 15 DTU scans. Reconstructions from them, at default settings:

| | MobileBrick F@1 / F@2, median of 18 | DTU chamfer, mean of 14 (all but scan37) |
|---|---|---|
| Dataset masks | 54.2 / 75.2 | 0.863 mm |
| BiRefNet masks | 54.9 / 77.2 | 0.868 mm |

BiRefNet beat the dataset masks on 12 MobileBrick scenes (convertible +4.5 F@1, audi +4.1, jeep +3.3). It loses where "most prominent object" is the wrong definition: on DTU scan37 it masks the tools but not the bricks under them, which DTU scores as part of the object (chamfer 4.05 against 1.22 mm), and on big_ben it misses parts of the tower in close-ups (F@1 27.6 against 38.5).

**Stray pieces.** A mask that covers something else for a few frames (BiRefNet took a chair for the object in four big_ben frames) passes the per-point mask vote, because those few views agree, and leaves a separate piece in the mesh. Object extraction therefore drops pieces masked in fewer than a quarter as many views as the main piece (`OBJECT_SUPPORT`, default .25; 0 turns it off). On big_ben the chair was masked in 8 views and the tower in 53. With the dataset masks the filter changed no scene by more than 0.2 F@1 on MobileBrick or 0.01 mm chamfer on DTU.

## Code layout

The code is one package per pipeline component, in pipeline order. Each package's `__init__.py` describes it, and `tests/` mirrors the layout.

| Path | Component |
|---|---|
| `recon/inputs/` | 1. Inputs: `capture/` (your own image folder or video), `dtu/` (prepare), `mobilebrick/` (the first development benchmark, kept for its history) |
| `recon/masks/` | 2. Object segmentation: `birefnet` (automatic masks, or completion of supplied ones), `sam_hq` (optional boundary refinement of supplied masks) |
| `recon/cameras/` | 3. Calibration and poses: `matching` (SuperPoint + LightGlue), `sfm` (COLMAP), `solve` (stage entry point), `export`, `reference` (reference-pose substitution) |
| `recon/depth/` | 4. Depth: `grounding` (fit to sparse points), `import_depth` (any model's depth as a candidate), `monocular/` (MoGe-3), `multiview/` (VGGT, DA3, π³, the plane search `propagate`), `fusion/` (photometric selection between models and plane-sweep refinement), `consistency` and `consensus` (cross-view checks), `gaussian_refine` (the planar Gaussian fit with gated candidates), `anchor` (evidence anchor), `specular_detect` / `specular_objects` (SAM 3 outlines), `combine` |
| `recon/surface/` | 5. Fusion and extraction: `tsdf`, `weighted_tsdf`, `object` (mask votes), `clean`, `components`, `points`, `texture`, `simplify` (light scene mesh: background trimmed, faces merged within the pixel footprint), `preview` (viewing copies of very large meshes) |
| `recon/evaluation/` | 6. Measurement: `metrics/` (mesh, MobileBrick official, DTU, Tanks and Temples, poses, pose AUC, reprojection), `diagnostics/` (stage ranking with reference depth and poses), `benchmark/` (runner, summaries, comparison, timing, report), `baselines/` (VGGT feed-forward, 2DGS; comparisons only) |
| `recon/apps/` | End-to-end entry points (`construct`: your own capture; `view_ply`: viewer) |
| `recon/common/` | Shared helpers: cameras, COLMAP text models, PLY output, progress display, trajectories |
| `experiments/` | The scripts behind every number and figure in the paper, with a map ([experiments/README.md](experiments/README.md)) |
| `Makefile` | Supported setup, reconstruction, evaluation, and test commands |
| `calibration/` | Personal camera calibration, separate from MobileBrick intrinsics |
| `paper/` | ME566 paper and its supplementary material, IEEE conference format (`latexmk -pdf main.tex supplementary.tex`; figure scripts in `paper/scripts/`; IEEEtran.cls / .bst v1.8b from CTAN, LPPL, included because TeX Live's publishers package is not installed) |
| `third_party/` | Source checkouts for academic baselines only (e.g. 2DGS); ignored by Git. The pipeline's models are pinned pip packages in `requirements.txt` |
| `runs/` | Downloaded data, checkpoints, and generated outputs; ignored by Git |

## Credits and citations

Code adapted from other projects is credited where it is used and listed, with the required licence notices, in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The methods, models and datasets this project builds on:

- **Structure from motion:** J. L. Schönberger and J.-M. Frahm, "Structure-from-Motion Revisited", CVPR 2016 (COLMAP). Stereo-fusion support rule: J. L. Schönberger et al., "Pixelwise View Selection for Unstructured Multi-View Stereo", ECCV 2016.
- **Features and matching:** D. DeTone, T. Malisiewicz and A. Rabinovich, "SuperPoint: Self-Supervised Interest Point Detection and Description", CVPR Workshops 2018. P. Lindenberger, P.-E. Sarlin and M. Pollefeys, "LightGlue: Local Feature Matching at Light Speed", ICCV 2023.
- **Depth:** R. Wang et al., "MoGe: Unlocking Accurate Monocular Geometry Estimation for Open-Domain Images with Optimal Training Supervision", CVPR 2025 (MoGe-3 weights from https://github.com/microsoft/MoGe). J. Wang et al., "VGGT: Visual Geometry Grounded Transformer", CVPR 2025. Scale-and-shift alignment: R. Ranftl et al., "Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-shot Cross-dataset Transfer", TPAMI 2022.
- **Multi-view checks:** P. Merrell et al., "Real-Time Visibility-Based Fusion of Depth Maps", ICCV 2007. R. T. Collins, "A Space-Sweep Approach to True Multi-Image Matching", CVPR 1996. D. Scharstein and R. Szeliski, "A Taxonomy and Evaluation of Dense Two-Frame Stereo Correspondence Algorithms", IJCV 2002 (cost aggregation). M. Bleyer, C. Rhemann and C. Rother, "PatchMatch Stereo - Stereo Matching with Slanted Support Windows", BMVC 2011.
- **Fusion and meshing:** B. Curless and M. Levoy, "A Volumetric Method for Building Complex Models from Range Images", SIGGRAPH 1996. W. Dong et al., "ASH: A Modern Framework for Parallel Spatial Hashing in 3D Perception", TPAMI 2023. Q.-Y. Zhou, J. Park and V. Koltun, "Open3D: A Modern Library for 3D Data Processing", arXiv 2018. G. Taubin, "A Signal Processing Approach to Fair Surface Design", SIGGRAPH 1995. Y. Zheng, H. Fu, O. K.-C. Au and C.-L. Tai, "Bilateral Normal Filtering for Mesh Denoising", IEEE TVCG 2011. X. Sun, P. L. Rosin, R. R. Martin and F. C. Langbein, "Fast and Effective Feature-Preserving Mesh Denoising", IEEE TVCG 2007.
- **Fused depth models:** H. Lin et al., "Depth Anything 3: Recovering the Visual Space from Any Views", 2025. A. Bochkovskii et al., "Depth Pro: Sharp Monocular Metric Depth in Less Than a Second", ICLR 2025. L. Yang et al., "Depth Anything V2", NeurIPS 2024. B. Ke et al., "Repurposing Diffusion-Based Image Generators for Monocular Depth Estimation", CVPR 2024 (Marigold). Spline depth correction: J. Kopf, X. Rong and J.-B. Huang, "Robust Consistent Video Depth Estimation", CVPR 2021.
- **Gaussian pass options under test (2026-11-20):** Z. Yu et al., "Mip-Splatting: Alias-free 3D Gaussian Splatting", CVPR 2024 (3D filter). AmbiSuR, "Revisiting Photometric Ambiguity for Accurate Gaussian-Splatting Surface Reconstruction", arXiv 2605.12494 (ray-colour variance, 2-sigma truncation). PCAsplat, "Gaussian Splatting with Local PCA Regularization", arXiv 2610.11011. J. Lin et al., "VastGaussian: Vast 3D Gaussians for Large Scene Reconstruction", CVPR 2024 (decoupled appearance). Geometry-Grounded Gaussian Splatting, arXiv 2601.17835 (comparison and helper candidate).
- **Segmentation:** P. Zheng et al., "Bilateral Reference for High-Resolution Dichotomous Image Segmentation", CAAI Artificial Intelligence Research 2024 (BiRefNet). L. Ke et al., "Segment Anything in High Quality", NeurIPS 2023.
- **Alignment for scoring:** S. Umeyama, "Least-Squares Estimation of Transformation Parameters Between Two Point Patterns", TPAMI 1991. P. J. Besl and N. D. McKay, "A Method for Registration of 3-D Shapes", TPAMI 1992.
- **Datasets and protocols:** K. Li et al., "MobileBrick: Building LEGO for 3D Reconstruction on Mobile Devices", CVPR 2023. R. Jensen et al., "Large Scale Multi-view Stereopsis Evaluation", CVPR 2014, and H. Aanæs et al., "Large-Scale Data for Multiple-View Stereopsis", IJCV 2016 (DTU). The DTU images, masks and cameras come from the NeuS release: P. Wang et al., "NeuS: Learning Neural Implicit Surfaces by Volume Rendering for Multi-view Reconstruction", NeurIPS 2021, building on L. Yariv et al., "Multiview Neural Surface Reconstruction by Disentangling Geometry and Appearance", NeurIPS 2020 (IDR).

## Licences of components

This project's own code may be released openly. Its default pipeline also uses models with **non-commercial** licences. That is fine for research and course use, but anyone running the full pipeline inherits those terms. Weights are downloaded by `make setup` and never committed. Each non-commercial part sits in its own module and stage, so it can be swapped for a commercially licensed alternative if needed. By default the three depth models (MoGe, VGGT, DA3) run as jobs in one process, `recon.depth.batch`, which loads each model once and drops it as soon as no queued job needs it; `DEPTH_BATCH=` runs them as separate processes instead, with the same results.

| Component | Stage | Licence | Commercial alternative |
|---|---|---|---|
| COLMAP (and pycolmap-cuda12 for PatchMatch stereo, optional) | Poses; PatchMatch depth (`PATCHMATCH`, `GEOMETRIC`) | BSD-3-Clause | — |
| LightGlue (code and matcher weights) | Matching | Apache-2.0 | — |
| SuperPoint weights | Keypoints | Magic Leap, non-commercial | ALIKED (BSD-3-Clause), DISK (Apache-2.0) |
| VGGT-1B | Object depth | CC BY-NC 4.0 | DA3-Base, MapAnything (Apache-2.0), VGGT-1B-Commercial |
| DA3-Giant (code Apache-2.0) | Object depth with `FUSION=1` | CC BY-NC 4.0 | DA3-Base (Apache-2.0) |
| MoGe-3 | Background depth | MIT | — |
| BiRefNet (code and weights) | Masks for `make construct` without supplied masks; optional mask completion | MIT | — |
| SAM-HQ | Optional mask refinement | Apache-2.0 | — |
| gsplat | Gaussian pass of the final recipe (`make recipe`, `make construct`) and `make refine-gaussian`, own environment | Apache-2.0 | — |
| libigl | Watertight closure (`make watertight`, generalised winding number) | MPL-2.0 | — |
| xatlas | UV unwrapping for textured meshes (`recon/surface/texture.py`) | MIT | — |
| pyfqmr | Error-bounded quadric simplification of the light scene mesh (`recon/surface/simplify.py`) | MIT | — |
| Open3D, PyTorch, SciPy, rich, tqdm, halo | Fusion, utilities | MIT / BSD | — |
| RoSE (`third_party/RoSE`, on SV3D) | Normals as judge evidence (experiment, not in the pipeline) | no licence stated; SV3D under Stability AI Community Licence | — |
| MASt3R, VGGT-Ω, DA3-Large/Giant, π³X, 2DGS, PGSR, Geometry-Grounded GS (`recon/evaluation/baselines`) | Comparisons only | Non-commercial (2DGS and Geometry-Grounded GS: Gaussian-Splatting License; PGSR: research and non-profit use only; π³X weights CC BY-NC 4.0, code BSD-3-Clause) | — |
| TNTUniScanEvals (Gomez et al. 2026; `third_party/`, `runs/tnt_diag/gomez_uniform.sh`, `gomez_scan.sh`) | Comparison scoring only | No licence file; run unmodified, not redistributed | — |
| nvdiffrast 0.4.0 (own environment `~/.venvs/me566-tntscan`) | Depth rendering inside Gomez et al.'s virtual-scanning score (`runs/tnt_diag/gomez_scan.sh`), scoring only | NVIDIA Source Code License: non-commercial | — |
| SAM 3 (`recon/depth/specular_detect.py`, own environment `me566-sam3`) | Object outlines for the Gaussian pass in the final recipe (`make recipe`, `make construct`) | SAM License (Meta) | — |
| DKT, LISA, SAM 3 / SAM 3.1 (`runs/tnt_diag/*_probe.py`, `dkt_depth.py`, `sam31_video.py`; probes only, own environments) | Specular candidates and depth (tested, not in the pipeline) | DKT and LISA Apache-2.0; SAM 3 / 3.1 SAM License (Meta) | — |
| SeeGroup (`runs/tnt_diag/seegroup_depth.py`, probe, own environment `me566-seegroup`) | Multi-layer depth through glass, a judge candidate | BSD-3-Clause | — |
| π³X depth seed for the plane search (`recon/depth/multiview/pi3.py`, its own module and stage; in the final recipe) | Research use only | Weights CC BY-NC 4.0, code BSD-3-Clause | |

Code from non-commercial repositories is called as a separate dependency (a pip package, or a checkout under `third_party/` for comparisons), never copied into this project's files.

## DTU compared with published methods

Mean chamfer over the standard 15 scans (mm, official protocol). Published methods are given DTU's calibrated cameras; ours estimates them unless stated. No times are listed: published times come from different GPUs and setups, so they are not a like-for-like comparison with ours (2026-11-11).

| Method | Cameras | Chamfer |
|---|---|---|
| 3DGS | given | 1.96 |
| NeRF | given | 1.49 |
| SuGaR | given | 1.33 |
| VolSDF | given | 0.86 |
| NeuS | given | 0.84 |
| 2DGS | given | 0.80 |
| GOF | given | 0.74 |
| QGS | given | 0.73 |
| Neuralangelo | given | 0.61 |
| PGSR | given | 0.53 |
| DiGS | given | 0.46 |
| Voxurf | COLMAP poses, true intrinsics | 3.48 |
| Voxurf + PoRF pose refinement | COLMAP poses refined, true intrinsics | 0.85 |
| **Ours** | estimated (intrinsics and poses) | **0.886** |
| **Ours** | true intrinsics, our poses (orientation alignment) | **0.594** |
| **Ours** | given | **0.556** |

Our surface error after scaled ICP is about 0.51 mm in all three settings: the differences are camera placement. DTU's camera has its principal point about 30 px off centre, which self-calibration from a narrow lens can't recover; with its intrinsics known, our own poses come within 0.04 mm of the calibrated ones. Sources: 2DGS (Huang et al., SIGGRAPH 2024), QGS (Zhang et al., 2024), DiGS (2025), PoRF (Bian et al., ICLR 2024), PGSR (Chen et al., TVCG 2024).

**On the 12 scans never used for tuning** (24, 37 and 63 were; 2026-10-31, `runs/real/dtu_judge/peers.py`). Published methods are averaged over the same 12 scans from their papers' per-scan tables (2DGS Table 1, PGSR Table II); every one of them is given DTU's calibrated cameras. Ours is run both ways: given the same cameras (`runs/real/dtu_given/run.sh`: our camera solve with DTU's intrinsics, then its reference poses substituted), the like-for-like comparison, and estimating intrinsics and poses from the photos alone, which no published row does.

| Method | Cameras | Chamfer, 12 scans |
|---|---|---|
| 3DGS | given | 1.86 |
| NeRF | given | 1.38 |
| SuGaR | given | 1.23 |
| 2DGS | given | 0.80 |
| VolSDF | given | 0.77 |
| NeuS | given | 0.76 |
| GOF | given | 0.72 |
| Neuralangelo | given | 0.59 |
| PGSR | given | 0.51 |
| **Ours + Gaussian pass** | **given** | **0.558** |
| **Ours + Gaussian pass** | **estimated** (photos only) | **0.854** |
| Ours + judge-started refit (not adopted) | estimated | 0.859 |

With the same cameras, ours beats 2DGS and GOF on 10 of the 12 scans, NeuS on all 12 and Neuralangelo on 6, and trails only PGSR (0.05 mm on the mean; ahead on 2 scans). These are the 2026-10-31 pipeline's results. Estimating the cameras from the photos costs 0.30 mm, nearly all of it placement: the shape chamfer after a scaled alignment is 0.498 mm given and 0.499 mm estimated. One scan dominates the estimated mean: scan83 at 2.18 mm (1.10 given), where the estimated size is 1.9% off; the other 11 average 0.73. As in the 15-scan table, most of the gap to the methods given calibrated cameras is camera placement.
