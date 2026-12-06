<p align="center"><img src="docs/assets/logo.png" alt="Splatypus logo" width="140"></p>

<h1 align="center">Splatypus</h1>
<p align="center"><b>Calibration-free surface reconstruction from photographs</b><br>
<i>photos or a video in, a mesh out: no calibration, no poses, no depth sensor</i></p>

<!-- placeholder: replaced by docs/assets/process.webp, the animation of the whole reconstruction, once rendered -->
<p align="center"><img src="docs/assets/process_still.jpg" alt="The reconstructed mesh of Ignatius (Tanks and Temples)" width="100%"></p>
<p align="center"><sub>Ignatius (Tanks and Temples), 263 photos, cameras estimated from the photos. An animation of the whole reconstruction is coming here.</sub></p>

<p align="center">
<b>DTU</b> 0.456 mm Chamfer, ahead of every peer below &nbsp;·&nbsp; <b>Tanks and Temples</b> ahead of PGSR on 6 of 7 scenes &nbsp;·&nbsp;
<b>Any depth network</b> drops in &nbsp;·&nbsp; <b>24 min</b> photos → trained model
</p>

---

## Contents

1. [How it works](#1-how-it-works)
2. [Results](#2-results)
3. [Drop in any depth model](#3-drop-in-any-depth-model)
4. [Gallery](#4-gallery)
5. [Quick start](#5-quick-start)
6. [Your own capture](#6-your-own-capture)
7. [Benchmarks](#7-benchmarks)
8. [Code map](#8-code-map)
- [Appendix A: Licences of components](#appendix-a-licences-of-components)
- [Appendix B: Credits](#appendix-b-credits)

New to the code? [docs/OVERVIEW.md](docs/OVERVIEW.md) is a ten-minute tour.

---

## 1. How it works

```mermaid
flowchart TB
    IN[/"📷 Photos or video"/] --> S1

    subgraph S1["① Cameras"]
        direction LR
        CAM["SuperPoint + LightGlue matches"] --> SFM["COLMAP: poses + lens"]
    end

    subgraph S2["② Depth candidates"]
        direction LR
        NET["VGGT · Depth Anything 3 · MoGe · π³"] --> FUS["Photometric fusion + cross-view checks"]
        MVS["Our GPU plane search"] --> FUS
    end

    subgraph S3["③ Refine"]
        direction LR
        GS["Planar Gaussian fit against every photo, with gated candidates"] --> ANC["Evidence anchor: drop unsupported background"]
    end

    subgraph S4["④ Mesh"]
        direction LR
        TSDF["Adaptive tiled TSDF"] --> OUT[/"🧊 Mesh + textured GLB"/]
    end

    S1 --> S2 --> S3 --> S4

    classDef stage fill:#eff6ff,stroke:#2a78d6,color:#0f172a
    classDef io fill:#fff7ed,stroke:#eb6834,color:#0f172a
    class CAM,SFM,NET,MVS,FUS,GS,ANC,TSDF stage
    class IN,OUT io
```

**What each stage contributes**, on one photo of Truck and one of DTU scan110, with a zoom below each:

<p align="center"><img src="docs/assets/stages.jpg" alt="Depth from each stage on one photo: MoGe, VGGT and DA3 are complete but blobby; fusion is sharper with seams; the checks keep what views agree on; the plane search is sharp but has holes; the final fit is complete and sharp" width="100%"></p>

The networks are complete and smooth but blobby, and they disagree with each other. Fusion picks the sharpest per
region but leaves seams. The checks remove what other views contradict. The plane search is sharp where there is
texture and empty elsewhere. The Gaussian fit, pulled towards the candidates only where they agree, is both complete
and sharp.

## 2. Results

<p align="center"><img src="docs/assets/chart_dtu.svg" alt="DTU mean Chamfer: Splatypus 0.456 mm against PGSR 0.53, Neuralangelo 0.61, GOF 0.74, 2DGS 0.80, NeuS 0.84, SuGaR 1.33, 3DGS 1.96; 0.752 with estimated cameras" width="82%"></p>

<p align="center"><img src="docs/assets/chart_tnt.svg" alt="Tanks and Temples F-score, Splatypus against PGSR under both camera protocols: ahead on every scene except Barn" width="100%"></p>

**Same cameras, same images, side by side.** Each surface is coloured by its distance to the laser scan: blue-grey is
within the benchmark's threshold, orange to red is off the surface. PGSR's walls and floors look complete but lie mostly off
the true surface; ours keeps what the photos support.

<p align="center"><img src="docs/assets/compare.webp" alt="A divider wipes between PGSR's and our surface error on Truck, Caterpillar and Meetingroom" width="86%"></p>

**Estimated against calibrated cameras on DTU.** After a scaled alignment the shape is the same under both protocols:
the difference is scale and placement, not shape.

<p align="center"><img src="docs/assets/scale_shape.png" alt="Per-scan DTU Chamfer and shape Chamfer, estimated and calibrated cameras: shape agrees within 0.02 mm" width="56%"></p>

<details>
<summary><b>Full tables and notes</b></summary>

**DTU**, mean Chamfer (mm), all 15 scans, DTUeval-python's own sampling as published methods report it:

| Method | 3DGS | SuGaR | NeuS | 2DGS | GOF | Neuralangelo | PGSR | **Ours, calibrated** | Ours, estimated |
|---|---|---|---|---|---|---|---|---|---|
| Chamfer | 1.96 | 1.33 | 0.84 | 0.80 | 0.74 | 0.61 | 0.53 | **0.456** | 0.752 |

On the 12 scans never used for development: 0.436 mm calibrated, 0.699 mm estimated.

**Tanks and Temples**, F-score (%), Gomez et al.'s uniform surface sampling:

| Scene | Split | Ours, estimated cameras | PGSR, estimated cameras | Ours, reference cameras | PGSR, reference cameras |
|---|---|---|---|---|---|
| Truck | dev | **65.34** | 61.43 | **66.21** | 62.81 |
| Ignatius | dev | **84.77** | 82.44 | **84.28** | 79.26 |
| Caterpillar | dev | **56.36** | 46.91 | **54.19** | 45.76 |
| Barn | dev | 50.20 | **53.14** | 60.92 | **66.01** |
| Meetingroom | test | **38.91** | 33.00 | **36.73** | 33.84 |
| Courthouse | test | **42.28** | 28.57 | **27.44** | 25.14 |
| Church | test | **43.94** | 42.96 | **44.61** | 41.80 |

- Development scenes were used for design decisions. Test scenes were run once.
- Identical runs of our pipeline differ by up to 2.4 F (Truck), so smaller differences are ties.
- The official reference trajectories of Courthouse (frames 291–401 and 794–880) and Church (frames 388–399 and
  427–458) contain misregistered segments. Leaving those frames out for both methods gives Courthouse 39.26 against
  25.55 and Church 44.47 against 45.05.
- Over the six scenes in Gomez et al.'s table, our reference-camera mean is 55.0, against 52 for PGSR and 48 for
  Gaussian Wrapping as published there.

</details>

## 3. Drop in any depth model

No depth source is trusted as given. Each one is a *candidate* that pulls the surface only where it passes two gates:

```mermaid
flowchart LR
    C["Candidate depth<br/>(any network or our MVS)"] --> G1{"Static gate<br/>agrees with itself across<br/>the 6 nearest views?"}
    G1 -- no --> X["❌ no vote here"]
    G1 -- yes --> G2{"Dynamic gate<br/>within ~0.5% of what<br/>the fit renders now?"}
    G2 -- no --> X
    G2 -- yes --> V["✅ pulls the surface"]
    V --> F["Planar Gaussian fit"]

    classDef ok fill:#eff6ff,stroke:#2a78d6,color:#0f172a
    classDef no fill:#fff7ed,stroke:#eb6834,color:#0f172a
    class V,F ok
    class X no
```

Nothing in the gates depends on which model made the candidate. So a weak model costs nothing, and a better one is
used where it is better:

<p align="center"><img src="docs/assets/chart_dropin.svg" alt="F-score change when adding four networks (within noise everywhere), removing the plane search (minus 1.6 to 9.4), or adding the laser scan as a candidate (Barn plus 7.9)" width="92%"></p>

Against the laser scan, no network alone gets more than 21% of the pixels right. The fit, pulled towards whichever
candidate agrees across views, gets 29–47%:

<p align="center"><img src="docs/assets/stage_accuracy.png" alt="Share of laser-scanned pixels within the threshold for each stage's depth on Truck, Ignatius, Caterpillar and Barn" width="100%"></p>

**Add your own** in four steps, with no code changes:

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

## 4. Gallery

<!-- placeholder: turntables of Truck, Caterpillar and Courthouse go here once rendered -->

**A phone video of an RC car body.** From left: a frame of the video, the first pass, the final mesh with texture,
and its shape.

<p align="center"><img src="docs/assets/handheld.jpg" alt="Handheld phone capture of an RC car body: video frame, first pass, textured final mesh, shaded final mesh" width="100%"></p>

## 5. Quick start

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

## 6. Your own capture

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

> 💡 Masks slightly too generous cost far less than masks slightly too tight.

**Outputs** in `runs/scans/<name>/`:

```text
mesh/object.ply        the object
mesh/object.glb        textured
mesh/scene.ply         the whole scene
mesh/scene_light.ply   background trimmed, faces merged within the pixel footprint
points/                coloured point clouds
```

PLYs use 32-bit positions and normals with 8-bit vertex colours.

## 7. Benchmarks

<details>
<summary><b>DTU</b></summary>

`make prepare-dtu DTU_SOURCE=/path/to/dtu` builds the scans. The source folder holds the NeuS release
(`neus/dtu_scan<N>/`) and the official evaluation data (`Points/`, `SampleSet/`). Then, per scan:

```bash
make recipe SCENE=scan24 RUN=runs/real/dtu/scan24 DATA=runs/real/dtu_dataset SEQ_ROOT=runs/real/dtu_benchmark PER_FRAME_FOCAL=
make evaluate-dtu SCENE=scan24 RUN=runs/real/dtu/scan24 DATA=runs/real/dtu_dataset SEQ_ROOT=runs/real/dtu_benchmark \
    PER_FRAME_FOCAL= OBJECT_DEPTH_INPUT=runs/real/dtu/scan24/depth/final
```

`recon.evaluation.metrics.dtu` reports the official Chamfer (`--sampling grid` for DTUeval-python's own sampling), the
shape Chamfer after a scaled alignment, and the size error that alignment removed.

</details>

<details>
<summary><b>Tanks and Temples</b></summary>

Whole-scene reconstruction (`OBJECT_TSDF=scene`, `TSDF_ARGS="--adaptive-voxel --bounds-cameras 1.1 --tiles 0"`),
scored on `mesh/scene_light.ply` with Gomez et al.'s uniform-sampling evaluation
([TNTUniScanEvals](https://github.com/diego1401/TNTUniScanEvals), not included). For the reference-camera protocol,
`recon.cameras.reference` substitutes the benchmark's reference trajectory (`--skip-missing` leaves out frames without a
reference pose).

</details>

## 8. Code map

```mermaid
flowchart LR
    R(("recon/"))
    R --> I["inputs/<br/>capture · dtu"]
    R --> M["masks/<br/>birefnet · sam_hq"]
    R --> C["cameras/<br/>matching · sfm · solve<br/>export · reference"]
    R --> D["depth/<br/>batch · grounding · import_depth<br/>monocular/ · multiview/ · fusion/<br/>consistency · consensus<br/>gaussian_refine · anchor · specular_*"]
    R --> S["surface/<br/>tsdf · object · clean · denoise<br/>points · texture · simplify · preview"]
    R --> E["evaluation/<br/>metrics/ · diagnostics/<br/>benchmark/ · baselines/"]
    R --> A["apps/<br/>construct · view_ply"]
    R --> K["common/<br/>cameras · COLMAP I/O · PLY I/O"]

    classDef pkg fill:#eff6ff,stroke:#2a78d6,color:#0f172a
    class I,M,C,D,S,E,A,K pkg
```

`tests/` mirrors `recon/` (`make test`). The `Makefile` is the stage graph (`make help`). `third_party/` (peer
checkouts) and `runs/` (data, weights and outputs) are not tracked. Start reading `recon/depth/gaussian_refine.py` at the
guide at its top.

---

## Appendix A: Licences of components

> ⚠️ The default pipeline uses models with **non-commercial** licences, and anyone running it inherits those terms.
> Weights are downloaded by `make setup` and never committed.

Each non-commercial model sits in its own module and stage, so it can be swapped for a commercially licensed
alternative. Code from non-commercial repositories is called as a separate dependency and never copied into this
project. Adapted code is credited where it is used and in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<details>
<summary><b>Component table</b></summary>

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

</details>

## Appendix B: Credits

<details>
<summary><b>The methods, models and datasets this project builds on</b></summary>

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
- **Media in this README:** the Tanks and Temples photos and laser scans are from the benchmark (Knapitsch et al.);
  DTU scan110 is from DTU (Jensen et al.).

</details>
