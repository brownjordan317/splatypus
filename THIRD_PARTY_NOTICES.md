# Third-party notices

This file records code in `recon/` that was adapted from other projects, with
the licence notices those projects require. Libraries and models that are only
called (COLMAP, LightGlue, SuperPoint, ALIKED, MoGe, VGGT, DINOv3 (through timm), SAM-HQ, BiRefNet, 2DGS, Open3D, PyTorch,
gsplat, libigl, xatlas, scikit-image, SciPy, and TRELLIS (MIT; J. Xiang et al., CVPR 2025) for the fill experiment) keep
their own licences in `third_party/` or their packages; see the README's
"Licences of components" and "Credits and citations" sections.

`recon/depth/gaussian_refine.py` is not listed below: it reimplements PGSR's published method from the
paper and contains none of its code, as its docstring records. The same applies to the two segmentation
methods it now carries, both reimplemented from their papers with none of their code: the per-Gaussian
identity feature supervised by 2D masks (Gaussian Grouping, Ye et al. 2024; SAGA, Cen et al. 2023) in
`render_labels`, and the closed-form optimal label assignment in `solve_labels` (FlashSplat, Shen et al.,
ECCV 2024, whose own release is under the research-only Gaussian-Splatting licence, so none of it is used
or vendored here). The methods the newer stages call are
credited where they are used - the generalised winding number (Jacobson et al., SIGGRAPH 2013; Barill et
al., SIGGRAPH 2018) through libigl in `recon/surface/watertight.py`, shape from silhouette (Laurentini,
TPAMI 1994) for the visual hull there, and xatlas for UV unwrapping in `recon/surface/texture.py`. `recon/surface/denoise.py` reimplements
bilateral normal filtering (Zheng et al., IEEE TVCG 2011) and its vertex update (Sun et al., IEEE TVCG 2007)
from the papers, with none of their code; `orient_faces` in `recon/surface/components.py` reproduces the result of
libigl's `bfs_orient` (MPL-2.0) with our own sort-and-tree method, none of libigl's code; `crop_mesh` there reproduces
Open3D's `TriangleMesh.crop` (MIT), `recon/surface/taubin.py` (with `taubin.cpp`) Open3D's `filter_smooth_taubin` (MIT), and `frame_votes_gpu` in `recon/surface/object.py` OpenCV's `remap` (Apache-2.0)
from their observed results, with none of their code; and `recon/depth/fusion/highlights.py` the multi-view
diffuse-specular separation of Lin et al. (ECCV 2002) the same way.

Four options added to the same file on 2026-11-20 (all off by default, under test) are likewise written from the papers with none of their code: the 3D filter (`mip_filter`, `Gaussians3D._effective`; Mip-Splatting, Yu et al., CVPR 2024), the ray-colour variance (`Gaussians3D._ray_colour`; AmbiSuR, arXiv 2605.12494), the local-PCA regulariser (`pca_losses`; PCAsplat, arXiv 2610.11011, code unreleased) and the decoupled appearance network (`Appearance`; VastGaussian, Lin et al., CVPR 2024, as GOF uses it). AmbiSuR's 2-sigma truncation is a three-line patch to gsplat's 3D rasteriser (Apache-2.0) in a separate copy, `~/.venvs/me566-gsplat-trunc` (`runs/tnt_diag/peer_ablate.sh`), never the default environment. Geometry-Grounded Gaussian Splatting (HKUST-SAIL, Gaussian-Splatting licence, research only) is run unmodified from `third_party/GGGS` in its own environment as a comparison and helper candidate (its depth exporter, which only called its renderer, was archived 2026-11-30).

The photometric judge in the same file (`photometric_costs`, `photometric_gate`, `Priors.rejudge`, 2026-11-12) is also written from published methods with none of their code: patches warped by the local plane's homography and scored by normalised cross-correlation (PGSR, Chen et al. 2024; as in its multi-view term), and a pixel's cost taken as the mean of its best few neighbouring views so occlusion does not count against it (the best-k aggregation of multi-view stereo, e.g. COLMAP's PatchMatch, Schönberger et al. 2016). The report-only descriptor sweep (`runs/tnt_diag/descriptor_sweep.py`) places each minimum to sub-millimetre with a parabola through the lowest cost and its two neighbours, the standard sub-pixel refinement of stereo matching.

# Adapted code


Speed options added to `recon/depth/gaussian_refine.py` on 2026-11-24 call libraries (`--fused-ssim` on in `make recipe` since 2026-11-25 and installed by `make setup-gaussian` at the pinned commit; `--selective-adam` off) rather than copy code: `--fused-ssim` calls fused-ssim (R. Goel et al., used in Taming 3DGS, Mallick et al., SIGGRAPH Asia 2024; MIT; https://github.com/rahul-goel/fused-ssim, commit a7c48d6 in `~/.venvs/me566-pgsr-new`, a source build from the FastGS-PGSR submodule in `~/.venvs/me566-pgsr`), and `--selective-adam` uses gsplat's `SelectiveAdam` (Apache-2.0; the sparse Adam of Taming 3DGS). BiRefNet's own environment `~/.venvs/me566-birefnet` (2026-11-24) installs the same pinned model through transformers.

## DTUeval-python

Source: https://github.com/jzhangbs/DTUeval-python (eval.py)
Used in: `recon/evaluation/metrics/dtu.py`: the DTU chamfer protocol and its constants, and `sample_grid` (`--sampling grid`), a vectorised port of its per-triangle mesh sampling (`sample_single_tri`)

```text
MIT License

Copyright (c) 2021 Jingyang Zhang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## NeuS

Source: https://github.com/Totoro97/NeuS (models/dataset.py, load_K_Rt_from_P)
Used in: `recon/inputs/dtu/prepare.py`: `decompose`, splitting a DTU projection matrix into intrinsics and pose

```text
MIT License

Copyright (c) 2021 Peng Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## IDR

Source: https://github.com/lioryariv/idr (load_K_Rt_from_P, which NeuS took from IDR)
Used in: `recon/inputs/dtu/prepare.py`: `decompose`

```text
MIT License

Copyright (c) 2020 Lior Yariv

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## MobileBrick evaluation

Source: https://github.com/ActiveVisionLab/MobileBrick (evaluations/evaluate_3d.py)
Used in: `recon/evaluation/metrics/mobilebrick.py`: the official 3D protocol (ICP gate, visibility crop, sampling, thresholds, chamfer)

```text
MIT License

Copyright (c) 2023 Active Vision Laboratory

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Tanks and Temples toolbox

Source: https://github.com/isl-org/TanksAndTemples (python_toolbox/evaluation: run.py, registration.py, evaluation.py), in the variant bundled with 2DGS (scripts/eval_tnt)
Used in: `recon/evaluation/metrics/tnt.py`: trajectory alignment, ICP refinement schedule, cropping and precision/recall/F-score, per-scene thresholds

```text
The MIT License (MIT)

Copyright (c) 2017 Arno Knapitsch, Jaesik Park, Qian-Yi Zhou, Vladlen Koltun

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

# Reimplemented behaviour (no code copied)

| Where | What it reproduces | Source |
|---|---|---|
| `recon/cameras/matching.py`: `sequential_pairs` | COLMAP's sequential pair selection with quadratic overlap | COLMAP, `src/colmap/controllers/pairing.cc` (BSD-3-Clause) |
| `recon/depth/multiview/patchmatch.py`: `read_array`, `write_array` | COLMAP's dense depth and normal map file format | COLMAP, `scripts/python/read_write_dense.py` (BSD-3-Clause) |
| `recon/depth/multiview/propagate.py` | Slanted-plane propagation and random refinement, written from the papers | PatchMatch (Barnes et al., 2009), PatchMatch Stereo (Bleyer et al., BMVC 2011), Gipuma (Galliani et al., ICCV 2015), COLMAP (Schoenberger et al., ECCV 2016), ACMH (Xu and Tao, CVPR 2019) (methods) |
| `recon/depth/multiview/vggt.py`: `unpad_depth` | Inverse of VGGT's `load_and_preprocess_images(mode='pad')` | VGGT, `vggt/utils/load_fn.py` (VGGT License) |
| `recon/masks/birefnet.py`: `foreground` | Inference preprocessing (1024×1024 resize, ImageNet normalisation, sigmoid of the last output) | BiRefNet model card and `inference.py`, https://github.com/ZhengPeng7/BiRefNet (MIT, Copyright (c) 2024 ZhengPeng) |
| `recon/evaluation/metrics/pose_auc.py` | Relative pose errors and AUC (`calculate_auc_np`, `rotation_angle`, `translation_angle`) | Depth Anything 3, `src/depth_anything_3/bench/utils.py` (Apache-2.0, ByteDance), after VGGT's CO3D evaluation and PoseDiffusion |
| `recon/evaluation/baselines/twodgs.py`: `cull` | 2DGS's DTU mesh culling with dilated masks | 2DGS, `scripts/eval_dtu/evaluate_single_scene.py` (Gaussian-Splatting License) |
| `recon/evaluation/baselines/vggt_feedforward.py` | Inverse of VGGT's padded preprocessing for intrinsics; pose decoding via VGGT's own `pose_encoding_to_extri_intri` | VGGT, `vggt/utils/load_fn.py`, `vggt/utils/pose_enc.py` (VGGT License) |
| `recon/evaluation/metrics/mesh.py`: `pose_similarity` | Chordal L2 rotation averaging | Hartley et al., "Rotation Averaging", IJCV 2013 (method) |
| `recon/surface/tsdf.py` | VoxelBlockGrid integration sequence | Open3D, `examples/python/t_reconstruction_system/integrate.py` (MIT) |

## Whole-scene visibility vote

`recon/depth/consensus.py` is an independent GPU implementation of the support / free-space-violation vote of Merrell et al., "Real-Time Visibility-Based Fusion of Depth Maps" (ICCV 2007). No code from that work is used.
`recon/depth/multiview/pi3.py` runs π³X (Wang et al. 2025, https://github.com/yyfz233/Pi3; code BSD-3-Clause, Pi3X weights CC BY-NC 4.0); its `model_grid` re-derives π³'s input sizing (`load_images_as_tensor`).
`runs/tnt_diag/seegroup_depth.py` loads SeeGroup's model, config and layer ordering from `third_party/SeeGroup` (Wen et al., CVPR 2026, BSD-3-Clause; checkpoint Hermera/SeeGroup).

## Density-invariant Tanks and Temples scoring

The face-count bias of the Tanks and Temples mesh protocol was named by Gomez et al., "From Blobs to Spokes: High-Fidelity Surface Reconstruction via Oriented Gaussians" (arXiv 2604.07337, 2026). `runs/tnt_diag/gomez_uniform.sh` runs their published evaluation unmodified from `third_party/TNTUniScanEvals` (https://github.com/diego1401/TNTUniScanEvals, commit 141d571; a modified Tanks and Temples toolbox; the repository carries no licence file, so it is run for comparison only and not redistributed); `runs/tnt_diag/trajectory_to_log.py` writes our cameras in the .log format it reads. `runs/tnt_diag/gomez_scan.sh` runs the same repository's virtual-scanning evaluation, also unmodified, in its own environment `~/.venvs/me566-tntscan` with nvdiffrast 0.4.0 (https://github.com/NVlabs/nvdiffrast, commit 253ac4f; NVIDIA Source Code License, non-commercial; installed, not redistributed); `runs/tnt_diag/scan_workspace.py` writes a run's cameras and photos as the COLMAP folder it reads.

## IEEEtran (paper/IEEEtran.cls, paper/IEEEtran.bst)

IEEEtran LaTeX class and BibTeX style v1.8b by Michael Shell and contributors (http://www.michaelshell.org/tex/ieeetran/, https://ctan.org/pkg/ieeetran), distributed under the LaTeX Project Public License 1.3; copied unchanged from CTAN for the paper build.
