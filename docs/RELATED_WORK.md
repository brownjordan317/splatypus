# Related work for the contribution candidates (2026-11-13)

The user (2026-11-08) named four candidates: (1) fast calibration-free reconstruction competitive with calibrated peers,
(2) DTU Chamfer conflating scale (focal) error with shape error - (1) and (2) one paper; (3) the held-out acceptance judge;
(4) hole filling that fills real gaps, never unseen backs. On 2026-11-13 the user agreed to make (1) + (2) the ME566 paper and
keep (3) as a second contribution only if its evidence grows. First search (web, 2026-11-13); to be extended.

## (1) Calibration-free surface reconstruction on DTU and Tanks and Temples

- Sparfels (Jena et al., ICCV 2025, https://arxiv.org/html/2505.02178): a few unposed images; MASt3R bootstrap, then
  bundle-adjusting 2D Gaussian splatting by render-and-compare; outputs a mesh; VGGT initialisation also works. Sparse
  views, not full captures.
- Depth Anything 3 (https://www.alphaxiv.org/abs/2511.10647v1): reports DTU Chamfer (mm) pose-free and pose-provided;
  aligns predicted poses to the reference before fusion.
- G3Splat (https://arxiv.org/pdf/2512.17547): pose-free generalisable splatting; meshes aligned by one global similarity
  transform before Chamfer.
- FrozenRecon (https://arxiv.org/pdf/2308.05733): pose-free from frozen depth models; scale by median depth ratio, then ICP.
- Gesplat (https://arxiv.org/pdf/2510.10097): pose-free splatting, six views, image metrics only on Tanks and Temples.
- An evaluation of DUSt3R / MASt3R / VGGT (https://arxiv.org/pdf/2507.14798) and a review table: DTU point-cloud overall
  MASt3R 0.374, VGGT 0.382, DUSt3R 1.741 (camera settings in that table uncertain).
- Posed surface methods (the peers): Quadratic Gaussian Splatting (ICCV 2025,
  https://openaccess.thecvf.com/content/ICCV2025/papers/Zhang_Quadratic_Gaussian_Splatting_High_Quality_Surface_Reconstruction_with_Second-order_Geometric_ICCV_2025_paper.pdf),
  DTU mean Chamfer 0.54 mm (2DGS 0.80, GOF 0.74), T&T mean F1 0.50; MILo (https://arxiv.org/html/2506.24096); PGSR, 2DGS.
  UNISURF (https://arxiv.org/pdf/2104.10078): COLMAP (trim 7) has the best DTU Chamfer but holed meshes.
- **Gap:** none found reports mesh Chamfer on DTU and F-score on Tanks and Temples for a full-capture, calibration-free
  pipeline against calibrated peers under both camera protocols. That is (1)'s place.

## (2) Scale error versus shape error in DTU Chamfer

- Pose-free papers align before scoring, each its own way: one global similarity transform (G3Splat - which hides scale
  error entirely), median depth ratio and ICP (FrozenRecon), pose alignment before fusion (Depth Anything 3).
- UAVFF3D (https://arxiv.org/pdf/2605.17942): aligning predicted poses and geometry separately flatters feed-forward
  methods; one scene-level similarity transform instead (UAV scenes).
- A deformable-dynamics paper (https://arxiv.org/pdf/2112.03728) separates shape from position by centring point sets
  before Chamfer; shape-completion work notes pose and scale bias in benchmarks.
- **Gap:** no DTU-specific analysis found showing that Chamfer mixes scale error into shape error, or that results under
  different alignment protocols are not comparable. Our scan37 case (shape score 0.449 / 0.448, Chamfer 0.91 / 0.46) is
  that analysis's core example; the proposal is to report scale error and shape error (after similarity alignment)
  separately, under both camera protocols.

## (2b) Mesh density bias in the Tanks and Temples mesh protocol (searched 2026-11-16)

The user (2026-11-16) proposed a DTU-like, density-invariant Tanks and Temples evaluation as a contribution. Prior art:

- From Blobs to Spokes (Gomez, Guédon, Maruani, Gong, Ovsjanikov; arXiv 2604.07337, 8 Apr 2026,
  https://arxiv.org/html/2604.07337): states the legacy script "builds the predicted surface point cloud from the vertices
  and face centers of the extracted mesh, biasing metrics toward denser tessellations"; their own meshes score 0.50 with 2
  pivots and 0.54 with 9 under it. They evaluate instead by uniformly sampling "a fixed number of points from the
  reconstructed mesh surface within the GT crop volume" (count not given in the main text), and add a "virtual scanning"
  protocol because laser ground truth has occlusion holes; they argue PGSR's TSDF holes "coincide with those of the ground
  truth scan" (uniform-sampling means: PGSR 0.52, 2DGS 0.33, GOF 0.31). **The bias and a uniform-sampling fix are
  published; ours is not new as such.**
- Martine (Bruneau et al., arXiv 2611.11602, 8 Nov 2026, https://arxiv.org/html/2611.11602): object benchmark; "a
  significant discrepancy in density can bias both the Chamfer distance and the F-score"; samples faces on a 0.05 mm grid
  and thins to the same spacing for prediction and ground truth.
- MILo (arXiv 2506.24096) produces light meshes; not yet checked whether it discusses the bias (PDF too large to fetch).

What could still be ours: sampling at a fixed spacing tied to the benchmark's tau (density-invariant by construction,
where a fixed point count depends on how much stray surface sits in the crop); measuring the inflation on several
peers' meshes under both camera protocols; and pairing it with (2) as one evaluation-pitfalls contribution (DTU Chamfer
mixes scale with shape; the Tanks and Temples mesh protocol mixes face count with surface).

## (3) Ground-truth-free checks with held-out views

- Asadi, "Hold-Out Self-Validation Cannot Certify Photogrammetric Accuracy: Saturation and Blindness to Coherent
  Distortion" (arXiv 2607.24852; earlier version 2607.01556): a track-leakage-free hold-out (withheld views re-localised
  only against points two or more retained views support) catches fragmentation but not globally distorted, internally
  self-consistent models (55-106 m wrong at confidence 1.00 at three of four captures); a diagnostic, not a certificate.
- Multi-view consistency metrics when 3D foundation models hallucinate (https://arxiv.org/pdf/2605.18754; MEt3R-style
  metrics depend on learned backbones); reference-free radiance-field quality (https://arxiv.org/pdf/2609.07346);
  photometric consistency as an unsupervised MVS training signal (https://arxiv.org/pdf/1905.02706v2), with occlusion and
  lighting as known confounds.
- **Position of our score** (`runs/tnt_diag/heldout_score.py`): it scores the fused mesh's geometry through real unseen
  photos (not rendered appearance, which can be right on wrong geometry) and ranked 10 dev meshes as the laser does. It
  shares Asadi's blind spot - a coherent distortion of geometry and estimated cameras together (scale, a smooth bend) stays
  photo-consistent - so it judges internal geometric consistency per scene (what the judge needs), not absolute accuracy;
  (2) measures the part it cannot see.

## (4) Newest peers on Tanks and Temples, and what they do that we do not (searched 2026-11-20)

Barn F as each paper reports it (legacy TnT metric unless marked). PGSR 0.66 in every table.

| Method | Barn | Mean | What is new | Meshing | Code |
|---|---|---|---|---|---|
| Geometry-Grounded GS (GGGS, arXiv 2601.17835) | 0.70 | 0.60 | Gaussians as stochastic solids; depth = exact volumetric median (T = 0.5, bisection from RaDe-GS's depth, closed-form gradient to every Gaussian on the ray); Mip-Splatting 3D filter; GOF densification; PGSR multi-view terms and exposure | marching tetrahedra (TnT), TSDF (DTU) | github.com/HKUST-SAIL/Geometry-Grounded-Gaussian-Splatting |
| AmbiSuR (arXiv 2605.12494) | 0.67 | 0.589 | on PGSR, 30k: Gaussians truncated at 2 sigma; ray-colour variance loss; high/low SH-energy Gaussians flagged and only those pulled to prior normals; Depth Anything 3 multi-view depth as an L1 prior and initial cloud | TSDF | not yet |
| GeoSVR (NeurIPS 2025, 2509.18090) | 0.68 | 0.56 | sparse voxels (SVRaster), not Gaussians; Depth Anything V2 depth weighted by a per-voxel uncertainty; voxel surface regularisation; PGSR-style multi-view terms | TSDF | github.com/Fictionarry/GeoSVR (built on SVRaster + Inria code) |
| Gaussian Wrapping, "From Blobs to Spokes" (arXiv 2604.07337) | 0.64 (uniform) | 0.48 (uniform) | oriented Gaussians, watertight pivot-based marching tetrahedra | tetrahedra | project page |
| PCAsplat (arXiv 2610.11011) | n/a | "matches the best" | differentiable local PCA on Gaussian centres, reaching Gaussians no view supervises | TSDF | not yet |

Under Gomez et al.'s uniform sampling (our verdict; table in 2604.07337) nobody beats PGSR on Barn: PGSR 0.65, Gaussian Wrapping 0.64, GGGS 0.57, MILo 0.40, GOF 0.40. Field meshing (tetrahedra) loses under that protocol, so it is not our route to Barn. What separates the leaders from PGSR is training: an exact depth, a 3D filter, better densification, and learned or mono depth priors.
