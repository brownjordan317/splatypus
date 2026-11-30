"""Helpers of the planar-Gaussian refinement that run without gsplat."""
import numpy as np
import torch

from recon.depth.gaussian_refine import depth_normals, fit_settled, quaternion_from_normal, rotation_matrices, ssim


def rotate_z(quaternion: np.ndarray) -> np.ndarray:
    w, x, y, z = quaternion
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def test_quaternions_turn_the_z_axis_onto_each_normal():
    normals = np.array([[0, 0, 1.], [0, 0, -1.], [1, 0, 0.], [0, .6, .8]])
    for normal, quaternion in zip(normals, quaternion_from_normal(normals)):
        assert np.allclose(np.linalg.norm(quaternion), 1)
        assert np.allclose(rotate_z(quaternion), normal, atol=1e-6)


def test_ssim_is_one_for_identical_images_and_lower_for_noise():
    image = torch.rand(3, 32, 32)
    assert torch.isclose(ssim(image, image), torch.tensor(1.), atol=1e-4)
    assert ssim(image, torch.rand(3, 32, 32)) < .5


def test_rotation_matrices_match_the_quaternion_z_axis():
    normals = np.array([[0, 0, 1.], [1, 0, 0.], [0, .6, .8]])
    rotation = rotation_matrices(torch.tensor(quaternion_from_normal(normals), dtype=torch.float32))
    assert torch.allclose(rotation @ rotation.transpose(1, 2), torch.eye(3).expand(3, 3, 3), atol=1e-5)
    assert torch.allclose(rotation[:, :, 2], torch.tensor(normals, dtype=torch.float32), atol=1e-5)


def test_depth_normals_of_a_tilted_plane_face_the_camera():
    K = torch.tensor([[100., 0, 32], [0, 100., 24], [0, 0, 1]])
    normal = torch.tensor([0., .6, -.8])                     # plane n·X = -4, seen from the origin
    v, u = torch.meshgrid(torch.arange(48.), torch.arange(64.), indexing='ij')
    ray = torch.stack(((u - 32) / 100, (v - 24) / 100, torch.ones_like(u)), -1)
    depth = -4 / (ray @ normal)
    estimated = depth_normals(depth, K)[5:-5, 5:-5]
    assert torch.allclose(estimated, normal.expand_as(estimated), atol=1e-4)



def test_axis_angle_matrices_match_scipy_and_have_a_gradient_at_zero():
    import torch
    from scipy.spatial.transform import Rotation
    from recon.depth.gaussian_refine import axis_angle_matrices
    vectors = np.array([[0., 0., 0.], [.3, -.2, .1], [0., 0., 1.5]])
    got = axis_angle_matrices(torch.tensor(vectors, dtype=torch.float64)).numpy()
    assert np.allclose(got, Rotation.from_rotvec(vectors).as_matrix(), atol=1e-9)
    zero = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    axis_angle_matrices(zero)[0, 0, 1].backward()
    assert torch.isfinite(zero.grad).all() and zero.grad.abs().sum() > 0


def test_refined_viewmats_identity_and_translation_in_radius_units():
    import torch
    from recon.depth.gaussian_refine import refined_viewmats
    base = torch.eye(4, dtype=torch.float64)[None].repeat(2, 1, 1)
    base[1, :3, 3] = torch.tensor([1., 2., 3.], dtype=torch.float64)
    delta = torch.zeros(2, 6, dtype=torch.float64)
    assert torch.allclose(refined_viewmats(base, delta, 5.), base)
    delta[0, 3:] = torch.tensor([.1, 0., 0.], dtype=torch.float64)
    assert torch.allclose(refined_viewmats(base, delta, 5.)[0, :3, 3], torch.tensor([.5, 0., 0.], dtype=torch.float64))


def test_write_refined_cameras_round_trips(tmp_path):
    from scipy.spatial.transform import Rotation
    from recon.common.trajectory import load_poses
    from recon.depth.gaussian_refine import write_refined_cameras
    model = tmp_path / 'model'
    model.mkdir()
    (model / 'cameras.txt').write_text('1 SIMPLE_PINHOLE 100 80 90 50 40\n')
    (model / 'points3D.txt').write_text('')
    (model / 'images.txt').write_text('# header\n1 1 0 0 0 0 0 0 1 00000000.png\n\n2 1 0 0 0 1 0 0 1 00000001.png\n10 20 -1\n')
    trajectory = tmp_path / 'trajectory.csv'
    trajectory.write_text('frame,status,tx,ty,tz,qx,qy,qz,qw,matches\n0,tracked,0,0,0,0,0,0,1,5\n1,tracked,-1,0,0,0,0,0,1,6\n')
    view = np.tile(np.eye(4), (2, 1, 1))
    view[0, :3, :3] = Rotation.from_rotvec([0, .2, 0]).as_matrix()
    view[0, :3, 3] = [.5, 0, 0]
    view[1, :3, 3] = [1, 0, 0]
    write_refined_cameras(model, trajectory, [0, 1], view, tmp_path / 'out')
    lines = (tmp_path / 'out/sparse_txt/images.txt').read_text().splitlines()
    assert lines[0] == '# header' and lines[4] == '10 20 -1' and lines[3].endswith('00000001.png')
    poses = load_poses(tmp_path / 'out/trajectory.csv')
    assert np.allclose(poses[0][0], view[0, :3, :3].T) and np.allclose(poses[0][1], -view[0, :3, :3].T @ view[0, :3, 3])
    assert np.allclose(poses[1][1], [-1, 0, 0])
    assert (tmp_path / 'out/trajectory.csv').read_text().splitlines()[1].endswith(',5')


def test_the_membrane_spans_a_framed_gap_but_not_open_space_past_a_silhouette():
    from recon.depth.gaussian_refine import enclosed_membrane
    depth = np.zeros((40, 40), np.float32)
    depth[20:, 5:35] = 2.0                      # a body whose top edge is a silhouette against open sky
    depth[26:34, 12:28] = 0                     # a window inside it, framed on every side
    membrane = enclosed_membrane(depth)
    assert np.allclose(membrane[27:33, 13:27], 2.0, atol=1e-3)
    assert (membrane[:20] == 0).all()


def _plane_scene(H=96, W=128, z0=2.):
    """Three cameras about 15 degrees apart looking at a textured plane z = z0 (world frame = camera 0), their photos,
    and each camera's true depth of the plane."""
    from recon.depth.gaussian_refine import backproject, project, sample
    rng = np.random.default_rng(0)
    texture = torch.tensor(cv2_blur(rng.random((200, 200)).astype(np.float32)))
    K = torch.tensor([[100., 0, W / 2], [0, 100., H / 2], [0, 0, 1]])
    mats = []
    for angle in (0., .26, -.26):                      # rotate about the plane's centre, around the y axis
        c, s = np.cos(angle), np.sin(angle)
        R = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        centre = np.array([0, 0, z0]) - R.T @ np.array([0, 0, z0])
        m = np.eye(4); m[:3, :3], m[:3, 3] = R, -R @ centre
        mats.append(m)
    viewmats = torch.tensor(np.stack(mats), dtype=torch.float32)
    v, u = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing='ij')
    images, depths = [], []
    for m in viewmats:
        R, t = m[:3, :3], m[:3, 3]
        rays = torch.stack(((u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)), -1) @ R   # world directions
        centre = -R.T @ t
        lam = (z0 - centre[2]) / rays[..., 2]
        X = centre + lam[..., None] * rays
        images.append(sample(texture, (X[..., 0] + 2) * 50, (X[..., 1] + 2) * 50))
        depths.append(((X - centre) @ R.T)[..., 2])
    return torch.stack(images), torch.stack(depths), K[None].repeat(3, 1, 1), viewmats


def cv2_blur(x):
    import cv2
    return cv2.GaussianBlur(x, (0, 0), 1.5)


def test_the_photometric_judge_favours_the_candidate_at_the_true_depth():
    from recon.depth.gaussian_refine import photometric_costs, photometric_gate
    images, depth, K, viewmats = _plane_scene()
    near = [[1, 2], [0, 2], [0, 1]]
    # candidates: the true depth and one 0.2% off (they agree, so the cost noise is measured there) and one 5% too far (about 1.3 px)
    candidates = torch.stack([depth, depth * 1.002, depth * 1.05]).half()
    cost = photometric_costs(candidates, images, K, viewmats, near, 'cpu', best=1)
    centre = (slice(None), 0, slice(30, 66), slice(40, 88))
    c = cost[centre].float()
    assert torch.nanmedian(c[0]) < .1 < torch.nanmedian(c[2])
    gate, sigma, won = photometric_gate(cost, candidates, .005)
    assert sigma is not None
    g = gate[centre].float()
    assert g[0].median() > .9 and g[2].median() < .1
    assert won[2] < .1


def test_the_fits_geometry_decides_which_photos_judge_a_pixel():
    from recon.depth.gaussian_refine import photometric_costs
    images, depth, K, viewmats = _plane_scene()
    near = [[1, 2], [0, 2], [0, 1]]
    # a candidate 30% behind the fitted plane is hidden from every neighbour, so no photo may judge it; the true surface
    # is still judged, as without the fit
    candidates = [depth.half(), (depth * 1.3).half()]
    free = photometric_costs(candidates, images, K, viewmats, near, 'cpu', best=1)
    seen = photometric_costs(candidates, images, K, viewmats, near, 'cpu', best=1, visible=depth.half(), tolerance=.01)
    centre = (0, slice(30, 66), slice(40, 88))
    assert torch.isfinite(free[1][centre]).float().mean() > .9
    assert torch.isfinite(seen[1][centre]).float().mean() < .05
    assert torch.allclose(torch.nan_to_num(seen[0][centre].float()), torch.nan_to_num(free[0][centre].float()), atol=1e-3)


def test_a_noveto_prior_pulls_where_the_fit_is_far_off_and_others_are_unchanged():
    import torch
    from recon.depth.gaussian_refine import Priors
    pri = Priors.__new__(Priors)
    pri.device, pri.inside, pri.pixel_trust, pri.fit_veto, pri.noveto = 'cpu', None, None, True, None
    H = W = 4
    rendered = torch.full((H, W), 10., requires_grad=True)
    target = torch.full((2, 1, H, W), 11.5)                      # 15% away from the fit, both sources
    pri.depth = target.half(); pri.static = torch.ones((2, 1, H, W), dtype=torch.float16)
    base = pri.loss(0, rendered, .005, .01)
    base.backward()
    assert rendered.grad.abs().max() == 0                         # clipped and vetoed: no pull at all
    rendered.grad = None
    pri.noveto = torch.tensor([False, True])
    loss = pri.loss(0, rendered, .005, .01)
    loss.backward()
    assert rendered.grad.abs().min() > 0                          # the no-veto source pulls
    # the vetoed source still contributes nothing: the gradient equals the no-veto source's alone
    pri.depth = target[1:].half(); pri.static = torch.ones((1, 1, H, W), dtype=torch.float16); pri.noveto = torch.tensor([True])
    r2 = rendered.detach().clone().requires_grad_(True)
    pri.loss(0, r2, .005, .01).backward()
    assert torch.allclose(r2.grad, rendered.grad, rtol=0, atol=1e-7)


def test_best_combine_lets_an_added_weaker_candidate_change_nothing_where_it_loses():
    import torch
    from recon.depth.gaussian_refine import Priors
    pri = Priors.__new__(Priors)
    pri.device, pri.inside, pri.pixel_trust, pri.fit_veto, pri.noveto = 'cpu', None, None, True, None
    H = W = 4
    good = torch.full((1, 1, H, W), 10.02); good[..., 0, 0] = 0          # the good source has a hole at one pixel
    static = torch.cat([torch.full((1, 1, H, W), .9), torch.full((1, 1, H, W), .3)])
    def grad(weak_value, combine):
        weak = torch.full((1, 1, H, W), 9.99); weak[..., 1:, :] = weak_value  # the weak source, varied where the good one has depth
        pri.depth, pri.static, pri.combine = torch.cat([good, weak]).half(), static.half(), combine
        r = torch.full((H, W), 10., requires_grad=True)
        pri.loss(0, r, .005, .01).backward()
        return r.grad
    # mean: the weak source's depth moves the pull wherever it is gated in
    assert not torch.allclose(grad(9.99, 'mean'), grad(10.01, 'mean'))
    # best: where the good source wins, the weak source's depth changes nothing; it pulls only in the good source's hole
    a, b = grad(9.99, 'best'), grad(10.01, 'best')
    assert torch.equal(a, b)
    assert a[0, 0] > 0                                                      # the weak source (nearer) fills the hole


def test_pgsr_rules_keep_the_absolute_gradient_from_cloning_and_prune_huge_gaussians():
    import torch
    from recon.depth.gaussian_refine import Gaussians, densify, NAMES
    xyz = np.array([[0., 0, 1], [1, 0, 1], [2, 0, 1], [3, 0, 1]])
    spacing = np.array([.01, .5, .5, 5.])
    def run(**rules):
        g = Gaussians(xyz, np.full((4, 3), .5), np.tile([0., 0, 1], (4, 1)), spacing, 'cpu')
        opt = torch.optim.Adam([{'params': [getattr(g, n)], 'name': n} for n in NAMES])
        grown = densify(g, opt, torch.zeros(4), 1., split_size=.1, min_opacity=.005,
                        abs_gradient=torch.ones(4), abs_threshold=.5, **rules)
        return grown, len(g.means)
    # Ours: the absolute gradient grows every Gaussian - the small one is cloned, the three large ones split.
    assert run()[0][:2] == (3, 1)
    # PGSR: it only splits large Gaussians that are wide on screen (here the second), and the huge one is pruned.
    (split, cloned, pruned), count = run(abs_split_only=torch.tensor([True, True, False, False]), world_prune=1.)
    assert (split, cloned, pruned) == (1, 0, 1)
    assert count == 4 - 1 - 1 + 2


def test_the_fit_settles_when_the_pass_to_pass_drop_is_within_its_noise():
    g = torch.Generator().manual_seed(0)
    noisy = lambda mean: mean + .01 * torch.randn(400, generator=g)
    assert not fit_settled(noisy(.30), noisy(.20))          # still falling well beyond the spread
    assert fit_settled(noisy(.200), noisy(.2001))           # within the standard error
    assert fit_settled(noisy(.20), noisy(.21))              # rising: settled
    assert not fit_settled(torch.tensor([.2]), noisy(.1))   # too few views to judge


def _planar(n: int, size: float = .01):
    from recon.depth.gaussian_refine import Gaussians3D
    rng = np.random.default_rng(0)
    xyz = np.column_stack((rng.uniform(-1, 1, (n, 2)), np.zeros(n)))
    return Gaussians3D(xyz, np.full((n, 3), .5), np.tile([0, 0, 1.], (n, 1)), np.full(n, size), 'cpu')


def test_the_mip_filter_takes_the_nearest_views_footprint_and_widens_only_the_plane():
    from types import SimpleNamespace
    from recon.depth.gaussian_refine import mip_filter
    g = _planar(50)
    K = torch.tensor([[100., 0, 50], [0, 100., 50], [0, 0, 1]])
    view = lambda z: torch.tensor([[1., 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, z], [0, 0, 0, 1]])
    views = SimpleNamespace(viewmats=torch.stack([view(2.), view(4.)]), K=torch.stack([K, K]), width=100, height=100, radius=1.)
    f = mip_filter(g, views, [0, 1])
    assert torch.allclose(f, torch.full_like(f, 2 / 100 * .2 ** .5))       # the nearer camera's footprint, x sqrt(0.2)
    g.filter3d = f
    scales, opacities = g._effective()
    raw = torch.exp(g.scales)
    thin = raw.argmin(1)
    assert torch.allclose(scales.gather(1, thin[:, None]), raw.gather(1, thin[:, None]))   # the normal axis stays thin
    assert (scales > raw - 1e-9).all() and (opacities < torch.sigmoid(g.opacities)).all()


def test_local_pca_reads_a_plane_and_penalises_scatter_off_it():
    from recon.depth.gaussian_refine import pca_losses, pca_neighbours
    flat = _planar(400)
    index = pca_neighbours(flat.means, 16)
    assert (index[:, 0] == torch.arange(400)).all()                         # itself first
    eigen, alignment = pca_losses(flat, index)
    assert float(eigen) < 1e-4 and float(alignment) < 1e-3                  # on the plane (only the tangent gap term), normals agree
    rough = _planar(400)
    with torch.no_grad():
        rough.means[:, 2] = torch.randn(400) * .05
    eigen_rough, _ = pca_losses(rough, index)
    assert float(eigen_rough) > 100 * float(eigen)
    eigen_rough.backward()
    assert rough.means.grad[:, 2].abs().sum() > 0                           # it moves centres back toward the plane


def test_the_appearance_gain_starts_at_one():
    from recon.depth.gaussian_refine import Appearance
    gain = Appearance(3)(torch.rand(3, 64, 96), 1)
    assert gain.shape == (3, 64, 96) and torch.allclose(gain, torch.ones_like(gain))


def test_snapshots_are_evenly_spaced_after_growth_and_end_on_the_final_step():
    from recon.depth.gaussian_refine import snapshot_schedule
    assert snapshot_schedule(0, 1500, 10000) == set()
    assert snapshot_schedule(5, 1500, 10000) == {3200, 4900, 6600, 8300, 10000}
    assert snapshot_schedule(2, 0, 10) == {5, 10}


def test_fused_ssim_matches_the_reference_ssim():
    import pytest
    torch = pytest.importorskip('torch')
    pytest.importorskip('fused_ssim')
    if not torch.cuda.is_available():
        pytest.skip('no GPU')
    import recon.depth.gaussian_refine as g
    a = torch.rand(3, 64, 80, device='cuda')
    b = (a + .05 * torch.randn_like(a)).clamp(0, 1)
    g.FUSED_SSIM = False
    reference = float(g.ssim(a, b))
    g.FUSED_SSIM = True
    try:
        assert abs(float(g.ssim(a, b)) - reference) < 1e-5
    finally:
        g.FUSED_SSIM = False


def test_dump_targets_writes_the_weighted_median_and_the_best_supported_candidate(tmp_path):
    import json
    import torch
    from types import SimpleNamespace
    from recon.depth.gaussian_refine import Priors, dump_targets
    pri = Priors.__new__(Priors)
    pri.names = ['a', 'b', 'c']
    pri.depth = torch.tensor([10., 11., 12.]).view(3, 1, 1, 1).expand(3, 1, 2, 2).clone().half()
    pri.depth[2, 0, 0, 0] = 0                                               # c has no depth at one pixel
    pri.static = torch.tensor([.2, .7, .9]).view(3, 1, 1, 1).expand(3, 1, 2, 2).clone().half()
    report = dump_targets(pri, SimpleNamespace(numbers=[5]), tmp_path, None, .005)
    mean, best = (np.load(tmp_path / r / '00000005_grounded.npy') for r in ('mean', 'best'))
    assert np.allclose(mean[1, 1], 11) and np.allclose(mean[0, 0], 11)      # weighted median: b (0.7 of 1.8 / 0.9)
    assert np.allclose(best[1, 1], 12) and np.allclose(best[0, 0], 11)      # highest static; b where c has none
    assert np.isclose(sum(report['best_win_share']), 1) and json.loads((tmp_path / 'targets.json').read_text())['names'] == ['a', 'b', 'c']
