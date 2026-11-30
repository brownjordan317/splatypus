import json

import cv2
import numpy as np

from recon.depth.import_depth import main, read_depth

W, H, F = 64, 48, 50.0


def true_depth():
    x = np.arange(W)[None, :].repeat(H, 0).astype(np.float32)
    return 2.0 + 0.01 * x  # a plane tilted along x, 2-2.63 map units away


def write_run(tmp_path, frames=(0, 1)):
    """A run with one pinhole camera at the origin per frame, looking down +z at the plane, and sparse points on it."""
    seq, model = tmp_path / 'prepared', tmp_path / 'sparse_txt'
    (seq / 'frames').mkdir(parents=True)
    model.mkdir()
    (model / 'cameras.txt').write_text(f'1 PINHOLE {W} {H} {F} {F} {W / 2} {H / 2}\n')
    z = true_depth()
    rng = np.random.default_rng(0)
    u, v = rng.integers(2, W - 2, 120), rng.integers(2, H - 2, 120)
    points, obs = [], []
    for i, (x, y) in enumerate(zip(u, v)):
        d = z[y, x]
        points.append(f'{i} {(x + 0.5 - W / 2) / F * d} {(y + 0.5 - H / 2) / F * d} {d} 0 0 0 0.1')
        obs.append(f'{x + 0.5} {y + 0.5} {i}')
    (model / 'points3D.txt').write_text('\n'.join(points) + '\n')
    (model / 'images.txt').write_text(
        ''.join(f'{k + 1} 1 0 0 0 0 0 0 1 {n:08d}.png\n{" ".join(obs)}\n' for k, n in enumerate(frames))
    )
    for n in frames:
        cv2.imwrite(str(seq / 'frames' / f'{n:08d}.png'), np.zeros((H, W, 3), np.uint8))
    return seq, model


def test_any_scale_and_resolution_is_grounded_to_the_sparse_points(tmp_path):
    seq, model = write_run(tmp_path)
    mine = tmp_path / 'mine'
    mine.mkdir()
    np.save(mine / '00000000.npy', cv2.resize(0.5 * true_depth() + 0.3, (W * 2, H * 2), interpolation=cv2.INTER_LINEAR))
    summary = main([str(seq), str(mine), '--model', str(model), '--output-dir', str(tmp_path / 'out')])
    grounded = np.load(tmp_path / 'out' / '00000000_grounded.npy')
    assert grounded.shape == (H, W)
    assert np.median(np.abs(grounded - true_depth()) / true_depth()) < 0.01
    assert summary['kept'] == 1
    assert [r['reason'] for r in summary['per_frame'] if r['rejected']] == ['no depth file']  # frame 1 had none
    assert json.loads((tmp_path / 'out' / 'candidate.json').read_text())['model'] == 'mine'


def test_disparity_is_grounded_in_inverse_depth(tmp_path):
    seq, model = write_run(tmp_path, frames=(0,))
    mine = tmp_path / 'disp'
    mine.mkdir()
    cv2.imwrite(str(mine / '00000000.png'), np.round(10000.0 / true_depth()).astype(np.uint16))  # 16-bit disparity
    main([str(seq), str(mine), '--model', str(model), '--output-dir', str(tmp_path / 'out'), '--space', 'inverse'])
    grounded = np.load(tmp_path / 'out' / '00000000_grounded.npy')
    assert np.median(np.abs(grounded - true_depth()) / true_depth()) < 0.01


def test_a_depth_unrelated_to_the_points_is_left_out(tmp_path):
    seq, model = write_run(tmp_path, frames=(0,))
    mine = tmp_path / 'noise'
    mine.mkdir()
    np.save(mine / '00000000.npy', np.random.default_rng(1).uniform(1, 5, (H, W)).astype(np.float32))
    summary = main([str(seq), str(mine), '--model', str(model), '--output-dir', str(tmp_path / 'out')])
    assert summary['kept'] == 0 and not (tmp_path / 'out' / '00000000_grounded.npy').exists()


def test_invalid_values_mean_no_depth(tmp_path):
    np.save(tmp_path / 'd.npy', np.array([[1.0, 0.0], [-2.0, np.nan]], np.float32))
    assert read_depth(tmp_path / 'd.npy').tolist() == [[1.0, 0.0], [0.0, 0.0]]
