import numpy as np

from recon.evaluation.diagnostics.depth_pixels import footprint_errors, summary


def test_footprint_errors_are_in_pixels_at_the_reference_distance():
    reference = np.array([[2., 4.], [0., 4.]])
    depth = np.array([[2.01, 3.98], [1., 0.]])
    keep = np.ones_like(reference, bool)
    # f = 400: one pixel covers z / 400, so 0.01 at z = 2 is 2 px and 0.02 at z = 4 is 2 px; no-depth pixels drop.
    assert np.allclose(footprint_errors(depth, reference, 400., keep), [2., 2.])
    assert np.allclose(footprint_errors(depth, reference, 400., keep & np.array([[True, False], [True, True]])), [2.])


def test_summary_shares():
    s = summary(np.array([.25, .75, 1.5, 3.]))
    assert s['within_0.5'] == 25 and s['within_1'] == 50 and s['within_2'] == 75


def test_breakdown_puts_gross_errors_in_the_bin_they_come_from():
    from recon.evaluation.diagnostics.depth_pixels import breakdown
    factor = np.arange(400, dtype=float)
    errors = np.where(factor >= 300, 5., .5)                      # only the top quartile is gross
    bins = breakdown(errors, {'f': factor})['f']
    assert [b['gross_share_pct'] for b in bins] == [0, 0, 0, 100]
    assert bins[3]['median_px'] == 5 and bins[0]['median_px'] == .5


def test_factors_mark_silhouette_edges_and_centre():
    import cv2
    from recon.evaluation.diagnostics.depth_pixels import factors
    reference = np.zeros((40, 40), np.float32)
    reference[10:30, 10:30] = 2.
    image = np.zeros((40, 40, 3), np.uint8)
    K = np.array([[50., 0, 20], [0, 50., 20], [0, 0, 1]])
    f = factors(image, reference, np.ones_like(reference), K)
    assert f['edge_px'][20, 20] > f['edge_px'][11, 20] and f['edge_px'][5, 5] == 0
    assert f['radius'][20, 20] == 0 and np.isclose(f['angle_deg'][20, 20], 0)
