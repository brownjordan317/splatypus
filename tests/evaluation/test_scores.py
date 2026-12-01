from pathlib import Path

from recon.evaluation.scores import describe


def test_dtu_and_tnt_metrics_are_recognised():
    dtu = describe(
        Path('real/dtu_dev/scan24/recipe_full/metrics/object_dtu.json'), {'chamfer_mm': 0.642, 'accuracy_mm': 0.6}
    )
    assert dtu['benchmark'] == 'DTU' and dtu['scene'] == 'scan24' and dtu['run'] == 'real/dtu_dev/scan24/recipe_full'
    tnt = describe(
        Path('tnt_diag/LSF/Truck_recipe_full/metrics/tnt.json'), {'fscore': 52.1, 'precision': 50.0, 'recall': 54.0}
    )
    assert tnt['benchmark'] == 'TanksAndTemples' and tnt['scene'] == 'Truck' and tnt['fscore'] == 52.1
    assert describe(Path('x/metrics/pose_auc.json'), {'auc': 1}) is None
