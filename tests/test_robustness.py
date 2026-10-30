import numpy as np

from landuse_projector.allocate.cars import CARSParams, run_cars
from landuse_projector.potential.leas import LEASParams, run_leas


def test_non_ascii_paths_run_end_to_end(make_tif, tmp_path):
    root = tmp_path / "données projet"
    h = w = 30
    lulc = np.random.default_rng(1).integers(1, 4, (h, w))
    lulc[0, :3] = [1, 2, 3]
    start = make_tif("données projet/in/carte.tif", lulc.astype(np.uint8), nodata=255)
    rng = np.random.default_rng(42)
    for name, arr in [("d0", np.where(lulc == 3, 80.0, 20.0) + rng.random((h, w)) * 10),
                      ("d1", rng.random((h, w)) * 100)]:
        make_tif(f"données projet/drv/{name}.tif", arr.astype(np.float32), nodata=-9999)

    leas = run_leas(start, root / "drv", root / "sortie é",
                    LEASParams(n_trees=5, mtry=2, sample_rate=0.5, seed=4), class_names={1: "forêt"})
    assert len(leas.band_paths) == 3

    counts = np.bincount(lulc.ravel(), minlength=4)[1:4]
    demand = [[int(counts[0]) - 10, int(counts[1]) + 5, int(counts[2]) + 5]]
    params = CARSParams(neighborhood=3, neighborhood_weights=[1.0] * 3,
                        transition_matrix=[[1] * 3 for _ in range(3)], demand=demand, seed=1)
    res = run_cars(start, leas.band_paths, root / "résultat", params)
    assert res.stages[0].path == root / "résultat" / "simulated_1.tif"
    assert res.stages[0].path.is_file()
