import numpy as np
import pytest

from landuse_projector.demand import auto_stages, from_file, from_map, from_table, staged_rows


def test_from_map_counts(make_tif):
    p = make_tif("m.tif", np.array([[1, 2, 2], [3, 0, 1]], np.uint8), nodata=0)
    assert from_map(p, 3) == [2, 2, 1]


def test_from_map_rejects_unknown_code(make_tif):
    p = make_tif("m.tif", np.array([[1, 7]], np.uint8), nodata=0)
    with pytest.raises(ValueError, match=r"m\.tif.*7"):
        from_map(p, 3)


def test_from_map_without_nodata_rejects_zero(make_tif):
    p = make_tif("m.tif", np.array([[1, 0]], np.uint8))
    with pytest.raises(ValueError, match="0"):
        from_map(p, 3)


def test_from_table_requires_every_class():
    assert from_table({1: 5, 2: 0, 3: 9}, 3) == [5, 0, 9]
    with pytest.raises(ValueError, match="2"):
        from_table({1: 5, 3: 9}, 3)


def test_from_table_rejects_extra_key_and_bad_values():
    with pytest.raises(ValueError, match="4"):
        from_table({1: 1, 2: 1, 4: 1}, 2)
    with pytest.raises(ValueError, match="class 1"):
        from_table({1: -1, 2: 1}, 2)
    with pytest.raises(ValueError, match="class 2"):
        from_table({1: 1, 2: 1.5}, 2)


def test_from_file_tif_csv_yaml(make_tif, tmp_path):
    tif = make_tif("m.tif", np.array([[1, 2, 2], [3, 0, 1]], np.uint8), nodata=0)
    assert from_file(tif, 3) == [2, 2, 1]
    csv_ = tmp_path / "d.csv"
    csv_.write_text("class,count\n1,5\n2,0\n3,9\n")
    assert from_file(csv_, 3) == [5, 0, 9]
    yml = tmp_path / "d.yml"
    yml.write_text("{1: 5, 2: 0, 3: 9}\n")
    assert from_file(yml, 3) == [5, 0, 9]


def test_from_file_rejects_bad_csv_header_and_suffix(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("klass,count\n1,5\n")
    with pytest.raises(ValueError, match=r"bad\.csv.*class"):
        from_file(bad, 1)
    no_count = tmp_path / "nocount.csv"
    no_count.write_text("class,cells\n1,5\n")
    with pytest.raises(ValueError, match=r"nocount\.csv.*count"):
        from_file(no_count, 1)
    with pytest.raises(ValueError, match=r"\.txt"):
        from_file(tmp_path / "d.txt", 1)
    lst = tmp_path / "l.yaml"
    lst.write_text("[1, 2]\n")
    with pytest.raises(ValueError, match="mapping"):
        from_file(lst, 2)


# ---------------------------------------------------------------- staged demand

def test_staged_rows_two_stage_example():
    # Classes 2 to 4 reach target first; class 1 takes the rest; class 5 is held.
    start = [431022, 139358, 32949, 13997, 22674]
    target = [428930, 134597, 33912, 13877, 28684]
    rows = staged_rows(start, target, [{"reach": [2, 3, 4], "buffer": 1}])
    assert rows == [[434940, 134597, 33912, 13877, 22674], target]


def test_staged_rows_without_stages_is_one_row():
    assert staged_rows([5, 5], [3, 7], None) == [[3, 7]]
    assert staged_rows([5, 5], [3, 7], []) == [[3, 7]]


def test_staged_rows_reached_classes_stay_reached():
    start, target = [10, 10, 10, 10], [4, 12, 8, 16]
    rows = staged_rows(start, target, [{"reach": [1], "buffer": 2}, {"reach": [3], "buffer": 2}])
    assert rows == [[4, 16, 10, 10], [4, 18, 8, 10], target]
    assert all(sum(r) == sum(start) for r in rows)


@pytest.mark.parametrize("stage, match", [
    ({"reach": [1], "buffer": 1}, "buffer"),
    ({"reach": [9], "buffer": 2}, "9"),
    ({"reach": [1], "buffer": 9}, "9"),
    ({"reach": [], "buffer": 2}, "reach"),
])
def test_staged_rows_rejects_bad_stage(stage, match):
    with pytest.raises(ValueError, match=match):
        staged_rows([10, 10, 10], [5, 15, 10], [stage])


def test_staged_rows_rejects_negative_buffer():
    # class 1 must grow by 9 in stage 1, but buffer class 2 holds only 5 cells
    with pytest.raises(ValueError, match="negative"):
        staged_rows([1, 5, 10], [10, 0, 6], [{"reach": [1], "buffer": 2}])


# ---------------------------------------------------------------- automatic stage plan

def _calib(n, flows):
    """Calibration transition counts: ``flows`` = {(from, to): cells}, persistence 1000 per class."""
    t = np.eye(n, dtype=np.int64) * 1000
    for (a, b), v in flows.items():
        t[a - 1, b - 1] = v
    return t


def test_auto_stages_bhopal_glc_holdout_two_stages():
    # 2010 -> 2020 on GLC: built-up +4520 comes 90 % from cropland in calibration,
    # but cropland is flat (+133) and forest shrinks (-4767) -> forest -> cropland first.
    start = [435493, 138786, 32389, 13611, 19721]
    target = [435626, 134019, 32330, 13784, 24241]
    calib = _calib(5, {(1, 5): 4500, (2, 5): 100, (3, 5): 400, (2, 1): 8000})
    stages, why = auto_stages(start, target, calib, [[1] * 5] * 5)
    assert stages == [{"reach": [2, 3, 4], "buffer": 1}]
    assert "5" in why and "1" in why


def test_auto_stages_one_stage_when_source_shrinks_enough():
    # 2005 -> 2010 on GLC: cropland shrinks (-2696) and can supply built-up's +2102 -> one stage.
    start = [438189, 137516, 32958, 13718, 17619]
    target = [435493, 138786, 32389, 13611, 19721]
    calib = _calib(5, {(1, 5): 3200, (3, 5): 200})
    stages, why = auto_stages(start, target, calib, [[1] * 5] * 5)
    assert stages == [] and why


def test_auto_stages_skips_when_matrix_blocks_route():
    start = [100, 100, 100]
    target = [100, 50, 150]
    calib = _calib(3, {(1, 3): 40})          # class 3 grows from class 1, which is flat
    tm = [[1, 1, 1], [0, 1, 1], [1, 1, 1]]   # but 2 -> 1 is not allowed, so 1 cannot be refilled
    stages, why = auto_stages(start, target, calib, tm)
    assert stages == [] and "matrix" in why


def test_auto_stages_rows_are_valid():
    start = [435493, 138786, 32389, 13611, 19721]
    target = [435626, 134019, 32330, 13784, 24241]
    calib = _calib(5, {(1, 5): 4500, (2, 1): 8000})
    stages, _ = auto_stages(start, target, calib, [[1] * 5] * 5)
    rows = staged_rows(start, target, stages)
    assert all(sum(r) == sum(start) for r in rows) and rows[0][4] == start[4]
