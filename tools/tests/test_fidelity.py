import numpy as np
from sklearn.metrics import roc_auc_score

from tools.fidelity import Row, auc, parse_report, read_fom_csv, read_kappa_csv, rule, short_rate_p


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    score = rng.integers(0, 5, 400).astype(float)
    label = rng.random(400) < 0.3
    assert abs(auc(score, label) - roc_auc_score(label, score)) < 1e-12


def test_rule_gap_and_identical_constants():
    gap, sd, p, ok = rule(np.full(10, 2.0), np.full(5, 2.0))
    assert (gap, p, ok) == (0.0, 1.0, 1.0)
    gap, sd, p, ok = rule(np.arange(10.0) + 100, np.arange(5.0))
    assert gap > 2 * sd and not ok


def test_read_reference_csvs(tmp_path):
    k = tmp_path / "Kappa.csv"
    k.write_text("[Confusion Matrix]\r\nLand use types,type1,type2,total\r\ntype1,5,1,6\r\n"
                 "type2,2,7,9\r\ntotal,7,8,15.000000\r\n\r\n[Kappa Coefficient]\r\nKappa,0.6\r\n\r\n"
                 "[Overall Accuracy]\r\nOverall,0.8\r\n")
    mat, kap, oa = read_kappa_csv(k)
    assert mat.tolist() == [[5, 1], [2, 7]] and (kap, oa) == (0.6, 0.8)
    f = tmp_path / "FoM.csv"
    f.write_text("A=,3\nB=,1\nC=,0\nD=,2\n[Figure of Merit]=B/(A+B+C+D)\nFoM=,0.166667\n"
                 "[Producer's Accuracy]=B/(A+B+C)\nProducer's Accuracy=, 0.25\n"
                 "[User's Accuracy]=B/(B+C+D)\nUser's Accuracy=,0.333333\n")
    assert read_fom_csv(f) == {"A": 3, "B": 1, "C": 0, "D": 2, "FoM": 0.166667, "PA": 0.25, "UA": 0.333333}


def test_parse_report(tmp_path):
    p = tmp_path / "R.md"
    p.write_text("## x\n\n| group | metric | reference | port | threshold | status |\n|---|---|---|---|---|---|\n"
                 "| B-EXP | out.tif | a | b | exact | PASS |\n")
    assert parse_report(p) == [Row("B-EXP", "out.tif", "a", "b", "exact", "PASS")]


def test_auc_gate_uses_the_mean_and_tolerance():
    from tools.fidelity import auc_gate
    lo, hi, ok = auc_gate([0.60, 0.65], [0.57, 0.60, 0.605])
    assert (round(lo, 6), round(hi, 6)) == (0.55, 0.625) and ok        # mean 0.625 is on the edge
    assert not auc_gate([0.62, 0.64], [0.57, 0.605])[2]                # mean 0.63 > 0.625


def test_short_rate_p():
    assert short_rate_p(2, 40, 0, 10) == 1.0
    assert short_rate_p(0, 40, 8, 10) < 0.05
