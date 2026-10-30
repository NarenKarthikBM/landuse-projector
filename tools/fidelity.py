"""Fidelity of the package against reference black-box runs: writes fidelity.md with PASS, FAIL, INFO or NA.

Usage: ``python -m tools.fidelity <runs dir> [--out fidelity.md] [--work DIR] [--baseline REPORT.md]``.

``<runs dir>`` holds one folder per reference run (``manifest.yaml``, ``outputs/``, ``Parameterfile/``).
Manifest input paths are relative to the parent of ``<runs dir>``. The checks follow the oracle of
each section of dev/plus-behaviour.md. ``--baseline`` adds a table of every PASS row of an earlier
report with its status now.
"""
from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from landuse_projector.allocate.cars import CARSParams, run_cars
from landuse_projector.evaluate.fom import fom
from landuse_projector.evaluate.kappa import kappa_arrays
from landuse_projector.evaluate.landscape import landscape_metrics
from landuse_projector.evaluate.transitions import transition_counts
from landuse_projector.io.cars_tmp import read_cars_tmp
from landuse_projector.io.raster import read_raster
from landuse_projector.potential.drivers import list_drivers
from landuse_projector.potential.leas import LEASParams, run_leas
from landuse_projector.prep.convert import convert_to_uchar
from landuse_projector.prep.expansion import land_expansion

LEAS_GROUPS = ["B-LEAS-BASE", "B-LEAS-REP-01", "B-LEAS-REP-02", "B-LEAS-LULCMODE", "B-LEAS-THREADS",
               "B-LEAS-HP", "B-LEAS-UPDATE"]
LEAS_REPEATS = ["B-LEAS-BASE", "B-LEAS-REP-01", "B-LEAS-REP-02"]
CARS_GROUPS = ["B-CARS-REP", "B-CARS-THREADS", "B-CARS-ZONE-W0P5", "B-CARS-ZONE-W2P0", "B-CARS-DELTA-0P1",
               "B-CARS-DELTA-0P9", "B-CARS-MU-0P01", "B-CARS-MU-1P0", "B-CARS-SEEDS-0P01",
               "B-CARS-SEEDS-0P1", "B-CARS-NBHD-5", "B-CARS-NBHD-7", "B-CARS-NBHD-4"]
MIN_GATED = 10      # spec 10: groups with fewer runs on either side are descriptive only
AUC_TOL = 0.02
SECTIONS = ["convert", "expansion", "leas", "cars", "kappa", "fom"]


@dataclass
class Row:
    group: str
    metric: str
    ref: str
    port: str
    threshold: str
    status: str


def g(x) -> str:
    return format(float(x), ".6g")


def auc(score: np.ndarray, label: np.ndarray) -> float:
    """Area under the ROC curve (ties count half), by mid-ranks."""
    from scipy.stats import rankdata
    label = np.asarray(label, bool)
    npos, nneg = int(label.sum()), int((~label).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[label].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def auc_gate(port_aucs, ref_aucs) -> tuple[float, float, bool]:
    """The LEAS gate: (lo, hi, ok) with ok when the mean rewrite AUC lies in the reference range +- 0.02."""
    lo, hi = min(ref_aucs) - AUC_TOL, max(ref_aucs) + AUC_TOL
    return lo, hi, bool(lo <= float(np.mean(port_aucs)) <= hi)


def rule(port: np.ndarray, ref: np.ndarray) -> tuple[float, float, float, float]:
    """Spec 10 numbers: (gap of means, reference sd with ddof 1, two-sided Mann-Whitney p, ok)."""
    from scipy.stats import mannwhitneyu
    port, ref = np.asarray(port, float), np.asarray(ref, float)
    sd = float(ref.std(ddof=1))
    gap = float(abs(port.mean() - ref.mean()))
    if port.std() == 0 and ref.std() == 0 and gap == 0:
        p = 1.0
    else:
        p = float(mannwhitneyu(port, ref, alternative="two-sided").pvalue)
    return gap, sd, p, float(gap <= 2 * sd and p >= 0.05)


def short_rate_p(port_short: int, port_n: int, ref_short: int, ref_n: int) -> float:
    """Two-sided Fisher exact p for the share of runs that stopped short of demand."""
    from scipy.stats import fisher_exact
    return float(fisher_exact([[port_short, port_n - port_short], [ref_short, ref_n - ref_short]])[1])


class Fidelity:
    def __init__(self, runs: Path, work: Path, seeds: int, log=print):
        self.runs, self.base, self.work = runs, runs.parent, work
        self.seeds = seeds
        self.rows: dict[str, list[Row]] = {s: [] for s in SECTIONS}
        self.log = log
        self.leas_runs: dict[int, list[Path]] = {}   # seed -> port band paths (B-LEAS-BASE settings)

    def manifest(self, run: str) -> dict:
        p = self.runs / run / "manifest.yaml"
        return yaml.safe_load(p.read_text(encoding="utf-8")) if p.is_file() else {}

    def done(self, run: str) -> bool:
        return (self.runs / run / "outputs").is_dir() or (self.runs / run / "Parameterfile").is_dir()

    def add(self, section, *a) -> None:
        self.rows[section].append(Row(*a))

    # spec 2
    def convert(self) -> None:
        run = "B-CONV"
        if not self.done(run):
            self.add("convert", run, "outputs", "run not done", "n/a", "exact", "NA")
            return
        m = self.manifest(run)
        sha = m.get("sha256", {})
        out = self.work / run
        saved = [s for s in m["save"] if s.endswith(".tif")]    # the reference's outputs, in input order
        for src, rel in zip(m["inputs"]["input_lulcs"], saved, strict=True):
            mine = convert_to_uchar(self.base / src, out)
            ref_path = self.runs / run / rel
            r = compare_exact(ref_path, mine)
            twins = [k for k, v in sha.items() if k != rel and v == sha.get(rel)]
            if r.status == "FAIL" and twins:
                r.status = "NA"
                r.threshold += (f"; reference file has the same sha256 as {', '.join(twins)} in the manifest "
                                "(a copy of another output), so it is not this input's conversion")
            self.add("convert", run, rel, r.ref, r.port, r.threshold, r.status)

    # spec 3
    def expansion(self) -> None:
        run = "B-EXP"
        if not self.done(run):
            self.add("expansion", run, "outputs", "run not done", "n/a", "exact", "NA")
            return
        m = self.manifest(run)
        saved = [s for s in m["save"] if s.endswith(".tif")]    # the reference's outputs
        outs = land_expansion([self.base / m["inputs"]["lulc_t1"], self.base / m["inputs"]["lulc_t2"]],
                              self.work / run / "maps" / "expansion.tif")
        for mine, rel in zip(outs, saved, strict=True):
            r = compare_exact(self.runs / run / rel, mine)
            self.add("expansion", run, rel, r.ref, r.port, r.threshold, r.status)

    # spec 6
    def _leas_params(self, m: dict, seed: int) -> LEASParams:
        p = m["parameters"]
        return LEASParams(n_trees=int(p["leas_n_regression_trees"]), mtry=int(p["leas_mtry"]),
                          sample_rate=float(p["leas_sampling_rate"]), threads=int(p["leas_threads"]),
                          high_precision=bool(p["leas_high_precision"]), seed=seed)

    def _leas_port(self, run: str, seed: int) -> tuple[list[Path], np.ndarray]:
        m = self.manifest(run)
        inp = m["inputs"]
        fut = m["parameters"].get("leas_future_variables")
        future = {k: self.base / v for k, v in fut.items()} if isinstance(fut, dict) else None
        d = self.work / run / f"seed_{seed}"
        res = run_leas(self.base / inp["land_expansion_map"], self.base / inp["driving_factor_folder"],
                       d / "maps", self._leas_params(m, seed), future=future)
        return res.band_paths, res.contributions

    def leas(self) -> None:
        base_m = self.manifest("B-LEAS-BASE")
        exp = read_raster(self.base / base_m["inputs"]["land_expansion_map"]).data
        drivers = [p.name for p in list_drivers(self.base / base_m["inputs"]["driving_factor_folder"])]
        k_n = len(list((self.runs / "B-LEAS-BASE" / "outputs").glob("*_band_*.tif")))
        ref_bands = {r: [band(self.runs / r / "outputs" / f"DevPotential_band_{k}.tif")
                          for k in range(1, k_n + 1)] for r in LEAS_REPEATS if self.done(r)}
        ref_auc = {k: [auc(b[k - 1][0][b[k - 1][1]], exp[b[k - 1][1]] == k) for b in ref_bands.values()]
                    for k in range(1, k_n + 1)}
        r_floor = {k: min(pearson(ref_bands["B-LEAS-BASE"][k - 1], ref_bands[r][k - 1])
                          for r in LEAS_REPEATS[1:] if r in ref_bands) for k in range(1, k_n + 1)}
        pooled: dict[int, list[float]] = {k: [] for k in range(1, k_n + 1)}
        for gi, run in enumerate(LEAS_GROUPS):
            if not self.done(run):
                for k in range(1, k_n + 1):
                    self.add("leas", run, f"class {k}: Pearson r / Spearman rho", "missing", "n/a",
                             "info (maintainer ruling, see docs/validation.md)", "NA")
                    self.add("leas", run, f"class {k}: AUC vs expansion", "missing", "n/a",
                             f"mean AUC in reference range +- {AUC_TOL}", "NA")
                continue
            if run not in LEAS_REPEATS:
                raise NotImplementedError(f"{run}: reference outputs present but this check is not written yet")
            seeds = range(1000 * gi, 1000 * gi + self.seeds)
            self.log(f"leas {run}: {len(seeds)} seeds")
            ports, contrib = [], []
            for s in seeds:
                paths, c = self._leas_port(run, s)
                ports.append([band(p) for p in paths])
                contrib.append(c)
                if run == "B-LEAS-BASE":
                    self.leas_runs[s] = paths
            prefix = "" if run == "B-LEAS-BASE" else f"{run}: "
            grp = "B-LEAS-REP" if run.startswith("B-LEAS-REP") else run
            for k in range(1, k_n + 1):
                ref_b = ref_bands["B-LEAS-BASE"][k - 1]
                rs = [pearson(ref_b, p[k - 1]) for p in ports]
                rhos = [spearman(ref_b, p[k - 1]) for p in ports]
                aucs = [auc(p[k - 1][0][p[k - 1][1]], exp[p[k - 1][1]] == k) for p in ports]
                pooled[k] += aucs
                rm = float(np.mean(rs))
                self.add("leas", grp, f"{prefix}class {k}: Pearson r / Spearman rho",
                         f"reference r min {g(r_floor[k])} (n={len(ref_bands) - 1})",
                         f"mean over {len(ports)} seeds r={g(rm)} rho={g(np.mean(rhos))}; "
                         f"{'meets' if rm >= r_floor[k] else 'below'} floor",
                         "info (maintainer ruling, see docs/validation.md; r >= lowest reference-vs-reference r shown)", "INFO")
                lo, hi, _ = auc_gate(aucs, ref_auc[k])
                self.add("leas", grp, f"{prefix}class {k}: AUC vs expansion",
                         f"reference AUC [{g(min(ref_auc[k]))}, {g(max(ref_auc[k]))}]",
                         f"mean {g(np.mean(aucs))} over {len(aucs)} seeds (sd {g(np.std(aucs, ddof=1))})",
                         f"info (maintainer ruling, see docs/validation.md; gated on the pooled row); range +- {AUC_TOL} = [{g(lo)}, {g(hi)}]",
                         "INFO")
            pc = ref_contrib(self.runs / run / "Parameterfile", k_n)
            mean_c = np.mean(contrib, axis=0)
            for k in range(1, k_n + 1):
                top_ref = [pc[1][i] for i in np.argsort(-pc[0][k - 1], kind="stable")[:5]]
                top_port = [drivers[i] for i in np.argsort(-mean_c[k - 1], kind="stable")[:5]]
                self.add("leas", grp, f"{prefix}class {k}: top-5 drivers", ", ".join(top_ref),
                         f"{', '.join(top_port)} (overlap {len(set(top_ref) & set(top_port))}/5; "
                         "rewrite mean over seeds)", "info", "INFO")
            if run != "B-LEAS-BASE":
                for k in range(1, k_n + 1):
                    self.add("leas", grp, f"{run} vs B-LEAS-BASE: class {k} Pearson r",
                             g(pearson(ref_bands["B-LEAS-BASE"][k - 1], ref_bands[run][k - 1])),
                             "n/a", "info", "INFO")
        if not pooled[1]:
            return
        for k in range(1, k_n + 1):
            lo, hi, ok = auc_gate(pooled[k], ref_auc[k])
            a = np.asarray(pooled[k])
            self.add("leas", "B-LEAS-POOLED", f"class {k}: AUC vs expansion, all rewrite seeds pooled",
                     f"reference AUC [{g(min(ref_auc[k]))}, {g(max(ref_auc[k]))}] (n={len(ref_auc[k])})",
                     f"mean {g(a.mean())} over {a.size} seeds (SE {g(a.std(ddof=1) / np.sqrt(a.size))})",
                     f"mean AUC in reference range +- {AUC_TOL} = [{g(lo)}, {g(hi)}]", "PASS" if ok else "FAIL")

    # spec 10
    def _cars_metrics(self, sim, start, truth, nodata, area, n):
        out = {"FoM": fom_arrays_safe(start, truth, sim, nodata, n),
               "Kappa (census)": kappa_arrays(sim, truth, nodata, n).kappa}
        tc = transition_counts(start, sim, n)
        for i in range(n):
            for j in range(n):
                out[f"transition {i + 1}->{j + 1}"] = int(tc[i, j])
        for k, d in landscape_metrics(sim, range(1, n + 1), area).items():
            for name, v in d.items():
                out[f"class {k} {name}"] = float(v)
        return out

    def cars(self) -> None:
        for grp in CARS_GROUPS:
            names = sorted(p.name for p in self.runs.glob(f"{grp}*")
                           if re.fullmatch(re.escape(grp) + r"(-\d+)?", p.name))
            done = [r for r in names if self.done(r)]
            for r in names:
                if r not in done:
                    self.add("cars", grp, f"{r}: final counts vs demand", "run not done", "n/a", "info", "NA")
            if not done:
                self.add("cars", grp, "FoM, Kappa, transitions, landscape metrics", "0 runs", "n/a",
                         "needs >= 3 runs per side", "NA")
                continue
            if grp != "B-CARS-REP":
                raise NotImplementedError(f"{grp}: reference outputs present but this check is not written yet")
            self._cars_group(grp, done, "reference")
            if self.leas_runs:
                self._cars_group(grp, done, "port")

    def _cars_group(self, grp: str, done: list[str], pots: str) -> None:
        m = self.manifest(done[0])
        inp = m["inputs"]
        params, info = read_cars_tmp(self.runs / done[0] / "Parameterfile" / "CARSparameters.tmp")
        start = read_raster(self.base / inp["land_use_pattern"])
        n = len(inp["development_potential"])
        truth = read_raster(self.base / self.manifest("B-FOM")["inputs"]["ground_truth"]).data
        area = abs(start.grid.transform.a * start.grid.transform.e)
        demand = params.demand[-1]
        ref_m, ref_counts = [], {}
        for r in done:
            sim = read_raster(next((self.runs / r / "outputs").glob("*.tif"))).data
            ref_m.append(self._cars_metrics(sim, start.data, truth, start.nodata, area, n))
            ref_counts[r] = [int((sim == k).sum()) for k in range(1, n + 1)]
        label = grp if pots == "reference" else f"{grp} (rewrite potentials)"
        seeds = sorted(self.leas_runs) if pots == "port" else list(range(self.seeds))
        self.log(f"cars {label}: {len(seeds)} seeds")
        port_m, port_met = [], []
        for s in seeds:
            bands = (self.leas_runs[s] if pots == "port"
                     else [self.base / p for p in inp["development_potential"]])
            d = self.work / f"{grp}-{pots}" / f"seed_{s}"
            p = CARSParams(**{**params.__dict__, "seed": s})
            res = run_cars(start_path=self.base / inp["land_use_pattern"], potential_paths=bands,
                           out_dir=d / "maps", params=p,
                           constraint_path=self.base / inp["conversion_constraint"])
            sim = read_raster(res.stages[-1].path).data
            port_met.append([int((sim == k).sum()) for k in range(1, n + 1)] == list(demand))
            port_m.append(self._cars_metrics(sim, start.data, truth, start.nodata, area, n))
        dem = dict(zip(range(1, n + 1), demand, strict=True))
        for r, c in ref_counts.items():
            self.add("cars", label, f"{r}: final counts vs demand", str(dict(zip(range(1, n + 1), c, strict=True))),
                     f"{sum(port_met)} of {len(seeds)} rewrite runs end on demand {dem}", "info", "INFO")
        gated = min(len(seeds), len(done)) >= MIN_GATED
        # Ruling: metrics compare runs that met demand; the share that stopped short is tested apart.
        ref_met = [c == list(demand) for c in ref_counts.values()]
        short = [len(port_met) - sum(port_met), len(ref_met) - sum(ref_met)]
        p_short = short_rate_p(short[0], len(port_met), short[1], len(ref_met))
        self.add("cars", label, "runs that stopped short of demand",
                 f"{short[1]} of {len(ref_met)}", f"{short[0]} of {len(port_met)} Fisher p={g(p_short)}",
                 "Fisher exact p >= 0.05", ("PASS" if p_short >= 0.05 else "FAIL") if gated else "INFO")
        port_m = [x for x, ok in zip(port_m, port_met, strict=True) if ok]
        ref_m = [x for x, ok in zip(ref_m, ref_met, strict=True) if ok]
        if min(len(port_m), len(ref_m)) < 2:
            self.add("cars", label, "metrics", "too few runs met demand", "n/a", "needs >= 2 per side", "NA")
            return
        outside = 0
        for key in ref_m[0]:
            a = np.array([x[key] for x in port_m], float)
            b = np.array([x[key] for x in ref_m], float)
            gap, sd, pv, ok = rule(a, b)
            outside += not ok
            status = ("PASS" if ok else "FAIL") if gated else "INFO"
            note = "" if gated else f" (descriptive: < {MIN_GATED} runs)"
            self.add("cars", label, key, f"mean={g(b.mean())} sd={g(sd)} (n={len(b)})",
                     f"mean={g(a.mean())} /dmean/={g(gap)} 2sd_ref={g(2 * sd)} p={g(pv)} (n={len(a)})",
                     f"/dmean/ <= 2 sd_ref and MWU p >= 0.05{note}", status)
        self.add("cars", label, f"summary: {outside} of {len(ref_m[0])} metrics outside the rule "
                 f"(about {g(0.04 * len(ref_m[0]))} expected by chance with no real difference)",
                 f"{len(ref_m[0])} metrics", f"{outside} outside", "info", "INFO")

    # Kappa and FoM (kept evaluate code)
    def kappa(self) -> None:
        for run in ("B-KAPPA", "B-KAPPA-FULL"):
            if not self.done(run):
                self.add("kappa", run, "Kappa and OA from the reference's own matrix", "run not done", "n/a",
                         "equal to 1e-6", "NA")
                continue
            m = self.manifest(run)
            mat, k_ref, oa_ref = read_kappa_csv(self.runs / run / "Parameterfile" / "Kappa.csv")
            n = mat.shape[0]
            sim_i, truth_i = np.nonzero(np.ones_like(mat, bool))
            reps = mat.ravel()
            res = kappa_arrays(np.repeat(sim_i + 1, reps), np.repeat(truth_i + 1, reps), None, n)
            ok = abs(res.kappa - k_ref) <= 1e-6 and abs(res.oa - oa_ref) <= 1e-6
            self.add("kappa", run, "Kappa and OA from the reference's own matrix", f"kappa={g(k_ref)} oa={g(oa_ref)}",
                     f"kappa={g(res.kappa)} oa={g(res.oa)}", "equal to 1e-6", "PASS" if ok else "FAIL")
            sim = read_raster(self.base / m["inputs"]["simulation_result"])
            truth = read_raster(self.base / m["inputs"]["ground_truth"])
            census = kappa_arrays(sim.data, truth.data, sim.nodata, n)
            pc = census.matrix / census.matrix.sum()
            pp = mat / mat.sum()
            i, j = np.unravel_index(np.argmax(np.abs(pc - pp)), pc.shape)
            self.add("kappa", run, "census matrix on the reference's own simulation vs its sample",
                     f"sampled total={int(mat.sum())}",
                     f"census total={int(census.matrix.sum())}; max /proportion diff/={g(abs(pc - pp)[i, j])} "
                     f"(sim class {i + 1}, truth class {j + 1})", "info (reference samples)", "INFO")

    def fom(self) -> None:
        run = "B-FOM"
        if not self.done(run):
            self.add("fom", run, "fom_arrays on the reference's own maps vs FoM.csv", "run not done", "n/a",
                     "A-D identical; FoM, PA, UA 1e-6", "NA")
            return
        inp = self.manifest(run)["inputs"]
        ref = read_fom_csv(self.runs / run / "Parameterfile" / "FoM.csv")
        res = fom(self.base / inp["initial_map"], self.base / inp["ground_truth"],
                  self.base / inp["simulation_result"])
        mine = {"A": res.a, "B": res.b, "C": res.c, "D": res.d, "FoM": res.fom, "PA": res.producers,
                "UA": res.users}
        ok = all(mine[k] == ref[k] for k in "ABCD") and all(abs(mine[k] - ref[k]) <= 1e-6
                                                             for k in ("FoM", "PA", "UA"))
        fmt = " ".join(f"{k}={g(mine[k]) if k in ('FoM', 'PA', 'UA') else mine[k]}" for k in mine)
        pfmt = " ".join(f"{k}={g(ref[k]) if k in ('FoM', 'PA', 'UA') else int(ref[k])}" for k in mine)
        self.add("fom", run, "fom_arrays on the reference's own maps vs FoM.csv", pfmt, fmt,
                 "A-D identical; FoM, PA, UA 1e-6", "PASS" if ok else "FAIL")


def fom_arrays_safe(start, truth, sim, nodata, n) -> float:
    from landuse_projector.evaluate.fom import fom_arrays
    return fom_arrays(start, truth, sim, nodata, n).fom


def compare_exact(ref_path: Path, mine: Path) -> Row:
    thr = "cells, dtype, nodata, shape identical"
    if not ref_path.is_file():
        return Row("", "", "missing", str(mine.name), thr, "NA")
    a, b = read_raster(ref_path, all_bands=True), read_raster(mine, all_bands=True)
    desc = f"{a.dtype} nodata={a.nodata} shape={a.data.shape[-2:]}"
    same_meta = a.dtype == b.dtype and a.nodata == b.nodata and a.data.shape == b.data.shape
    diff = int(np.count_nonzero(a.data != b.data)) if a.data.shape == b.data.shape else -1
    port = f"{b.dtype} nodata={b.nodata} shape={b.data.shape[-2:]}; {diff} cells differ"
    return Row("", "", desc, port, thr, "PASS" if same_meta and diff == 0 else "FAIL")


def band(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(potential, valid) of a band: bytes read as (v - 1) / 254 with 0 nodata, floats as stored."""
    r = read_raster(path)
    if r.dtype == "uint8":
        return (r.data.astype(np.float64) - 1) / 254, r.data > 0
    v = np.isfinite(r.data) & (r.data != r.nodata if r.nodata is not None else True)
    return r.data.astype(np.float64), v


def pearson(a, b) -> float:
    both = a[1] & b[1]
    return float(np.corrcoef(a[0][both], b[0][both])[0, 1])


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    both = a[1] & b[1]
    return float(spearmanr(a[0][both], b[0][both]).statistic)


def ref_contrib(folder: Path, k_n: int) -> tuple[np.ndarray, list[str]]:
    """Contribution per class (K, J) and the driver names from the reference's Contribution<k>.csv files."""
    rows, names = [], []
    for k in range(k_n):
        text = (folder / f"Contribution{k}.csv").read_text(encoding="utf-8", errors="replace")
        for line in text.splitlines():
            head, _, rest = line.partition(",")
            vals = [v.strip() for v in rest.split(",") if v.strip()]
            if head.strip() == "Factors":
                names = vals
            elif head.strip() == "Contribution:":
                rows.append([float(v) for v in vals])
    return np.array(rows), names


def read_kappa_csv(path: Path) -> tuple[np.ndarray, float, float]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    mat, kap, oa, sec = [], None, None, ""
    for line in lines:
        line = line.strip()
        if line.startswith("["):
            sec = line
            continue
        f = line.split(",")
        if sec == "[Confusion Matrix]" and f[0].startswith("type"):
            mat.append([int(float(x)) for x in f[1:-1]])
        elif f[0] == "Kappa":
            kap = float(f[1])
        elif f[0] == "Overall":
            oa = float(f[1])
    return np.array(mat, dtype=np.int64), kap, oa


def read_fom_csv(path: Path) -> dict[str, float]:
    out = {}
    keys = {"A=": "A", "B=": "B", "C=": "C", "D=": "D", "FoM=": "FoM", "Producer's Accuracy=": "PA",
            "User's Accuracy=": "UA"}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        head, _, rest = line.partition(",")
        if head.strip() in keys and rest.strip():
            out[keys[head.strip()]] = float(rest)
    return out


def parse_report(path: Path) -> list[Row]:
    """Rows of a report in this format (header and separator lines skipped)."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or line.startswith("| group |"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
        if len(cells) == 6:
            rows.append(Row(*cells))
    return rows


def write_md(f: Fidelity, path: Path, baseline: Path | None, seconds: float) -> None:
    out = ["# Fidelity of the package against the reference", "",
           f"Reference runs: `{f.runs}`. Rewrite work folder: `{f.work}`. Wall time {seconds:.0f} s.", "",
           "How rows are judged:",
           "- convert, expansion: exact (every cell, dtype, nodata, shape). A reference file whose manifest sha256 "
           "equals another output's is a copy of that output; its row is NA when the rewrite differs.",
           "- leas: per class, the mean rewrite AUC over all rewrite seeds pooled (B-LEAS-POOLED, "
           f"{f.seeds} seeds per reference repeat) must lie within the AUC range of the reference repeats +- "
           f"{AUC_TOL} (maintainer ruling, see docs/validation.md); the per-repeat AUC rows are information. Pearson r against B-LEAS-BASE is information "
           "only (maintainer ruling, see docs/validation.md); the row says whether the mean meets the lowest reference-vs-reference r. Each "
           "reference group gets its own block of seeds (1000 x group index onward). Top-5 drivers: information.",
           "- cars: spec 10 rule per metric (gap of means <= 2 reference sd, ddof 1, and Mann-Whitney p >= "
           "0.05), on the runs that met demand; the share of runs that stopped short of demand is tested "
           "apart (Fisher exact p >= 0.05). Groups with fewer than {MIN_GATED} runs on either side are descriptive (INFO), as "
           "the maintainer ruled, see docs/validation.md. Settings come from each reference run's CARSparameters.tmp. The first table uses "
           "the reference's B-LEAS-BASE potentials (decoupled); the second uses the rewrite's own LEAS runs.",
           "- kappa, fom: the kept evaluate code on the reference's own matrix and maps, to 1e-6 or exact.",
           "- NA: no reference output to compare with.", ""]
    counts = {}
    for sec in SECTIONS:
        out += [f"## {sec}", "", "| group | metric | reference | rewrite | threshold | status |",
                "|---|---|---|---|---|---|"]
        for r in f.rows[sec]:
            out.append(f"| {r.group} | {r.metric} | {r.ref} | {r.port} | {r.threshold} | {r.status} |")
            counts[r.status] = counts.get(r.status, 0) + 1
        out.append("")
    out.append("Summary: " + ", ".join(f"{s} {counts.get(s, 0)}" for s in ("PASS", "FAIL", "INFO", "NA")))
    if baseline is not None:
        now = {(r.group, r.metric): r for sec in SECTIONS for r in f.rows[sec]}
        out += ["", "## Baseline", "", f"Every PASS row of `{baseline}` and its status now.", "",
                "| group | metric | then | now |", "|---|---|---|---|"]
        for r in parse_report(baseline):
            if r.status == "PASS":
                cur = now.get((r.group, r.metric))
                out.append(f"| {r.group} | {r.metric} | PASS | {cur.status if cur else 'missing'} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.fidelity", description=__doc__.splitlines()[0])
    ap.add_argument("runs", type=Path, help="Folder of reference runs (one folder per run id).")
    ap.add_argument("--out", type=Path, default=Path("fidelity.md"))
    ap.add_argument("--work", type=Path, default=Path("fidelity-work"), help="Folder for the rewrite's runs.")
    ap.add_argument("--seeds", type=int, default=40, help="Rewrite seeds per LEAS and CARS group.")
    ap.add_argument("--baseline", type=Path, default=None, help="Earlier REPORT.md to list PASS rows of.")
    a = ap.parse_args(argv)
    t0 = time.time()
    f = Fidelity(a.runs.resolve(), a.work.resolve(), a.seeds)
    for step in (f.convert, f.expansion, f.leas, f.cars, f.kappa, f.fom):
        step()
    write_md(f, a.out, a.baseline, time.time() - t0)
    fails = sum(r.status == "FAIL" for s in SECTIONS for r in f.rows[s])
    print(f"{a.out}: {fails} FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
