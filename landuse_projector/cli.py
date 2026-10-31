"""``lup``: the command line. Each command parses its arguments, calls one API function and prints."""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Annotated, Literal

import typer
import yaml

import landuse_projector
from landuse_projector import demand as demand_mod
from landuse_projector import outputs
from landuse_projector.allocate.cars import run_cars
from landuse_projector.benchmark import BenchmarkConfig, run_benchmark
from landuse_projector.benchmark_report import write_report
from landuse_projector.config import CARSConfig, ExperimentConfig, LEASConfig
from landuse_projector.evaluate.fom import change_stats, fom
from landuse_projector.evaluate.kappa import kappa
from landuse_projector.outputs import expand_potential_args
from landuse_projector.pipeline import Experiment, RunOutcome
from landuse_projector.potential.drivers import list_drivers
from landuse_projector.potential.leas import LEASParams, run_leas
from landuse_projector.prep.convert import convert_to_uchar
from landuse_projector.prep.expansion import land_expansion
from landuse_projector.prep.persistent import change_counts_files, persistent_change_files
from landuse_projector.rng import make_stream
from landuse_projector.tune.config import TuneConfig
from landuse_projector.tune.report import write_tune_outputs
from landuse_projector.tune.search import clear_tune_outputs, run_tune

app = typer.Typer(help="Land-use change projection", no_args_is_help=True,
                  add_completion=False)
validate_app = typer.Typer(help="Score a simulation against an observed map.", no_args_is_help=True)
app.add_typer(validate_app, name="validate")


def _version(value: bool) -> None:
    if value:
        typer.echo(landuse_projector.__version__)
        raise typer.Exit()


@app.callback()
def _main(version: Annotated[bool, typer.Option("--version", callback=_version, is_eager=True,
                                                help="Show the version and exit.")] = False) -> None:
    pass


def _friendly(fn):
    """Input problems print 'error: ...' and exit 2 instead of a traceback."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except (ValueError, OSError, KeyError) as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(2) from e
    return wrapper


@app.command()
@_friendly
def convert(inputs: Annotated[list[Path], typer.Argument(metavar="IN...", help="Rasters to convert.")],
            out: Annotated[Path, typer.Option(help="Output folder.")]) -> None:
    """Convert rasters to unsigned char ('Convert to uchar')."""
    for p in inputs:
        typer.echo(str(convert_to_uchar(p, out)))


@app.command()
@_friendly
def expansion(t0: Path, t1: Path,
              out: Annotated[Path, typer.Option(help="Output folder.")]) -> None:
    """Land expansion map between two land-use maps."""
    for p in land_expansion([t0, t1], out / outputs.MAPS / outputs.expansion_name()):
        typer.echo(str(p))


@app.command()
@_friendly
def persist(maps: Annotated[list[Path], typer.Argument(metavar="MAPS...", help="Dated maps, oldest first.")],
            min_years: Annotated[int, typer.Option(help="Maps a change must last to count.")],
            out: Annotated[Path, typer.Option(help="Output folder.")]) -> None:
    """Keep only lasting change in a series of maps.

    Give only maps up to the simulation start year: never later maps, never the holdout.
    """
    outs = persistent_change_files(maps, min_years, out)
    before, after = change_counts_files(maps), change_counts_files(outs)
    for i, (nb, na) in enumerate(zip(before, after, strict=True)):
        typer.echo(f"{maps[i].name} -> {maps[i + 1].name}: changed cells before {nb}, after {na}")
    for p in outs:
        typer.echo(str(p))


@app.command()
@_friendly
def leas(map_path: Annotated[Path, typer.Argument(metavar="MAP")],
         drivers: Annotated[Path, typer.Option(help="Folder of driver rasters.")],
         out: Annotated[Path, typer.Option(help="Output folder.")],
         trees: Annotated[int, typer.Option(help="Trees per class forest.")] = LEASParams.n_trees,
         sample_rate: Annotated[float, typer.Option(help="Share of cells sampled.")] =
         LEASParams.sample_rate,
         mtry: Annotated[int | None, typer.Option(help="Drivers per split (default: all).")] = None,
         threads: Annotated[int, typer.Option(help="Thread count (speed only).")] = LEASParams.threads,
         seed: Annotated[int, typer.Option(help="Random seed.")] = 0,
         high_precision: Annotated[bool, typer.Option("--high-precision",
                                                      help="float64, nodata -9999.")] = False) -> None:
    """Development potential by LEAS (random forest)."""
    params = LEASConfig(method="leas", drivers=drivers, n_trees=trees, sample_rate=sample_rate,
                        mtry=mtry, threads=threads, high_precision=high_precision,
                        ).to_params(seed=seed, n_drivers=len(list_drivers(drivers)))
    res = run_leas(map_path, drivers, out / outputs.MAPS, params)
    model = out / outputs.MODEL
    outputs.write_driver_importance(model / "driver_importance.csv", res.contributions, res.drivers, None)
    outputs.write_training(model / "training.csv", res.positives, res.negatives, res.rmse,
                           res.oob_rmse, None)
    for p in res.band_paths + res.update_band_paths:
        typer.echo(str(p))


@app.command()
@_friendly
def cars(start: Path,
         potential: Annotated[list[Path], typer.Option(help="Potential rasters, class order; or a "
                                                       "folder of potential_<k>.tif files.")],
         demand: Annotated[Path, typer.Option(help="Target map (.tif) or table (.csv/.yaml).")],
         params: Annotated[Path, typer.Option(help="CARSConfig YAML (without start/restrict).")],
         out: Annotated[Path, typer.Option(help="Output folder.")],
         restrict: Annotated[Path | None, typer.Option(help="Restriction map.")] = None,
         seed: Annotated[int, typer.Option(help="Random seed.")] = 0) -> None:
    """Allocate demand with CARS."""
    raw = yaml.safe_load(params.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{params}: expected a YAML mapping")
    raw["start"] = start.absolute()
    raw["restrict"] = restrict.absolute() if restrict is not None else None
    cfg = CARSConfig.model_validate(raw, context={"base_dir": params.absolute().parent})
    bands = expand_potential_args(potential)
    row = demand_mod.from_file(demand, len(bands))
    res = run_cars(start, bands, out / outputs.MAPS, cfg.to_params(demand=[row], seed=seed), restrict)
    outputs.write_transitions(out / outputs.MODEL / "transitions.csv", [s.tally for s in res.stages], None)
    for st in res.stages:
        typer.echo(f"{st.path}  ({st.iterations} iterations, stopped: {st.stop_reason})")


def _validation_dir(sim: Path, out: Path | None) -> Path:
    if out is not None:
        return out
    folder = sim.absolute().parent
    base = folder.parent if folder.name == outputs.MAPS else folder
    return base / outputs.VALIDATION


_OUT = Annotated[Path | None, typer.Option(help="Output folder (default: validation/ beside maps/).")]


@validate_app.command("kappa")
@_friendly
def validate_kappa(obs: Path, sim: Path, out: _OUT = None,
                   sampling: Annotated[str, typer.Option(help="census or sampled.")] = "census",
                   rate: Annotated[float, typer.Option(help="Sampling rate.")] = 1.0,
                   seed: Annotated[int, typer.Option(help="Seed for sampling.")] = 0) -> None:
    """Kappa of SIM against OBS; writes metrics.csv and confusion.csv."""
    if sampling not in ("census", "sampled"):
        raise ValueError("--sampling must be 'census' or 'sampled'")
    mode: Literal["census", "sampled"] = sampling  # type: ignore[assignment]
    stream = make_stream("pcg64", seed) if mode == "sampled" else None
    res = kappa(sim, obs, sampling=mode, rate=rate, stream=stream)
    typer.echo(f"Kappa {res.kappa:.6g}  Overall accuracy {res.oa:.6g}")
    dest = _validation_dir(sim, out)
    typer.echo(str(outputs.write_metrics(dest / "metrics.csv", {"kappa": res.kappa, "oa": res.oa},
                                         merge=True)))
    typer.echo(str(outputs.write_confusion(dest / "confusion.csv", res.matrix.T, None)))


@validate_app.command("fom")
@_friendly
def validate_fom(init: Path, obs: Path, sim: Path, out: _OUT = None) -> None:
    """Figure of merit of SIM; writes metrics.csv."""
    res = fom(init, obs, sim)
    change = change_stats(init, obs, sim)
    typer.echo(f"FoM {res.fom:.6g}  Producer's {res.producers:.6g}  User's {res.users:.6g}")
    classes = "  ".join(f"{k.removeprefix('fom_class')}: {v:.3g}" for k, v in change.items()
                        if k.startswith("fom_class"))
    typer.echo(f"Observed change {change['observed_change_pct']:.3g}%  "
               f"Simulated change {change['simulated_change_pct']:.3g}%  Class FoM {classes}")
    typer.echo(str(outputs.write_metrics(_validation_dir(sim, out) / "metrics.csv", {
        "fom": res.fom, "fom_a": res.a, "fom_b": res.b, "fom_c": res.c, "fom_d": res.d,
        "producers": res.producers, "users": res.users, **change}, merge=True)))


@app.command()
@_friendly
def run(config: Path,
        runs: Annotated[int | None, typer.Option(min=1, help="Override the number of runs.")] = None,
        overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace an existing output.")]
        = False,
        memory_budget_gb: Annotated[float | None, typer.Option(
            min=0.01, help="Memory budget in GB (overrides memory.budget_gb; default 80% of the "
                           "available RAM).")] = None,
        scratch: Annotated[Path | None, typer.Option(
            help="Folder for large-raster scratch files (overrides memory.scratch).")] = None
        ) -> None:
    """Run an experiment from a YAML config."""
    cfg = ExperimentConfig.from_yaml(config)
    if runs is not None:
        cfg = cfg.with_changes({"runs": runs})
    memory = {}
    if memory_budget_gb is not None:
        memory["budget_gb"] = memory_budget_gb
    if scratch is not None:
        memory["scratch"] = scratch.absolute()
    if memory:
        cfg = cfg.with_changes({"memory": memory})

    def progress(r: RunOutcome) -> None:
        fom = f"  FoM {r.metrics['fom']:.6g}" if "fom" in r.metrics else ""
        typer.echo(f"run {r.index}: {r.status}{fom}" + (f" ({r.error})" if r.error else ""))

    res = Experiment(cfg).run(overwrite=overwrite, on_run_end=progress)
    typer.echo(f"output: {res.output}")
    for r in res.failed:
        typer.echo(f"run {r.index} failed: {r.error}", err=True)
    if res.failed:
        raise typer.Exit(1)


@app.command()
@_friendly
def benchmark(config: Path,
              runs: Annotated[int | None, typer.Option(min=1, max=100,
                                                       help="Override the runs per method.")] = None,
              overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace existing results.")]
              = False) -> None:
    """Fair test of methods against a holdout map; writes REPORT.md, runs.csv, summary.json."""
    cfg = BenchmarkConfig.from_yaml(config)
    if runs is not None:
        cfg = BenchmarkConfig.model_validate({**cfg.model_dump(), "runs": runs})
    res = run_benchmark(cfg, overwrite=overwrite)
    for name, st in res.stats.items():
        typer.echo(f"{name}: {st.n_done} done, {st.n_failed} failed, FoM "
                   f"{st.mean.get('fom', float('nan')):.4f}")
    for c in res.comparisons:
        typer.echo(f"{c.method} vs {c.reference}: {c.verdict}{res.run_counts(c)} (FoM difference "
                   f"{c.diff:+.4f})" + (" (within map error)" if c.within_map_error else ""))
    for p in write_report(res):
        typer.echo(str(p))
    empty = [n for n, st in res.stats.items() if st.n_done == 0]
    for n in empty:
        typer.echo(f"error: method {n} has no completed runs", err=True)
    if empty:
        raise typer.Exit(1)


@app.command()
@_friendly
def tune(config: Path,
         overwrite: Annotated[bool, typer.Option("--overwrite", help="Delete trials.csv and the "
                                                 "trial folders first instead of resuming.")]
         = False) -> None:
    """Search settings on an earlier period; writes trials.csv, best.yaml, benchmark.yaml, TUNE.md."""
    cfg = TuneConfig.from_yaml(config)
    if overwrite:
        clear_tune_outputs(cfg.output)
    res = run_tune(cfg)
    paths = write_tune_outputs(res)
    failed = sum(1 for t in res.trials if t.status == "failed")
    if res.best is None:
        typer.echo(f"error: no trial finished ({failed} failed)", err=True)
    else:
        typer.echo(f"best score {res.best.score:.4f} (trial {res.best.index}; {failed} failed)")
    for p in paths:
        if p.name == "TUNE.md":
            typer.echo(str(p))
    if res.best is None:
        raise typer.Exit(1)


@app.command("import-cars")
@_friendly
def import_cars(tmp: Annotated[Path, typer.Argument(metavar="CARSparameters.tmp")],
                out: Annotated[Path, typer.Option(help="CARSConfig YAML to write.")]) -> None:
    """Convert a CARSparameters.tmp settings file to a CARSConfig YAML."""
    cfg, info = CARSConfig.from_cars_tmp(tmp)
    head = ["# Imported from " + str(tmp), "# potential:"]
    head += [f"#   - {q}" for q in info["potential_paths"]]
    head += ["# demand (one row of class counts per stage):"]
    head += [f"#   - {list(r)}" for r in info["demand"]]
    data = cfg.model_dump(mode="json", exclude_none=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(head) + "\n" + yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    for w in info["warnings"]:
        typer.echo(f"warning: {w}")
    typer.echo(str(out))
