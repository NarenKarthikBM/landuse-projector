# Guide

## Workflow

1. Prepare maps: single-band GeoTIFFs on one grid, classes numbered 1 to N, plus a folder of driver
   rasters on the same grid. `lup convert` turns rasters into unsigned bytes.
2. Write a YAML config (below). Relative paths resolve against the YAML file's folder.
3. `lup run config.yaml` (`--runs N` overrides the run count, `--overwrite` replaces an output).
4. Read `summary.csv` (one row per run), `provenance.json` (config, versions, stop reasons) and
   `run.log` (what happened, step by step). See Outputs below.

Every run is seeded: the same inputs and `seed` give identical outputs, for any thread count.

## Outputs

```
<output>/
  run.log               log of the run
  provenance.json       status, times, versions, resolved config, replicates, files
  summary.csv           one row per replicate
  shared/
    maps/               expansion.tif (expansion_p<i>.tif with calibration.periods), and the
                        potential when replicate_potential is false
    model/              tables of that shared potential (replicate_potential false)
    drivers/            neighbourhood drivers
  run_001/
    maps/               potential_<k>.tif, simulated_<stage>.tif
    model/              driver_importance.csv, training.csv (or pair_fits.csv), transitions.csv;
                        ann_training.csv (ann), inertia.csv (inertia)
    validation/         metrics.csv, confusion.csv (only with validate.observed)
    snapshots/          PNGs and a GIF (only with snapshots.every)
```

Potential files are `potential_<k>_<class>.tif`; `potential_baseline_<k>_<class>.tif` is the
potential before the neighbourhood step. In per-transition mode each pair is
`potential_<i>_<class>_to_<j>_<class>.tif`.

- `summary.csv`: one row per replicate with its status, seed and metrics.
- `driver_importance.csv`: how much each driver contributed to each class's model.
- `training.csv`: samples and fit error (rmse, out-of-bag rmse) per class.
- `pair_fits.csv`: the same for each class pair in per-transition mode.
- `ann_training.csv`: training cells per class, then the network's accuracy, RMSE and iterations
  on its training sample (`potential.method: ann`).
- `transitions.csv`: cells moved from each class to each class, per stage.
- `inertia.csv`: each stage's final inertia per class (`allocation.method: inertia`).
- `metrics.csv`: the scorecard values (Kappa, FoM and parts, per-class FoM, observed and
  simulated change %, multi-resolution).
- `confusion.csv`: confusion matrix, observed class by simulated class.

## Config reference

Unknown keys are refused. Top level:

| key | meaning |
|---|---|
| `classes` | class code to name; codes must be 1 to N with no gaps |
| `calibration` | `t0`, `t1`: the maps the change is learned from; optional `periods` (list of `t0`, `t1`, `weight`) pools several periods |
| `potential` | how development potential is made (below) |
| `demand` | how much of each class to allocate (below) |
| `allocation` | the allocation step (below) |
| `validate` | optional scoring (below) |
| `snapshots` | `every` (iterations between PNGs, default off), `gif` |
| `memory` | memory budget for large rasters (below) |
| `seed` | base seed (default 0) |
| `runs` | number of replicates (default 1) |
| `replicate_potential` | refit the potential in each run (default true) |
| `output` | output folder |

### potential

`method: leas` fits one random forest per class.

- `drivers`: folder of driver rasters.
- `input`: `expansion` (default, the change between `t0` and `t1`, as PLUS does) or `lulc` (the
  `t1` map). See "Choosing a potential" below.
- `n_trees`, `sample_rate`, `mtry` (default: all drivers), `threads` (speed only), `high_precision`.
- `future_drivers`: driver file name to replacement raster, for planned drivers.
- `rescale`: `none`, `rank` or `quantile`, to put classes on one scale.
- `per_transition`: one model per allowed from-to pair.
- `neighbourhood_drivers`: `radii_m`, adds class shares within each radius as drivers.

`method: gbm` uses gradient boosting instead (`learning_rate`, `max_leaf_nodes`, same other options).

`method: ann` fits one neural network for all classes and writes each class's probability of
occurrence (float64 in 0 to 1; a cell's probabilities sum to 1). The drivers are scaled to 0 to 1
by their min and max, the network has one hidden layer of tanh units and a softmax output, and it is
fitted by L-BFGS. No expansion map is made.

- `drivers`: folder of driver rasters (on the grid of the training map).
- `train_map`: the land-use map it learns from: `start` (default, `allocation.start`), `t0` or `t1`.
- `hidden` (default 12), `sample_rate` (share of valid cells, default 0.02), `sampling`: `random`
  (default; class shares follow the map) or `uniform` (the same number of cells per class).
- `decay` (weight decay, default 1e-6), `max_iter` (default 1000), `rescale` as for LEAS.

#### Choosing a potential

On Bhopal, a potential trained on a land-use map (`leas` with `input: lulc`, or `ann`) beat the
default expansion-trained LEAS, with CARS as the allocator:

- In the fair test on 2010 to 2020 (`lup benchmark`, 30 runs each), FoM rose from 0.021 to 0.116
  (`input: lulc`) and 0.120 (`ann`). Both were "better" than the default.
- On 11 rolling GLC windows (calibrate 5 years, simulate the next 5), mean FoM rose from 0.061 to
  0.088. `input: lulc` was better in 10 windows and never worse. Kappa also rose, from 0.892 to
  0.909, and the simulated change was no larger.
- `ann` and `leas` with `input: lulc` scored the same. `ann` varied less between runs and has no
  `n_trees` or `mtry` to set.

`input: expansion` stays the default because it is what PLUS does. Check on your own data with
`lup benchmark` before switching. For the inertia allocator, see the note under allocation.

`method: precomputed` uses existing rasters: `bands` lists one potential raster per class, in order.

Other `method` names load a registered plugin; its options sit next to `method`.

### demand

- `method: from_map` with `map`: class counts of a target map.
- `method: table` with `counts`: class code to cell count, for all classes.
- `stages`: optional. A list of intermediate stages, each with `reach` (classes that reach their
  target) and `buffer` (the class that absorbs the difference), or `auto` to derive them. Default is
  one stage.

### allocation

- `method: cars`, `start` (starting map), `restrict` (0 frozen, 1 open, 2 zone; optional).
- `neighborhood` (odd window size, 3 or more), `decay`, `expansion_coef`, `seed_fraction`, `threads`
  (used only on the large-raster path, below).
- `neighbor_weights`: one per class. `transition_matrix`: N by N of 0 and 1, row is from, column is to.
- `zone`: `class_code` and `weight` for a planning zone (restriction value 2).
- `direction_rule`: `first_iteration` (default) or `always`.
- `met_class_rule`: `freeze` (default) or `trade`. Under `freeze`, a class that reaches its target
  neither gains nor loses cells. Under `trade`, it may still give a cell and is then refilled; a
  class at or below its target gives only to a class below its own target, so cells never leak to
  a class that already has enough. Use `trade` when a run stalls with `deviation_unchanged`
  because the class that still has cells to spare never borders the class that needs them. Leave
  `direction_rule` at `first_iteration` with it: `always` stops a class that is not shrinking from
  giving any cell, which cancels `trade`.

`method: inertia` is a cellular automaton with self-adaptive inertia and roulette competition. In
each iteration every convertible cell spins a roulette over all classes; class k's share is
`P_k x Omega_k x inertia x (1 - cost)`, where `P_k` is the potential band, `Omega_k` the share of
class k among the N x N - 1 neighbours times `neighbor_weights[k]`, and the inertia applies to the
cell's current class only. Each class's inertia starts at 1. After an iteration in which a class
moved further from its demand, the inertia grows by the ratio of the last two gaps for a class below
demand, or shrinks by that ratio for a class above demand. It works with any potential (`ann`,
`leas`, `gbm`, `precomputed`), but not `per_transition`.

- `start`, `restrict` (0 frozen, any other value open; optional).
- `neighborhood` (odd, 3 or more), `neighbor_weights`, `transition_matrix` as for CARS.
- `conversion_cost`: optional N by N of costs in 0 to 1 (row from, column to); 1 blocks a change.
- `guard`: how demand is held. `reached` (default): a class that meets its demand is frozen, and
  otherwise cells compete freely, so classes can also move away from demand. `start`: also, no class
  goes further from its demand than at the stage start. `direction`: a class only gains while below
  demand and only loses while above it.
- `max_iterations`: per stage, default 1000. The stage stops when every class meets its demand.
- Runs in memory only, on one thread; it has no large-raster path yet.

On Bhopal the inertia allocator found the most hits but simulated 1.5 to 3.7 times the observed
change, with a lower Kappa than CARS. With two demand stages it often stopped at `max_iterations`
before meeting demand. Prefer CARS unless the swaps between classes are what you want to model.

### validate

- `observed`: the map to score against. Gives Kappa, overall accuracy and figure of merit (FoM).
- `kappa_sampling`: `census` (every cell, default) or `sampled` (a random sample of cells), with `kappa_rate`.
- `resolutions`: block sizes in cells for multi-resolution FoM and agreement.

### memory

Large rasters (a country at 30 m) do not fit in memory. Before a run, each stage estimates its peak
memory from the raster headers. A stage that fits the budget runs as usual, and its outputs are
unchanged. A stage that does not fit takes its large-raster path instead. The log and
`provenance.json` (`memory_plan`) record what each stage chose and why.

- `budget_gb`: default 80% of the available RAM. `lup run --memory-budget-gb` overrides it.
- `scratch`: folder for the large CARS scratch files, default `<output>/scratch`, removed after
  each run. `lup run --scratch` overrides it. Use a fast local SSD.
- `mode`: `auto` (default), or `normal` / `large` to force every stage.

Large-raster paths:

| stage | large path | result |
|---|---|---|
| expansion, LEAS, evaluation | reads and writes row strips, never a full map | identical |
| CARS | maps and potentials memory-mapped in `scratch`, tiles visited in random order | statistically equivalent |

On the large CARS path `allocation.threads: 1` visits tiles on one thread. That is the closest to
the in-memory behaviour, but slow for a whole country. More threads run tiles in parallel: each
tile proposes changes, then they are accepted in random order until demand is met. The same seed
and thread count give the same map. `potential.threads` is lowered when the LEAS training would
not fit otherwise. LEAS training (the samples and the forests) is in memory on both paths; if it
does not fit even on one thread, preflight stops and suggests a `sample_rate` that fits. Preflight
also checks free scratch disk space. `per_transition`, `neighbourhood_drivers`, `rescale` and
snapshots have no large-raster path yet; preflight says so if a run would need one.

## Commands

| command | does |
|---|---|
| `lup run CONFIG [--memory-budget-gb GB] [--scratch DIR]` | run an experiment |
| `lup benchmark CONFIG` | compare methods on a held-out later map; writes `REPORT.md` |
| `lup tune CONFIG` | search settings on an earlier period; writes `best.yaml`, `TUNE.md` |
| `lup convert IN... --out DIR` | convert rasters to unsigned bytes |
| `lup expansion T0 T1 --out DIR` | land expansion map, `DIR/maps/expansion.tif` |
| `lup persist MAPS... --min-years N --out DIR` | keep only lasting change |
| `lup leas MAP --drivers DIR --out DIR` | development potential: `maps/`, `model/` |
| `lup cars START --potential ... --demand ... --params YAML --out DIR` | allocation only: `maps/`, `model/transitions.csv` |
| `lup validate kappa OBS SIM [--out DIR]`, `lup validate fom INIT OBS SIM [--out DIR]` | score a simulation; `metrics.csv` (merged), `confusion.csv`; default `validation/` beside `maps/` |
| `lup import-cars CARSparameters.tmp --out cars.yaml` | convert a `CARSparameters.tmp` settings file |

## Python

`from landuse_projector.config import ExperimentConfig` then `ExperimentConfig.from_yaml(path)`. Run it
with `landuse_projector.pipeline.Experiment(cfg).run()`. Fidelity switches such as `edge_offbyone`,
`min_clamp_9998`, `peak_test` and `max_iterations` are parameters of `LEASParams` and `CARSParams`.
