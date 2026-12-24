# MEXA

MEXA places the containers of microservices on machines so that as much of the traffic between services as possible stays inside a machine. It respects CPU and memory capacities and compatibility lists, and it returns within a wall-clock budget on a fixed number of cores. The score is the affinity ratio $A$ in $[0,1]$: the share of traffic that stays on machines when each service spreads its calls evenly over its containers.

From a greedy start, MEXA runs two phases:

- **Phase 1**, 75% of the time: simulated annealing. Each worker shifts and swaps containers within its own set of machines, and the results merge exactly after every round.
- **Phase 2**, the rest: the master exchanges pairs of services and moves bundles of them, while the workers solve sub-MIPs on machine pairs with HiGHS.

This repository holds the search code as it ran for the paper, the compared methods, the scripts that rebuild every instance, the command and score of every run behind the tables, the final placements of the 60 main runs of MEXA, and a script that recomputes the tables of the paper.

## Install

Linux (x86-64), Python 3.11. MEXA uses the fork start method of `multiprocessing` and does not run on Windows or macOS as is. The runs of the paper use eight physical cores; every search is limited by time, so fewer or busy cores give lower scores.

All commands here and in the other guides start from the root of this repository and can be run one block after the other in the same shell.

```bash
python3.11 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
```

MEXA itself needs only NumPy and highspy. No solver licence is needed except for RASA, POP, Ma et al. and the optimum of the small instances: they use Gurobi (`pip install gurobipy==12.0.3`) with a licence of your own.

## Run MEXA

```bash
export W=$PWD/work OMP_NUM_THREADS=1 && mkdir -p $W
python mexa/run.py --inst data_tools/small_instances/G20_4.json --P 4 --T 10 --cps 10 --seed 300 --start greedy --method hyb --k 2 --sub_tl 2 --opts '{"phi": 0.75, "cls": {"traffic": true}}' --tag ours --out $W/first
python mexa/check.py --inst data_tools/small_instances/G20_4.json --placement $W/first/G20_4_hyb_greedy_T10_P4_s300_ours.npz
```

`W` is the work directory: instances, runs and results go there, and it must be set in each new shell. The first Python command searches for 10 s on four cores on a small instance (20 machines, 608 containers) that comes with the repository. It writes a JSON file (score, feasibility, times, course of the search) and a placement (`coo`: rows of service, machine, count). The second checks the placement and prints its score, about 0.95 here. Runs are limited by time, so scores vary slightly with the machine.

For your own data, write an instance in the format described in [data_tools/DATA.md](data_tools/DATA.md#instance-format).

**Use the options above.** Four defaults of the code differ from the paper:

| option | in the paper | default | value in the paper |
|---|---|---|---|
| `--method` | | `lns` (LNS) | `hyb` (MEXA) |
| `--k` | machines per sub-MIP | 6 | 2 |
| `"phi"` | share of the time for Phase 1, $\lambda$ | 0.5 | 0.75 |
| `"cls": {"traffic": true}` | edges drawn by traffic | off (by lost traffic) | on |

A name in `--opts` that the method does not know stops the run with a message.

**Two meanings of phi.** The option `phi` is the paper's $\lambda$. The paper's $\phi$, the final temperature ratio, is the option `"cls": {"tf": 0.001}`. In the run lists and score files (`experiments/runs.csv`, `results/scores/sensitivity-runs.csv`), `lambda` and `phi` have the meaning of the paper.

`--T` is the budget in seconds. It starts when the instance is loaded and includes the greedy start. `--P` is the number of cores (8 in the paper, unless said otherwise). `--cps` lists times at which the best placement so far is saved; MEXA saves it in Phase 2 only, so times up to 75% of the budget are left out (the course of the score is in the JSON file, under `traj`). `core_seconds` in the JSON file is the CPU time of the master and all workers over the construction and both phases.

## Check the tables of the paper

```bash
python results/check_tables.py
```

This recomputes the means, leads, confidence intervals and p-values from the score of every run (`results/scores/`), compares each row with the printed tables (`results/paper_tables.txt`) and ends with `all rows agree`. It needs SciPy only and takes a few seconds. [results/TABLE_MAP.md](results/TABLE_MAP.md) says which file and which runs stand behind each table and figure, and which printed columns the script does not recompute. `python results/figures.py $W/figures` redraws the two score figures (needs Matplotlib).

## Repeat the experiments

M1 to M4 come with the RASA repository and need no build. With them, a run of MEXA on M2 can be repeated at once (60 s of search on eight cores):

```bash
export W=${W:-$PWD/work} && mkdir -p $W/data/instances
[ -d $W/data/rasa_repo ] || git clone https://github.com/bytedance/Service-Affinity-Scheduling.git $W/data/rasa_repo
git -C $W/data/rasa_repo checkout ccfc68931ab32fa301f759817c7db92ddc77d5f9
cp $W/data/rasa_repo/dataset/M[1-4].json data_tools/small_instances/G*_?.json $W/data/instances/
python results/check_placements.py M1 M2 M3 M4                                              # scores of the published placements
python experiments/run_study.py --list                                                     # all studies and methods
python experiments/run_study.py --study equal --method MEXA --instance M2 --seed 300       # one run; prints its score beside the one in the paper
```

With fewer than eight free cores, `run_study.py` warns; `--P 4` runs the same command with four workers.

For everything else:

1. Build the other instances: [data_tools/DATA.md](data_tools/DATA.md). About 3.8 GB of downloads. Then `python results/check_placements.py` checks all 60 published placements.
2. For RASA, POP, Hu et al. and K8s+, set up the RASA repository: [baselines/rasa/README.md](baselines/rasa/README.md).
3. Run a study, or a single run of it: [experiments/README.md](experiments/README.md). The budgets of all 2242 runs add up to about 58 hours, one run at a time on eight cores.

## Contents

| folder | content |
|---|---|
| `mexa/` | MEXA (`run.py`, method `hyb`), its variants, LNS (method `lns`), classic local search (method `clsv`), re-placement after a change (`mig_*.py`), the checker (`core.check`, `check.py`) |
| `mexa/spread_cap/`, `mexa/parallel_controls/` | files that replace those of the same name for the spread-cap study and for the parallel controls; `run_study.py` puts them in place |
| `baselines/` | METIS, GA, PSO, Ma et al., Lv et al.; runners for RASA, POP, Hu et al. and K8s+; RASA + repair; the exact optimum of small instances |
| `baselines/rasa/` | our changes to the RASA repository as a patch, its network weights converted to NumPy, its licence |
| `data_tools/` | download addresses, build scripts, SHA-256 of every instance, the six small instances |
| `experiments/` | `runs.csv` (every run behind the tables), `commands.json` (the command of every method), `run_study.py`, routers, earlier trace window, move counts, target statistics |
| `results/` | the score of every run behind the tables, the printed tables, the check script, the figure script |
| `placements/` | final placements of MEXA in the 60 main runs |

The files are named after functions of the code, not after the paper. The main ones:

| paper | file |
|---|---|
| both phases (Algorithm 1) | `mexa/m_hyb.py` |
| greedy start and repair | `mexa/greedy.py` |
| Phase 1 | `mexa/cls_kern.py`, started by `m_clsv.py`; worker pool in `gb_common.py` |
| Phase 2 | `mexa/m_bundle.py`; exchanges in `echo_kern.py`, `echx_kern.py`; bundles in `bundle_kern.py`; loop of master and workers in `m_echo.py`, `m_echx.py` |
| sub-MIP | `mexa/lns.py` |
| score and checker | `mexa/core.py` |
| names of the options | `mexa/options.py` |
| variants of the ablation | `m_hyba.py` (any target), `m_hybv.py` (no annealing), `m_cls.py` (Phase 1 only); the others are options |

`m_hyba.py` and `mig_lns.py` load the source of another file and replace some of its lines; they stop with an error if a line is not found.

## Published placements

`placements/<instance>_s<seed>.npz` holds one array, `coo`, with one row (service index, machine index, number of containers) for each service on each machine. The indices follow the order of the services and machines in the instance file. The files contain no names, no calls and no resource use. `placements/scores.csv` gives the score and the SHA-256 of each file.

## Data and licences

- Our code is under the Apache License 2.0 (`LICENSE`, `NOTICE`).
- M1 to M4 are part of the [RASA repository](https://github.com/bytedance/Service-Affinity-Scheduling) (Apache License 2.0). The six small instances are cut from M2.
- The A21, A22, Y21 and Y22 instances are built from the [Alibaba cluster trace](https://github.com/alibaba/clusterdata) (microservices, v2021 and v2022). Neither the trace nor any instance built from it is included. The trace has its own terms of use.
- RASA, POP, Hu et al. and K8s+ run from the RASA repository, which is not included. Ma et al. and Lv et al. are our implementations from their papers.

To cite this work, see `CITATION.cff`.
