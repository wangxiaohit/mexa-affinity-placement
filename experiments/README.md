# Experiments

`runs.csv` lists all 2242 runs behind the tables of the paper in the order in which the runs of each study were started: study, command, instance, seed, budget, feasibility and score $A$ (0 for an infeasible placement, empty after an error). `commands.json` holds the commands, taken from the run records; `{INST}`, `{SEED}`, `{OUT}`, `{NAME}` and `{REP}` stand for the instance file, the seed, the output folder, the instance name and the folder of the re-placement instances.

```bash
export W=${W:-$PWD/work}                                                                # from the root of the repository; instances: data_tools/DATA.md
python experiments/run_study.py --list                                                  # all studies and methods
python experiments/run_study.py --study equal --method MEXA --instance M2 --seed 300    # one run
python experiments/run_study.py --study equal --method MEXA --instance M2 --dry-run     # show the commands only
python experiments/run_study.py --study small --method MEXA --T 5                       # short trial of a study
```

`run_study.py` runs one job at a time on eight cores, checks each placement, prints its score beside the one in the paper and writes `$W/runs/<id>/record.json`. The budgets of all runs add up to about 58 hours (study `equal`: 13 hours; `budgets`: 12 hours).

- **Cores.** Without `--gate`, it uses the first eight CPUs of the process or those given with `--cpus`. Use one hardware thread per physical core and keep other load away, because every search is limited by time. With fewer CPUs than workers it prints a warning. `--P N` runs the commands with N workers or solver threads instead.
- **Trials.** Runs with `--T` or `--P` go to a folder of their own, `$W/trial_T<T>_P<N>/`. The score of the paper printed beside them is that of the full budget (60 s in most studies) on eight cores.
- **Repeats.** A run with a `record.json` is done; the script says so and goes on. To repeat it, delete its folder. The published placements that `data_tools/placements_to_runs.py` copies to `$W/runs` have no record: they are replaced when the run is made.
- **`on_time`** in `record.json` (placement checked within the budget) has a meaning in the study `delivery` only, where the search gets 55 s of the 60 s. In the other studies the search itself uses the whole budget.

## Studies (Table S3 of the paper)

Scripts without a path are in `experiments/`, for example `python experiments/run_study.py --study equal`.

| study in Table S3 | command | also needed |
|---|---|---|
| equal budget: MEXA, lost-traffic draw, METIS+LNS, LNS; all other methods; further seeds | `run_study.py --study equal` | Gurobi and the patched RASA repository for RASA and POP; Gurobi for Ma et al. |
| RASA + repair | `baselines/rasa_repair.py` (A21-1 to A22-3), `rasa_repair_full.py` (A21-full), `rasa_repair_l.py` (A22-L) | RASA's runs of the study above |
| Hu et al., K8s+ | `run_study.py --study one_run` | RASA repository; no time parameter; seconds to about six minutes per run (K8s+ on A21-full) |
| development runs | `run_study.py --study development` | |
| held-out samples | `run_study.py --study held_out` | |
| 60 s against 600 s | `run_study.py --study long` | seeds 300 to 304 of MEXA: equal budget |
| delivery, 55 s of search | `run_study.py --study delivery --gate` (scheduled as in the paper) | the times are in `record.json`: `verified` of each step, `on_time` |
| Phase 1 of both edge draws | `run_study.py --study phase1_draws` | |
| redrawn machine sets | `run_study.py --study redrawn_sets` | MEXA: equal budget |
| parallel controls | `run_study.py --study parallel` | uses `mexa/parallel_controls/` |
| budgets | `run_study.py --study budgets` | METIS+LNS and RASA at 600 s on M2 and M4: study `long` |
| occupancy | `run_study.py --study occupancy` | Hu et al. and K8s+: study `one_run` |
| spread cap | `run_study.py --study spread_cap` | uses `mexa/spread_cap/` with `SPREAD=0.02` |
| small instances | `run_study.py --study small` | Gurobi for the optimum |
| re-placement | `run_study.py --study replacement`, then `match_moves.py` | instances built by `data_tools/build_instances.sh` |
| components | `run_study.py --study components` | MEXA and lost traffic: equal budget |
| workers | `run_study.py --study workers` | $P=8$: equal budget |
| subset size | `run_study.py --study subset_size` | $\lvert B\rvert=2$: equal budget |
| sensitivity | `run_study.py --study sensitivity` | reference: study `development`; partner host, largest gap: MEXA of study `phase1_draws` |
| machine split of Ma et al. | `run_study.py --study ma_split` | |

The five runs of `sensitivity/partner_host=random` on A22-1 are listed but not in the paper: the row "partner host" of Table S2 uses A21-1 in place of A22-1.

Names of the parameters: `lambda`, `chi_0`, `phi` and `rho` in `runs.csv` are the symbols of the paper. In the commands they are the options `phi`, `chi0`, `tf` and `rl`; the option `phi` is therefore $\lambda$, not $\phi$.

Scores that need no new search, for example `python experiments/target_stats.py M2 300`:

| script | result |
|---|---|
| `route.py` | the placements in `$W/runs` under the local-first and the round-robin router (Tables 3 and S14) |
| `earlier_window.py` | the placements on the calls of an earlier trace window (Table S13) |
| `target_stats.py M2 300` | share of proposed target machines that can gain (Table 9); also M4 and F21_1 |
| `match_moves.py` | containers moved, at fixed machine IDs and after matching equal machines (Tables 7 and S18) |
| `mem_probe.py` | memory of one run on M2, with the lost-traffic draw and six machines per sub-MIP, as measured for the supplement |

`python data_tools/placements_to_runs.py` puts the published placements of MEXA into `$W/runs`, so these scripts give the rows of MEXA without a search.

The course of a run of MEXA (start, score after Phase 1, gain of each move type, attempts per second) is in the JSON file of the run, under `extra` and `traj`. `core_seconds` there is the CPU time of the master and all workers over the construction and both phases.

## Scheduling

`--gate` follows the protocol of the paper: a run starts after three consecutive two-second windows with little load and is pinned to the eight least busy physical cores of one socket; it is repeated if more than 5% of its wall time was throttled. The thresholds are those of our server and are set at the top of `gate()` in `run_study.py`.
