# Tables, scores and runs

`check_tables.py` recomputes the rows of the tables and texts listed here from `scores/` and compares them with `paper_tables.txt`. The figures are drawn by `figures.py`. One line of a score file is one run, one placement or one re-placement search. Scores are not rounded. The studies are those of `experiments/runs.csv`.

| table | content | score files | studies |
|---|---|---|---|
| 3 | equal budget, with the leads under local-first routing and the greedy start | `main-runs.csv`, `baseline-runs.csv`, `routing.csv` | equal, one_run + `experiments/route.py` |
| 4 | other budgets, deadline, held-out samples, spread caps, one worker, earlier window | `other-runs.csv`, `delivery-runs.csv`, `earlier-window.csv`, `main-runs.csv` | budgets, long, delivery, workers, spread_cap, held_out |
| 5, S11 | relaxed occupancy | `other-runs.csv`, `rasa-unplaced.csv`, `main-runs.csv`, `baseline-runs.csv` | occupancy, one_run, equal |
| 6 | small instances | `gurobi-bounds.csv`, `other-runs.csv` | small |
| 7, S17, S18 | re-placement, its intervals, its thirty events | `replacement-moves.csv`, `main-runs.csv` | replacement + `experiments/match_moves.py` |
| 8 | ablation | `other-runs.csv` (study `variants`), `main-runs.csv` | components, equal |
| 9 | target machines that can gain | `targets.csv` | `experiments/target_stats.py` |
| 10, S21 | parallel controls | `phase1-runs.csv` | parallel |
| S2 | sensitivity | `sensitivity-runs.csv` | sensitivity, development, phase1_draws |
| S6 | subset size of LNS | `other-runs.csv`, `main-runs.csv` | subset_size, equal |
| S7, S8 | budgets; Alibaba instances at 600 s | `other-runs.csv` | budgets, long |
| S9 | delivery | `delivery-runs.csv` | delivery |
| S10 | paired differences and times | `main-runs.csv` | equal |
| S12 | held-out samples | `other-runs.csv` | held_out |
| S13 | another trace window | `earlier-window.csv` | equal + `experiments/earlier_window.py` |
| S14 | local-first and round-robin routers | `routing.csv` | equal + `experiments/route.py` |
| S15 | spread cap | `other-runs.csv` | spread_cap |
| S16 | penalty weight, repeats | `replacement-weights.csv`, `replacement-moves.csv` | replacement |
| S19 | Phase 1 of both edge draws | `phase1-runs.csv` | phase1_draws |
| S20 | redrawn machine sets | `phase1-runs.csv` | redrawn_sets, equal |
| S22 | gain of Phase 2 by move type | `main-runs.csv` | equal |
| S23 | number of workers | `other-runs.csv`, `main-runs.csv` | workers, equal |
| Fig. 2 | 60 s against 600 s | `long-runs.csv` | equal, long |
| Fig. S1 | quality over the budget | `incumbent-curves.csv`, `budget-figure.csv` | equal, budgets, long |
| text | RASA + repair | `rasa-repair.csv` | `baselines/rasa_repair*.py` |
| text | repair time before re-placement | `replacement-repair.csv` | `data_tools/mig_start.py`, `mig_drain.py` |

Tables 2, S1 and S3 to S5 describe the compared methods, the constants of MEXA and the runs. Table 1 describes the instances: `data_tools/instance_summary.py` prints it from the instance files. The scores of the study `machine split` in `other-runs.csv` belong to a sentence of the supplement.

## Columns that the script does not recompute

They describe the instances or the search and are compared by eye only:

- Table S12: `size` (containers) and `calls` (% of them in services with calls). `data_tools/instance_summary.py Y21a Y21b Y22a Y22b` prints both counts.
- Table S13: `pairs` (traffic pairs of the solved window, of the earlier window and of both). `experiments/earlier_window.py` prints them.
- Table S23: `prop.` (Phase-1 proposal attempts in millions). `extra.hyb.p1` in the JSON file of a run holds the counts.

## Study names

The score files name the studies in words, `experiments/runs.csv` as in the commands:

| score file | `study` (or `parameter`) | study in `runs.csv` |
|---|---|---|
| `other-runs.csv` | `variants` | `components` |
| | `budgets` | `budgets`; METIS+LNS and RASA at 600 s: `long` |
| | `held-out` | `held_out` |
| | `occupancy` | `occupancy`; Hu et al. and K8s+: `one_run` |
| | `spread cap` | `spread_cap` |
| | `small instances` | `small` |
| | `workers` | `workers` |
| | `subset size` | `subset_size` |
| | `machine split` | `ma_split` |
| `phase1-runs.csv` | `edge draw` | `phase1_draws` |
| | `redrawn sets` | `redrawn_sets`; MEXA: `equal` |
| | `parallel controls` | `parallel` |
| `sensitivity-runs.csv` | `reference` | `development` |
| | `partner host`, value `random` | `sensitivity` |
| | `partner host`, value `largest gap` | `phase1_draws` |
| | all others | `sensitivity` |
| `baseline-runs.csv` | (no column) | `equal`; Hu et al. and K8s+: `one_run` |

## Columns

- `A`: affinity ratio of the final placement; 0 if the placement is infeasible, empty if the run stopped with an error. `raw_A` counts the placed containers of an infeasible placement.
- `feasible`: `yes`, `no` or `error`.
- `wall_s`: seconds of the method; `checked_s`: seconds from the start of the process until the placement was loaded, checked and scored.
- `local_first`: the callers recorded in the trace on the Alibaba instances, and the service listed first as the caller on M1 to M4; `local_first_reversed`: the service listed second.
- `moves_fixed`, `moves_matched`: containers moved at fixed machine IDs, and after machines of equal capacity are matched.
- `unplaced_share`: containers without a machine, as a share of all containers.
- `attempts` in `rasa-repair.csv`: 1 for the limit of 200,000 steps, 2 if the repair started again with 2,000,000; `repair_s` covers all attempts.
- For information only, used by no table: `wall_s` of the baseline and other runs, `unplaced`, `added_or_displaced`, `throttled_share`, and `A` in `routing.csv` and `replacement-repair.csv`.
- `throttled_share`: throttled time of the container during the run, divided by its wall time.

## Names

| paper | files and code |
|---|---|
| A21-full, A21-1, A21-2, A21-3 | `F21_full`, `F21_1`, `F21_2`, `F21_3` |
| A22-1, A22-2, A22-3, A22-L | `H22_1`, `H22_2`, `H22_3`, `F22_L` |
| scale-out, drain | `P1`, `P3` |
