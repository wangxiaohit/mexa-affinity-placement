# RASA, POP, Hu et al. and K8s+ from the RASA repository

Repository: https://github.com/bytedance/Service-Affinity-Scheduling, commit
`ccfc68931ab32fa301f759817c7db92ddc77d5f9` (2024-12-27), Apache License 2.0 (`LICENSE` and `Notice.txt` are copied from
it unchanged). The repository itself is not included.

- **Hu et al. and K8s+** run from the unmodified repository (`run_repo.py`).
- **RASA and POP** run from a copy with the changes below (`run_rasa.py`, which starts `ours_driver.py` once per run).
  `rasa_changes.patch` holds every changed line; added comments are marked `[ours]`.

## Setup

`$W` is the work directory of `data_tools/DATA.md`. All commands start from the root of this repository:

```bash
export W=${W:-$PWD/work} && mkdir -p $W/data
[ -d $W/data/rasa_repo ] || git clone https://github.com/bytedance/Service-Affinity-Scheduling.git $W/data/rasa_repo
git -C $W/data/rasa_repo checkout ccfc68931ab32fa301f759817c7db92ddc77d5f9
cp -r $W/data/rasa_repo $W/data/rasa_repo_patched
patch -d $W/data/rasa_repo_patched -p1 < baselines/rasa/rasa_changes.patch
cp baselines/rasa/ours_driver.py $W/data/rasa_repo_patched/
cp baselines/rasa/trained_model_np.npz $W/data/rasa_repo_patched/source_code/algorithm_selection/gcn/
```

`trained_model_np.npz` is made from the repository's `trained_model` by `convert_gcn.py`, which needs PyTorch.

RASA and POP need gurobipy and a Gurobi licence of your own. Hu et al. and K8s+ need neither.

```bash
python baselines/run_rasa.py --alg rasa --inst $W/data/instances/M3.json --T 60 --seed 300 --threads 8 --out $W/rasa_test     # or --alg pop
python baselines/run_repo.py --alg k8splus --inst $W/data/instances/M3.json --out $W/rasa_test                             # or --alg applsci19 (Hu et al.)
```

`run_rasa.py` and `run_repo.py` check and score each placement with `mexa/core.py`. A placement that leaves containers without a machine is infeasible and scores 0 in the paper. `run_rasa.py` writes the output of RASA or POP to a `.log` file next to the result, without the lines about the Gurobi licence.

## Environment

Python 3.11, NumPy 2.4.6, gurobipy 12.0.3. The repository was tested by its authors on Python 3.7, NumPy 1.23.4,
gurobipy 9.5.1, torch 1.11 and dgl 0.9.

## Changes in the patch

1. `source_code/algorithm_selection/gcn/classifier.py`: the graph neural network that selects RASA's solver for a
   sub-problem is evaluated in NumPy instead of PyTorch and DGL. The trained weights of the repository are converted once,
   unchanged, by `convert_gcn.py`. The forward pass follows the repository's model: GraphConv(3, 256), ReLU,
   GraphConv(256, 256), ReLU, mean over the nodes, Linear(256, 2), with DGL's defaults and one self-loop per node.
   Checked against the original model under PyTorch and DGL (`selector_check/`): the same solver on
   all 240 sub-problems of M1 to M4 over 20 seeds, and the same placement on M1.
2. `.../scheduler_column_generation/initilal_solution/heuristic/initial_column_generation.py`: `import math` added, which
   gurobipy 12 no longer exports through `from gurobipy import *`.
3. `.../scheduler_column_generation/column_generation_one_iteration.py`: a pricing problem that ends at its time limit
   (0.125 s, the repository's value) without a feasible solution returns no new column instead of stopping the program.
4. `baselines/POP/MIP_model.py`: a part of POP whose MIP ends at the time limit without a feasible solution places nothing,
   and its containers go to the repository's first-fit step, instead of stopping the program.
5. `source_code/OurSol_workflow_controller.py`, `baselines/POP/POP_workflow_controller.py`: timing only. The wall and CPU
   times after reading the instance and after the last container is placed are written to a file.

## Settings

- `ours_driver.py` seeds Python's `random` and NumPy with the seed of the run and sets Gurobi's `Threads` (8) and `Seed`
  for all models before the instance is read. The repository sets neither.
- RASA: `max_time` = the budget, solver chosen by the network, as in the repository. POP: `max_time` = the budget, 4 parts,
  the value of the repository's experiment scripts.

## Check of the network

`selector_check/` compares the NumPy network with the original one. The second step needs another Python environment with the repository's PyTorch and DGL (we used Python 3.10, PyTorch 1.11.0, DGL 0.9.0, NumPy 1.23.4), called `$DGL_PYTHON` here.

```bash
S=baselines/rasa/selector_check; mkdir -p $W/selector/dump
python $S/rasa_check_dump.py $W/data/rasa_repo $W/data/instances/M1.json 20 $W/selector/dump/dump_M1_s20.json                 # inputs of the network; repeat for other instances and seeds
DGLBACKEND=pytorch $DGL_PYTHON $S/rasa_check_score.py orig $W/data/rasa_repo $W/selector/orig.json $W/selector/dump/*.json    # original network
python $S/rasa_check_score.py ours $W/data/rasa_repo_patched $W/selector/ours.json $W/selector/dump/*.json                    # NumPy network
python $S/rasa_check_compare.py $W/selector/orig.json $W/selector/ours.json $W/selector/dump                                  # differences
```

The whole of RASA with either network, on eight cores (both environments need gurobipy). The first run uses a copy with every change of the patch except the NumPy network:

```bash
S=baselines/rasa/selector_check; G=source_code/algorithm_selection/gcn/classifier.py; R="--alg rasa --inst $W/data/instances/M1.json --T 60 --seed 20 --tag r1"
cp -r $W/data/rasa_repo_patched $W/data/rasa_repo_original_network && cp $W/data/rasa_repo/$G $W/data/rasa_repo_original_network/$G
DGLBACKEND=pytorch python $S/rasa_check_e2e.py $W/data/rasa_repo_original_network $DGL_PYTHON $R --out $W/selector/e2e/orig
python $S/rasa_check_e2e.py $W/data/rasa_repo_patched $(command -v python) $R --out $W/selector/e2e/ours
python $S/rasa_check_e2e_summ.py $W/selector/e2e                  # both runs side by side, read from their .json and .log files
```
