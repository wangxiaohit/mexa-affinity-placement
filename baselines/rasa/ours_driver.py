"""[ours] Child-process entry used by run_rasa.py. Runs one repo controller (RASA or POP)
with fixed seeds and Gurobi defaults set on the default environment (one Gurobi environment per run).

usage: python ours_driver.py rasa|pop INPUT.json SCHEDULE_OUT.json T SEED THREADS [PART_NUM]
"""
import os, sys, random
import numpy as np

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, REPO)

alg, inp, outp, T, seed, threads = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
part_num = int(sys.argv[7]) if len(sys.argv) > 7 else 4
random.seed(seed)
np.random.seed(seed)

import gurobipy as gp
# Default environment = the only Gurobi environment of this process (all repo Model() calls use it).
# Started before the instance is read, so licence start-up is not charged to the budget.
gp.setParam("Threads", threads)
gp.setParam("Seed", seed)

if alg == "rasa":
    from source_code.OurSol_workflow_controller import OurSol_workflow_controller
    OurSol_workflow_controller(inp, outp, max_time=T, method_in=None, print_flag="1")
elif alg == "pop":
    from baselines.POP.POP_workflow_controller import POP_workflow_controller
    POP_workflow_controller(inp, outp, max_time=T, part_num=part_num, print_flag="1")
else:
    raise SystemExit("unknown alg " + alg)
