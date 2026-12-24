"""Run one RASA end-to-end through run_rasa.py (same timing, rescoring with core.py and
feasibility check), but with a chosen repo copy and child Python, and the logging driver rasa_check_driver.py.

usage: python rasa_check_e2e.py REPO CHILD_PYTHON  <run_rasa.py arguments...>
  original network: REPO = copy with all our changes except classifier.py, CHILD_PYTHON = an environment with PyTorch, DGL and gurobipy
  our version:      REPO = $W/data/rasa_repo_patched, CHILD_PYTHON = the environment of requirements.txt with gurobipy
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import run_rasa

repo, child_py = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
run_rasa.REPO = repo
run_rasa.DRIVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rasa_check_driver.py')
sys.executable = child_py  # run_rasa builds the child command from sys.executable
run_rasa.main(sys.argv[3:])
