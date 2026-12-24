"""run.py wrapper for re-placement with both phases: registers mig_inc2 as run.py method 'miginc2', runs run.main with
the given arguments unchanged, then writes <result>_mig.json with mig_score (label 'miginc2').
usage: python mig_run2.py <run.py arguments> --method miginc2 --k 2 --sub_tl 2 --opts '{"x0": "...", "mu": 1}' ...
"""
import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mig_inc2
sys.modules['m_miginc2'] = mig_inc2
import run
import mig_score
from mig_run import result_path

if __name__ == '__main__':
    argv = sys.argv[1:]
    run.main(argv)
    mig_score.score(result_path(argv))
