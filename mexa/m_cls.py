"""run.py hook for Phase 1 alone (cls_kern.py), the variant "Phase 1 only" of the ablation.

usage: python run.py --method cls --P 8 --start greedy --inst PATH --T 60 --seed S --opts '{...}' --out DIR
The greedy start (greedy.greedy with the run's seed, as for every other method) is built by run.py inside the budget.
Returned: the best placement found (checkpoints = best at each checkpoint time). Core-seconds charged by run.py =
construction CPU + cpu_lns, and cpu_lns = master search CPU + final process_time of every worker.
"""
import cls_kern


class _Best:
    """Minimal stand-in for core.State: run.py only calls .coo() on the returned placement."""

    def __init__(self, coo):
        self._coo = coo

    def coo(self):
        return self._coo


def run(I, st, val, T, P=1, seed=0, t_start=None, checkpoints=(), opts=None, k=None, sub_tl=None):
    coo, best_val, stats = cls_kern.run_cls(I, st, val, T, P, seed, t_start, checkpoints, opts or {})
    return _Best(coo), best_val, stats
