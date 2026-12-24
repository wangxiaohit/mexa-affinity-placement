"""Names of the options that each method reads. run.py checks --opts, and run_gb.py --params, before the clock starts: a misspelt name stops the
run with a message instead of leaving the default in place."""
import json, os, sys

_SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'm_clsv.py'), encoding='utf-8').read()
CONTROLS = "'sync'" in _SRC          # the files of parallel_controls/ are in place (run_study.py --study parallel)
KERNEL = set('acc chi0 tf L pu rl kp kq ku ncal traffic randhost fixed end'.split()) | ({'svc'} if CONTROLS else set())
PHASE1 = KERNEL | {'par'}
PHASE2 = set('''echo recipes table max_recipes table_max newq_max drop_after cool slice cap_frac start span_v span_opts max_pairs
 fill fill_n hc_core mip tmatch tsample bd_share bd_adaptive bd_kappa bd_min bd_max bd_tau bd_warm bd_amin bd_rtot bd_tol bd_shapes bd_pairs
 bd_apply bd_rset bd_ritems bd_cool bd_cool_low bd_decay bd_zmax bd_nbmax bd_probe'''.split())
MEXA = {'phi', 'cls', 'taps'}
KNOWN = dict(lns=set(), none=set(), hyb=MEXA, hyba=MEXA, hybv=MEXA | {'variant'}, cls=KERNEL, clsv=PHASE1,
             ref=PHASE2, echx=PHASE2, echo=PHASE2, bundle=PHASE2,
             miginc=KERNEL | {'x0', 'mu'}, miginc2=KERNEL | {'x0', 'mu', 'phi'}, miglns={'x0', 'mu'}, migp2={'x0', 'mu'},
             gb_ga=set('pop pc pm pmL tour elite pert pnb'.split()), gb_pso=set('n w0 w1 c1 c2 turb pert pnb vmin'.split()))


def known(given, names, where):
    """Stops the run if given is not a dictionary or holds a name that is not in names."""
    if not isinstance(given, dict): sys.exit('%s must be a JSON object {"name": value, ...}' % where)
    bad = sorted(set(given) - set(names))
    if bad: sys.exit('unknown option in %s: %s\nknown names: %s' % (where, ', '.join(bad), ', '.join(sorted(names)) or 'none'))


def check(method, text, flag='--opts'):
    """text: the JSON of the command line."""
    try: o = json.loads(text)
    except ValueError as e: sys.exit('%s is not valid JSON (%s): %s' % (flag, e, text))
    if method not in KNOWN: return
    known(o, KNOWN[method], '%s of method %s' % (flag, method))
    for k, names in (('cls', PHASE1), ('taps', PHASE2 | {'nosweep'})):
        if k in o: known(o[k], names, '%s, "%s" of method %s' % (flag, k, method))
    par, ways = (o.get('cls') or o).get('par', 'part'), ('part', 'indep') + (('sync',) if CONTROLS else ())
    if par not in ways: sys.exit('unknown value of "par": %s; known: %s' % (par, ', '.join(ways)))
