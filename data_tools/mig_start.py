"""Changed instances of the re-placement study from the 60-s placements of MEXA (main runs, seeds 300-304):
the scale-outs of the paper (P1), and drains with replacement machines (P2) that the paper does not use.
Links these placements into the layout mig_make.py reads, then runs it for the five base seeds."""
import os, sys, glob
W = os.environ.get('W') or sys.exit('set W to the absolute path of the work directory, see data_tools/DATA.md')
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'mexa'))
B = W + '/data/replacement_base'
for sub, i in (('F1', 'M2'), ('F3', 'F21_1'), ('F4', 'H22_1')):
    os.makedirs(B + '/' + sub, exist_ok=True)
    for s in range(300, 305):
        src = glob.glob(W + '/runs/V_%s_traffic_%d/solve/%s_hyb_greedy_T60_P8_s%d.json' % (i, s, i, s)); assert len(src) == 1
        for ext in ('.json', '.npz'):
            d = B + '/%s/%s_hyb_greedy_T60_P8_s%d_ours%s' % (sub, i, s, ext)
            if not os.path.exists(d): os.symlink(src[0][:-5] + ext, d)
import mig_common as MC
assert MC.BASE == B and MC.DATA == W + '/data/replacement', (MC.BASE, MC.DATA)
MC.SEEDS = (300, 301, 302, 303, 304)
os.makedirs(MC.DATA, exist_ok=True)
import mig_make
sys.argv = ['mig_make.py']
mig_make.main()
