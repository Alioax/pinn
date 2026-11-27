# -*- coding: utf-8 -*-
"""
eval_12times.py
===============

Same scoring as eval_operator_across_zonations.py (Eq. 19 at the reference positions),
but with the mean over all 12 output times of the reference files (100, 200, ..., 1200 d),
as in results/eval_paper_12times. Takes the same arguments.

Run (from this folder):
    python eval_12times.py --exp-dirs results/exp_C_maximin_N500 --out-dir results/eval_x
"""
import numpy as np

import eval_operator_across_zonations as EV

EV.COMSOL_TIMES = np.arange(100.0, 1201.0, 100.0)

if __name__ == "__main__":
    EV.main()
