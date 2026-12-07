"""Paired tests for Figs 3a-c (31 datasets, axial point scheme for all volumetric methods).

Input: the merged main result summaries (137+139 merged into one dataset per image by merge_shared_image_datasets.py):
dice_summary.csv (static boxes) and dice_summary_interactive.csv (point refinement, per dataset). Tests: two-sided
paired Wilcoxon signed-rank over the dataset-level values, Holm-corrected across the baselines of each comparison.

    python analysis/statistics.py [MERGED_MAIN_DIR]   (default: output/merged/main, written by reproduce.py)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'output' / 'merged' / 'main'
IT = [f'iter_{i}' for i in range(11)]
A = 'point__interactive__3d__axial__axial_error__10steps'
TWO_D = 'point__interactive__2d_slice_wise__axial__axial_error__10steps'
POINT = {**{m: TWO_D for m in ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt']},
         'sam2video': A, 'medsam2': A, 'sammed3d': A, 'vista3d': A, 'usam2_t': A, 'nninteractive': A,
         'segvol': 'point__interactive__3d__axial__axial_fn_error__10steps'}
BOX = {**{m: 'box__static__2d_per_slice__3d__interpolation_1parts'
          for m in ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt', 'medsam']},
       'sam2video': 'box__static__3d_single_slice__axial', 'medsam2': 'box__static__3d_single_slice__axial',
       'usam2_t': 'box__static__3d_single_slice__axial', 'nninteractive': 'box__static__3d_single_slice__axial',
       'segvol': 'box__static__3d__3d'}


def holm(ps):
    o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * ps[i]); adj[i] = min(1.0, run)
    return adj


def report(title, nn, base):
    res = []
    for name, y in base.items():
        common = nn.index.intersection(y.index)
        x, yy = nn.loc[common].values, y.loc[common].values
        p = wilcoxon(x, yy).pvalue
        res.append((name, int((x > yy).sum()), int((x < yy).sum()), len(common), float(np.mean(x - yy)), p))
    adj = holm(np.array([r[5] for r in res]))
    print(f'-- {title}')
    for (n, w, l, k, md, p), pa in sorted(zip(res, adj), key=lambda t: t[1]):
        print(f'   vs {n:16s} nnI higher {w:2d}/{k} lower {l:2d}  mean diff {md:+6.2f} pp  p={p:.2g}  Holm p={pa:.2g}')
    print(f'   max Holm p = {max(adj):.2g}')
    return adj


inter = pd.read_csv(D / 'dice_summary_interactive.csv')
curves = {m: inter[(inter.model == m) & (inter.strategy == s)].set_index('dataset')[IT] * 100 for m, s in POINT.items()}
for m, c in curves.items():
    assert len(c) == 31, (m, len(c))
nn = curves.pop('nninteractive')
print('n datasets:', len(nn))
means = pd.DataFrame({'nninteractive': nn.mean(), **{m: c.mean() for m, c in curves.items()}})
print('per-step means (31 datasets):'); print(means.T.round(2).to_string())
lead = means.drop(columns='nninteractive').max(axis=1)
print('nnInteractive highest mean at steps:', [i for i in range(11) if means['nninteractive'].iloc[i] > lead.iloc[i]])
report('single point (step 0)', nn.iter_0, {m: c.iter_0 for m, c in curves.items()})
report('AUC (mean of steps 0-10)', nn.mean(axis=1), {m: c.mean(axis=1) for m, c in curves.items()})
report('final step (10)', nn.iter_10, {m: c.iter_10 for m, c in curves.items()})
s0 = pd.DataFrame({'nninteractive': nn.iter_0, **{m: c.iter_0 for m, c in curves.items()}})
print('single-point wins:', int((s0.idxmax(axis=1) == 'nninteractive').sum()), 'of', len(s0))

st = pd.read_csv(D / 'dice_summary.csv')
dcols = [c for c in st.columns if c.startswith('Dataset')]
box = {m: st[(st.model == m) & (st.strategy == s)][dcols].iloc[0] * 100 for m, s in BOX.items()}
nb = box.pop('nninteractive')
print('single 2D box means:', {m: round(float(v.mean()), 2) for m, v in {'nninteractive': nb, **box}.items()})
report('single box (nnInteractive one axial 2D box)', nb, box)
