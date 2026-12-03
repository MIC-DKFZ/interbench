"""µSAM2 comparison on its 19 out-of-domain microscopy test sets (Suppl. Note 4 / Suppl. Fig. 9), per-case aggregation.

Rule: Dice per object -> mean over the objects of each image (case) -> mean over images -> mean over datasets.
"Recommended" µSAM2 = organelle model on its structure (EM mito: usam2_s_em_mito; EM nuclei: usam2_s_em_nuclei), else
the general-purpose model (t or l). The organelle models alone are summarised on their own structure only.
µSAM2 also with paired clicks (point_pair, 5 steps): step j has 1 + 2j clicks; its columns s6..s10 are empty.

Input: per-object Dice (results/microscopy_objects.tsv.gz, written by `interbench objects`; columns model, dataset,
strategy, iter, case, label_id, dice). Output: microscopy_per_dataset.tsv and microscopy_curves.tsv.

    python analysis/microscopy_per_case.py [--objects TABLE] [--out DIR]
"""
import argparse
from pathlib import Path

import pandas as pd

PAPER_DIR = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--objects", type=Path, default=PAPER_DIR / "results" / "microscopy_objects.tsv.gz")
parser.add_argument("--out", type=Path, default=PAPER_DIR / "output" / "analysis")
args = parser.parse_args()
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = {'LM cells': [355, 360, 361], 'LM nuclei': [362, 365], 'EM neurites': [366, 378, 381, 386],
          'EM mito': [399, 410, 411, 447], 'EM nuclei': [371, 428, 429, 440, 441, 442]}
GROUP = {d: g for g, ds in GROUPS.items() for d in ds}
assert len(GROUP) == 19
PROMPT = {'point__interactive__3d__axial__axial_error__10steps': 'point',
          'box_point__interactive__3d_single_slice__axial__axial_error__10steps': 'box',
          'lasso_point__interactive__3d_single_slice__axial__axial_error__10steps': 'lasso',
          'point_pair__interactive__3d__axial__axial_error__5steps': 'pair'}
GENERAL = ['nninteractive', 'nninteractive_v1', 'usam2_t', 'usam2_l']
SPEC = {'EM mito': 'usam2_s_em_mito', 'EM nuclei': 'usam2_s_em_nuclei'}
STEPS = [f's{i}' for i in range(11)]

e = pd.read_csv(args.objects, sep='\t')
e = e[e.strategy.isin(PROMPT) & e.dataset.isin(GROUP)].copy()
e['prompt'] = e.strategy.map(PROMPT)

# per-case means, then per-dataset means (steps as columns)
case = e.groupby(['model', 'prompt', 'dataset', 'iter', 'case']).dice.mean().reset_index()
ds = case.groupby(['model', 'prompt', 'dataset', 'iter']).dice.mean().unstack('iter')
ds.columns = [f's{i}' for i in ds.columns]
ds = ds.reindex(columns=STEPS)
n_objects = e[e.iter == 0].groupby(['model', 'prompt', 'dataset']).size()
for (m, p, d), n in n_objects.items():  # every model sees the same objects of a dataset
    assert n == n_objects.xs(d, level='dataset').iloc[0], (m, p, d)
for m in GENERAL:
    for p in PROMPT.values():
        for d in GROUP:
            assert ((m, p, d) in ds.index) == (p != 'pair' or m.startswith('usam2')), (m, p, d)

# recommended variants: per dataset the specialist on its structure, else the general model
rows = []
for base in ['usam2_t', 'usam2_l']:
    for p in PROMPT.values():
        for d in sorted(GROUP):
            src = SPEC.get(GROUP[d], base)
            assert (src, p, d) in ds.index, ('missing', src, p, d)
            rows.append(((f'rec_{base[-1]}', p, d), ds.loc[(src, p, d)]))
rec = pd.DataFrame([r for _, r in rows], index=pd.MultiIndex.from_tuples([k for k, _ in rows], names=['model', 'prompt', 'dataset']))
per_dataset = pd.concat([ds, rec]).reset_index()
per_dataset['group'] = per_dataset.dataset.map(GROUP)
per_dataset.to_csv(OUT / 'microscopy_per_dataset.tsv', sep='\t', index=False, float_format='%.4f')

# means over the datasets of each structure group and over all of them (organelle models alone: their group only)
out = []
for (m, p), sub in per_dataset.groupby(['model', 'prompt']):
    for g, gs in sub.groupby('group'):
        out.append((m, p, g, len(gs), *gs[STEPS].mean().values))
    if len(sub) == len(GROUP):
        out.append((m, p, 'all', len(sub), *sub[STEPS].mean().values))
curves = pd.DataFrame(out, columns=['model', 'prompt', 'scope', 'n_datasets', *STEPS])
curves['auc'] = curves[STEPS].mean(axis=1)  # paired clicks: mean over s0..s5
curves.to_csv(OUT / 'microscopy_curves.tsv', sep='\t', index=False, float_format='%.4f')
show = curves[curves.scope == 'all'].copy()
print(show[['model', 'prompt', 'n_datasets', 's0', 's1', 's2', 's3', 's5', 's10', 'auc']].round(3).to_string(index=False))
