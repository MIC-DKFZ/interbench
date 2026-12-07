"""µSAM2 comparison on its 19 microscopy test sets (Suppl. Note 4 / Suppl. Fig. 9), per-case aggregation.

Rule: Dice per object -> mean over the objects of each image (case) -> mean over images -> mean over datasets.
"Recommended" µSAM2 = organelle model on its structure (EM mito: usam2_s_em_mito; EM nuclei: usam2_s_em_nuclei), else
the general-purpose model (t or l). The organelle models alone are summarised on their own structure only.
Initial prompt: a point or a 2D box, then ten corrective points. µSAM2 also with a positive and a negative point per
correction (point_pair, five steps, Suppl. Note 4): step j has 1 + 2j points, and its columns s6..s10 are empty.

Input: per-object Dice (results/microscopy_objects.tsv.gz, written by `interbench objects`; columns model, dataset,
strategy, iter, case, label_id, dice). Output: microscopy_per_dataset.tsv, microscopy_curves.tsv and microscopy_note4.txt
(the paired-point run and the recovery of poorly started objects quoted in Suppl. Note 4).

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
curves['auc'] = curves[STEPS].mean(axis=1)  # paired points: mean over s0..s5
curves.to_csv(OUT / 'microscopy_curves.tsv', sep='\t', index=False, float_format='%.4f')
show = curves[curves.scope == 'all'].copy()
print(show[['model', 'prompt', 'n_datasets', 's0', 's1', 's2', 's3', 's5', 's10', 'auc']].round(3).to_string(index=False))

# Suppl. Note 4: paired points against single points at the same number of points (step 5 of the pairs, step 10 of the
# single points, 11 points each), and the objects whose first point scored below 50 % that end above 80 % after ten
# corrective points (all objects of the 19 datasets pooled; recommended µSAM2 model per dataset as above).
a = curves[curves.scope == 'all'].set_index(['model', 'prompt'])
lines = [f'{m}: paired points {a.loc[(m, "pair"), "s5"] * 100:.1f} %, single points {a.loc[(m, "point"), "s10"] * 100:.1f} %'
         for m in ['usam2_t', 'usam2_l', 'rec_t']]
point = e[e.prompt == 'point']
for label, model_for in [('nninteractive', lambda d: 'nninteractive'), ('rec_t', lambda d: SPEC.get(GROUP[d], 'usam2_t'))]:
    obj = pd.concat([point[(point.model == model_for(d)) & (point.dataset == d)]
                     .pivot_table(index=['dataset', 'case', 'label_id'], columns='iter', values='dice') for d in sorted(GROUP)])
    low = obj[obj[0] < 0.5]
    lines.append(f'{label}: {len(low)} objects below 50 % after the first point, {(low[10] > 0.8).mean() * 100:.1f} % of them '
                 f'above 80 % after ten corrections')
(OUT / 'microscopy_note4.txt').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
