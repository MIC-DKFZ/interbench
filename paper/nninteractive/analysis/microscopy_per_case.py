"""µSAM2 comparison on its 21 out-of-domain microscopy test sets (Suppl. Note 4 / Suppl. Fig. 9), per-case aggregation.

Rule: Dice per object -> mean over the objects of each image (case) -> mean over images -> mean over datasets.
416 and 433 (the same EM volumes, mitochondria / nuclei) stay separate in their structure groups and are pooled per
image (objects of both datasets on the same case averaged together) where all 21 are summarized (20 units).
"Recommended" µSAM2 = organelle model on its structure (EM mito: usam2_s_em_mito; EM nuclei: usam2_s_em_nuclei), else
the general-purpose model (t or l).

Input: per-object Dice (results/microscopy_objects.tsv.gz, written by `interbench objects`; columns model, dataset,
strategy, iter, case, label_id, dice). Output: micro21_per_dataset_percase.tsv and micro21_curves_percase.tsv.

    python analysis/microscopy_per_case.py [--objects TABLE] [--out DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PAPER_DIR = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("--objects", type=Path, default=PAPER_DIR / "results" / "microscopy_objects.tsv.gz")
parser.add_argument("--out", type=Path, default=PAPER_DIR / "output" / "analysis")
args = parser.parse_args()
SRC = args.objects
OUT = args.out
OUT.mkdir(parents=True, exist_ok=True)
GROUP = {355: 'LM cells', 360: 'LM cells', 361: 'LM cells', 362: 'LM nuclei', 365: 'LM nuclei',
         366: 'EM neurites', 378: 'EM neurites', 381: 'EM neurites', 384: 'EM neurites', 386: 'EM neurites',
         399: 'EM mito', 410: 'EM mito', 411: 'EM mito', 416: 'EM mito', 426: 'EM mito',
         371: 'EM nuclei', 418: 'EM nuclei', 427: 'EM nuclei', 428: 'EM nuclei', 429: 'EM nuclei', 433: 'EM nuclei'}
PROMPT = {'point__interactive__3d__axial__axial_error__10steps': 'point',
          'box_point__interactive__3d_single_slice__axial__axial_error__10steps': 'box',
          'lasso_point__interactive__3d_single_slice__axial__axial_error__10steps': 'lasso'}
SPEC = {'EM mito': 'usam2_s_em_mito', 'EM nuclei': 'usam2_s_em_nuclei'}

e = pd.read_csv(SRC, sep='\t')
e = e[e.strategy.isin(PROMPT)].copy()
e['prompt'] = e.strategy.map(PROMPT)

# per-case means, then per-dataset means (steps as columns)
case = e.groupby(['model', 'prompt', 'dataset', 'iter', 'case']).dice.mean().reset_index()
ds = case.groupby(['model', 'prompt', 'dataset', 'iter']).dice.mean().unstack('iter')
ds.columns = [f's{i}' for i in ds.columns]
# pooled 416+433 per image
pool = e[e.dataset.isin([416, 433])].groupby(['model', 'prompt', 'iter', 'case']).dice.mean().reset_index()
pool = pool.groupby(['model', 'prompt', 'iter']).dice.mean().unstack('iter')
pool.columns = [f's{i}' for i in pool.columns]

# recommended variants: per dataset the specialist on its structure, else the general model
rows = []
for base in ['usam2_t', 'usam2_l']:
    for (m, p, d), r in ds.iterrows():
        if m != base:
            continue
        g = GROUP[d]
        src = SPEC.get(g, base)
        rr = ds.loc[(src, p, d)] if (src, p, d) in ds.index else None
        if rr is None:
            raise SystemExit(f'missing {src} {p} {d}')
        rows.append(((f'rec_{base[-1]}', p, d), rr))
rec = pd.DataFrame([r for _, r in rows], index=pd.MultiIndex.from_tuples([k for k, _ in rows], names=['model', 'prompt', 'dataset']))
ds_all = pd.concat([ds, rec])
STEPS = [f's{i}' for i in range(11)]
per_dataset = ds_all.reset_index()
per_dataset['group'] = per_dataset.dataset.map(GROUP)
per_dataset.to_csv(OUT / 'micro21_per_dataset_percase.tsv', sep='\t', index=False, float_format='%.4f')

# group means (416 and 433 separate) and all-20-unit means (416+433 pooled per image, or averaged for rec_*)
out = []
for (m, p), sub in per_dataset.groupby(['model', 'prompt']):
    for g, gs in sub.groupby('group'):
        out.append((m, p, g, len(gs), *gs[STEPS].mean().values))
    units = sub[~sub.dataset.isin([416, 433])].set_index('dataset')[STEPS]
    if m.startswith('rec_'):  # recommended: 416 objects from the mito specialist, 433 objects from the nuclei specialist
        objs = pd.concat([e[(e.model == SPEC['EM mito']) & (e.prompt == p) & (e.dataset == 416)],
                          e[(e.model == SPEC['EM nuclei']) & (e.prompt == p) & (e.dataset == 433)]])
        pc = objs.groupby(['iter', 'case']).dice.mean().reset_index().groupby('iter').dice.mean()
        merged = pd.Series(pc.values, index=[f's{i}' for i in pc.index])[STEPS]
    else:
        merged = pool.loc[(m, p)][STEPS]
    allm = pd.concat([units, merged.to_frame().T]).mean()
    out.append((m, p, 'all 21 (20 units)', len(units) + 1, *allm.values))
curves = pd.DataFrame(out, columns=['model', 'prompt', 'scope', 'n_units', *STEPS])
curves['auc'] = curves[STEPS].mean(axis=1)
curves.to_csv(OUT / 'micro21_curves_percase.tsv', sep='\t', index=False, float_format='%.4f')
show = curves[curves.scope == 'all 21 (20 units)'].copy()
print(show[['model', 'prompt', 'n_units', 's0', 's1', 's2', 's3', 's10', 'auc']].round(3).to_string(index=False))
