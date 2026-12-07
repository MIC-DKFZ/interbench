"""Supplementary figures drawn directly at their final 180 mm size.

  strat     Suppl. Fig. 1: point refinement of all methods by image type (human CT, MRI, microscopy, other),
            plus nnInteractive with a lasso followed by scribbles. Source: the merged result summaries
            (137+139 per image), the same runs as Fig. 3c/3d.
  musam2    Suppl. Fig. 9: comparison with µSAM2 on its 19 test sets (per-case aggregation), an initial point or 2D
            box and ten corrective points. Source: microscopy_curves.tsv, written by ../analysis/microscopy_per_case.py.
  prerel    Suppl. Fig. 10: released vs pre-release nnInteractive on the 31 evaluation datasets.

Usage: python supplementary_figures.py [strat] [musam2] [prerel]   (writes PDF + PNG + CSV into OUTPUT_DIR/<name>/)
Colours and the method order come from config.py.
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402
from config import MODEL_COLORS_HYBRID as COL, MODEL_DISPLAY, OUTPUT_DIR, PAPER_DIR, PROMPTING_STYLE_COLORS, \
    RESULTS_DIR  # noqa: E402

EXPORT = OUTPUT_DIR
MERGED = RESULTS_DIR
MICRO = Path(os.environ.get("INTERBENCH_PAPER_ANALYSIS", PAPER_DIR / "output" / "analysis")) / "microscopy_curves.tsv"
IT = [f'iter_{i}' for i in range(11)]
MM = 1 / 25.4
W = 180 * MM

A = 'point__interactive__3d__axial__axial_error__10steps'
TWO_D_PT = 'point__interactive__2d_slice_wise__axial__axial_error__10steps'
POINT = {**{m: TWO_D_PT for m in ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt']},
         'sam2video': A, 'medsam2': A, 'sammed3d': A, 'vista3d': A, 'usam2_t': A, 'nninteractive': A,
         'segvol': 'point__interactive__3d__axial__axial_fn_error__10steps'}
TWO_D = ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt']
THREE_D = ['sam2video', 'medsam2', 'sammed3d', 'segvol', 'vista3d', 'usam2_t', 'nninteractive']
LS = 'lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps'
LS_COLOR = PROMPTING_STYLE_COLORS['Lasso + scribble']

GROUPS = [('Human CT', [96, 137, 138, 140, 164, 285, 288, 294, 297, 331, 332]),
          ('MRI', [204, 258, 268, 275, 276, 291, 293, 342]),
          ('Microscopy', [355, 361, 362, 378, 399, 410]),
          ('PET, ultrasound, micro-CT and pig CT', [81, 330, 336, 341, 435, 751])]

FS_TICK, FS_LABEL, FS_TITLE, FS_LEG = 6.0, 6.5, 7.0, 6.2
LW, LW_2D, MS = 1.0, 0.9, 2.2


def setup():
    plt.rcParams.update(style.rcparams())
    plt.rcParams.update({'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                         'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.labelsize': FS_TICK,
                         'ytick.labelsize': FS_TICK, 'axes.labelsize': FS_LABEL})


def axis(ax):
    ax.set_facecolor('white')
    ax.grid(axis='y', color='#D4D4D4', linewidth=0.45)
    ax.grid(axis='x', visible=False)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color('#333333')
    ax.tick_params(colors='#222222', pad=1.5)
    ax.set_xlim(-0.3, 10.3)
    ax.set_xticks(range(0, 11, 2))
    ax.set_axisbelow(True)


def export(fig, name, tables):
    folder = EXPORT / name
    folder.mkdir(parents=True, exist_ok=True)
    for suffix, t in tables.items():
        t.to_csv(folder / f'{name}{suffix}.csv', index=False, float_format='%.4f')
    fig.savefig(folder / f'{name}.pdf')
    fig.savefig(folder / f'{name}.png', dpi=600)
    plt.close(fig)
    print(folder / f'{name}.pdf')


def ds_id(s):
    return int(str(s)[-3:])


# --------------------------------------------------------------------------------------------------- Suppl. Fig. 1
def fig_strat():
    main = pd.read_csv(MERGED / 'main' / 'dice_summary_interactive.csv')
    types = pd.read_csv(MERGED / 'iteration_types' / 'dice_summary_interactive.csv')
    main['id'] = main.dataset.map(ds_id)
    types['id'] = types.dataset.map(ds_id)
    assert sum(len(g) for _, g in GROUPS) == 31 and len({i for _, g in GROUPS for i in g}) == 31
    rows = []
    for gname, ids in GROUPS:
        for m, s in POINT.items():
            d = main[(main.model == m) & (main.strategy == s) & main.id.isin(ids)]
            assert len(d) == len(ids), (m, gname, len(d))
            rows.append((gname, len(ids), m, s, *(d[IT].mean() * 100)))
        d = types[(types.model == 'nninteractive') & (types.strategy == LS) & types.id.isin(ids)]
        assert len(d) == len(ids)
        rows.append((gname, len(ids), 'nninteractive_lasso_scribble', LS, *(d[IT].mean() * 100)))
    t = pd.DataFrame(rows, columns=['group', 'n_datasets', 'model', 'strategy', *IT])
    t['auc'] = t[IT].mean(axis=1)

    setup()
    fig = plt.figure(figsize=(W, 128 * MM))
    gs = fig.add_gridspec(2, 2, left=0.07, right=0.985, top=0.855, bottom=0.075, hspace=0.38, wspace=0.16)
    x = np.arange(11)
    for k, (gname, ids) in enumerate(GROUPS):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        axis(ax)
        sub = t[t.group == gname].set_index('model')
        for m in TWO_D:
            ax.plot(x, sub.loc[m, IT], color=COL[m], lw=LW_2D, ls=(0, (1.2, 1.4)), marker='o', ms=1.4,
                    alpha=0.85, zorder=2, dash_capstyle='round')
        for m in THREE_D:
            ax.plot(x, sub.loc[m, IT], color=COL[m], lw=LW * (1.25 if m == 'nninteractive' else 1), marker='o',
                    ms=MS, zorder=5 if m == 'nninteractive' else 3)
        ax.plot(x, sub.loc['nninteractive_lasso_scribble', IT], color=LS_COLOR, lw=LW * 1.25, marker='D',
                ms=MS * 0.9, zorder=6)
        lo = float(sub[IT].min().min())
        ax.set_ylim(max(0, np.floor(lo / 10) * 10 - 2), 100)
        ax.set_yticks(np.arange(0, 101, 20 if lo < 40 else 10))
        ax.text(-0.005, 1.03, f'{"abcd"[k]}', transform=ax.transAxes, fontsize=FS_TITLE, fontweight='bold',
                va='bottom', ha='left')
        ax.text(0.03, 1.03, f'{gname} ($n$ = {len(ids)})', transform=ax.transAxes, fontsize=FS_TITLE,
                fontweight='bold', va='bottom', ha='left')
        if k // 2 == 1:
            ax.set_xlabel('Refinement step', labelpad=2)
        if k % 2 == 0:
            ax.set_ylabel('Mean Dice score (%)', labelpad=2)
    # legend band: 2D methods, volumetric methods, nnInteractive lasso + scribbles
    h2 = [Line2D([0], [0], color=COL[m], lw=LW_2D, ls=(0, (1.2, 1.4)), marker='o', ms=1.6, label=MODEL_DISPLAY[m])
          for m in TWO_D]
    h3 = [Line2D([0], [0], color=COL[m], lw=LW, marker='o', ms=MS, label=MODEL_DISPLAY[m]) for m in THREE_D]
    hl = [Line2D([0], [0], color=LS_COLOR, lw=LW * 1.25, marker='D', ms=MS * 0.9,
                 label='nnInteractive, lasso + scribbles')]
    leg_ax = fig.add_axes([0.07, 0.895, 0.915, 0.095])
    leg_ax.axis('off')
    common = dict(frameon=False, fontsize=FS_LEG, handlelength=2.6, handletextpad=0.5, columnspacing=1.1,
                  labelspacing=0.35, borderaxespad=0)
    l1 = leg_ax.legend(handles=h2, ncol=2, loc='upper left', bbox_to_anchor=(0.085, 1.0), **common)
    leg_ax.add_artist(l1)
    l2 = leg_ax.legend(handles=h3 + hl, ncol=3, loc='upper left', bbox_to_anchor=(0.435, 1.0), **common)
    leg_ax.text(0.0, 0.78, '2D methods,\none point per\ntarget slice', fontsize=FS_LEG, fontweight='bold',
                transform=leg_ax.transAxes, va='center', linespacing=1.1)
    leg_ax.text(0.345, 0.78, 'Volumetric\nmethods, one\npoint per step', fontsize=FS_LEG, fontweight='bold',
                transform=leg_ax.transAxes, va='center', linespacing=1.1)
    export(fig, 'SuppFig1_by_image_type', {'_curves': t})
    return t


# --------------------------------------------------------------------------------------------------- Suppl. Fig. 9
MU_LINES = [('nninteractive', 'nnInteractive, released', COL['nninteractive'], '-', 'o'),
            ('nninteractive_v1', 'nnInteractive, pre-release', '#E3A1A3', '-', 'o'),
            ('usam2_t', 'µSAM2, hvit_t_cells', COL['usam2_t'], '-', 's'),
            ('usam2_l', 'µSAM2, hvit_l_cells', COL['usam2_l'], '-', 's'),
            ('rec_t', 'µSAM2, recommended model', '#1D3B33', (0, (3.0, 1.6)), '^')]
MU_COLS = [('all', 'All {n} datasets'), ('LM cells', 'LM, cells'), ('LM nuclei', 'LM, nuclei'),
           ('EM neurites', 'EM, neurites'), ('EM mito', 'EM, mitochondria'), ('EM nuclei', 'EM, nuclei')]
MU_ROWS = [('point', 'Point'), ('box', '2D box')]


def fig_musam2():
    c = pd.read_csv(MICRO, sep='\t')
    steps = [f's{i}' for i in range(11)]
    setup()
    H = 86  # mm; the panels keep the size and margins of a three-row figure of 118 mm
    fig = plt.figure(figsize=(W, H * MM))
    gs = fig.add_gridspec(len(MU_ROWS), 6, left=0.075, right=0.99, top=1 - 20.06 / H, bottom=10.03 / H,
                          hspace=0.32, wspace=0.12)
    x = np.arange(11)
    out = []
    for r, (p, plab) in enumerate(MU_ROWS):
        for k, (scope, clab) in enumerate(MU_COLS):
            ax = fig.add_subplot(gs[r, k])
            axis(ax)
            ax.set_xticks([0, 5, 10])
            for m, lab, col, ls, mk in MU_LINES:
                row = c[(c.model == m) & (c.prompt == p) & (c.scope == scope)]
                assert len(row) == 1, (m, p, scope)
                y = row[steps].values[0] * 100
                ax.plot(x, y, color=col, lw=0.95 if m != 'rec_t' else 0.9, ls=ls, marker=mk, ms=1.5,
                        markevery=2 if m != 'rec_t' else (1, 2), zorder=5 if m == 'nninteractive' else 3,
                        dash_capstyle='butt')
                out.append((p, scope, int(row.n_datasets.values[0]), m, *y))
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            if k:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(f'{plab}\nMean Dice score (%)', labelpad=2)
            if r == 0:
                n = int(c[(c.scope == scope) & (c.model == 'nninteractive') & (c.prompt == p)].n_datasets.iloc[0])
                ax.set_title(f'{clab.format(n=n)}\n($n$ = {n})', fontsize=FS_LABEL, fontweight='bold', pad=3)
            if r == len(MU_ROWS) - 1:
                ax.set_xlabel('Refinement step', labelpad=2)
            else:
                ax.tick_params(labelbottom=False)
            ax.text(-0.04 if k else -0.33, 1.035, f'{"abcdefghijklmnopqr"[r * 6 + k]}', transform=ax.transAxes,
                    fontsize=FS_TITLE, fontweight='bold', va='bottom', ha='left')
    handles = [Line2D([0], [0], color=col, lw=0.95, ls=ls, marker=mk, ms=2.2, label=lab)
               for _, lab, col, ls, mk in MU_LINES]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.53, 1 - 0.59 / H), ncol=3, frameon=False,
               fontsize=FS_LEG, handlelength=3.0, columnspacing=1.6, labelspacing=0.4)
    t = pd.DataFrame(out, columns=['prompt', 'scope', 'n_datasets', 'model', *IT])
    t['auc'] = t[IT].mean(axis=1)
    export(fig, 'SuppFig9_musam2', {'_curves': t})
    return t


# -------------------------------------------------------------------------------------------------- Suppl. Fig. 10
def fig_prerelease():
    pre = pd.read_csv(MERGED / 'prerelease' / 'dice_summary_interactive.csv')
    types = pd.read_csv(MERGED / 'iteration_types' / 'dice_summary_interactive.csv')
    main = pd.read_csv(MERGED / 'main' / 'dice_summary_interactive.csv')
    cur = {('released', 'point'): main[(main.model == 'nninteractive') & (main.strategy == A)],
           ('released', 'lasso'): types[(types.model == 'nninteractive') & (types.strategy == LS)],
           ('pre-release', 'point'): pre[pre.strategy == A],
           ('pre-release', 'lasso'): pre[pre.strategy == LS]}
    rows = []
    for (ver, p), d in cur.items():
        assert len(d) == 31, (ver, p, len(d))
        rows.append((ver, p, 31, *(d[IT].mean() * 100)))
    t = pd.DataFrame(rows, columns=['model', 'prompt', 'n_datasets', *IT])
    t['auc'] = t[IT].mean(axis=1)
    setup()
    fig = plt.figure(figsize=(120 * MM, 58 * MM))
    gs = fig.add_gridspec(1, 2, left=0.10, right=0.98, top=0.78, bottom=0.17, wspace=0.22)
    x = np.arange(11)
    for k, (p, title) in enumerate([('point', 'Points'), ('lasso', 'Lasso, then scribbles')]):
        ax = fig.add_subplot(gs[0, k])
        axis(ax)
        for ver, col in [('released', COL['nninteractive']), ('pre-release', '#E3A1A3')]:
            y = t[(t.model == ver) & (t.prompt == p)][IT].values[0]
            ax.plot(x, y, color=col, lw=1.1, marker='o', ms=2.2, zorder=4 if ver == 'released' else 3)
        ax.set_ylim(50, 100)
        ax.set_yticks(range(50, 101, 10))
        ax.set_title(f'{"ab"[k]}', loc='left', fontsize=FS_TITLE, fontweight='bold', pad=3)
        ax.text(0.06, 1.0, title, transform=ax.transAxes, fontsize=FS_TITLE, fontweight='bold', va='bottom')
        ax.set_xlabel('Refinement step', labelpad=2)
        if k == 0:
            ax.set_ylabel('Mean Dice score (%)', labelpad=2)
    handles = [Line2D([0], [0], color=COL['nninteractive'], lw=1.1, marker='o', ms=2.2,
                      label='nnInteractive, released model'),
               Line2D([0], [0], color='#E3A1A3', lw=1.1, marker='o', ms=2.2, label='nnInteractive, pre-release model')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.54, 0.995), ncol=2, frameon=False,
               fontsize=FS_LEG, handlelength=2.6, columnspacing=2.0)
    export(fig, 'SuppFig10_prerelease', {'_curves': t})
    return t


if __name__ == '__main__':
    which = sys.argv[1:] or ['strat', 'musam2', 'prerel']
    pd.set_option('display.width', 200)
    if 'strat' in which:
        t = fig_strat()
        print(t[['group', 'model', 'iter_0', 'iter_10', 'auc']].round(1).to_string(index=False))
    if 'musam2' in which:
        fig_musam2()
    if 'prerel' in which:
        print(fig_prerelease()[['model', 'prompt', 'iter_0', 'iter_10', 'auc']].round(1).to_string(index=False))
