"""Supplementary Data 1: per-dataset benchmark results (31 datasets).

Inputs: the merged result summaries (137+139 merged per image by merge_shared_image_datasets.py;
output/merged/{main,iteration_types,prerelease}, written by reproduce.py) and the µSAM2 test sets from microscopy_per_dataset.tsv
(written by microscopy_per_case.py). One axial point scheme for all volumetric methods.
Dice values are stored in percent (source values x 100, 4 decimals in the source -> 2 here). Means, medians and AUCs are
Excel formulas, so they recompute from the per-dataset values.

    python analysis/supplementary_data_1.py [OUT.xlsx]   (default: output/Supplementary_Data_1.xlsx)
"""
import csv
import os
import pathlib
import sys

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

PAPER_DIR = pathlib.Path(__file__).resolve().parents[1]
SRC = pathlib.Path(os.environ.get('INTERBENCH_PAPER_RESULTS', PAPER_DIR / 'output' / 'merged'))
MICRO = pathlib.Path(os.environ.get('INTERBENCH_PAPER_ANALYSIS', PAPER_DIR / 'output' / 'analysis')) / 'microscopy_per_dataset.tsv'
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else PAPER_DIR / 'output' / 'Supplementary_Data_1.xlsx'

DS_NAMES = {
    '081': 'Mouse tumour micro-CT', '096': 'Pediatric-CT-SEG', '137': 'HCC-TACE-Seg', '138': 'Adrenal-ACC-Ki67-Seg',
    '140': 'RIDER Lung CT', '164': 'VEELA', '204': 'BrainMetShare',
    '258': 'Bladder cancer MRI', '268': 'SATA 2013 canine legs', '275': 'Calf muscle MRI', '276': 'Thigh muscle MRI',
    '285': 'RECIST CT', '288': 'Spinal-Multiple-Myeloma-SEG', '291': 'WORC lipomatous tumours', '293': 'WORC liver tumours',
    '294': 'WORC GIST', '297': 'PENGWIN 2026', '330': 'TRUSTED', '331': 'ColonVessels, arteries',
    '332': 'ColonVessels, veins', '336': 'AHFP pig cardiac CT', '341': 'Ant brains', '342': 'SKM-TEA', '751': 'ACRIN 6668',
    '355': 'PlantSeg ovules', '361': 'CShaper', '362': 'BlastoSPIM', '378': 'NISB', '399': 'MitoNet benchmark volumes',
    '410': 'MitoANF', '435': 'Mouse embryo ultrasound',
}
DS_ORDER = sorted(DS_NAMES)
# The test sets of muSAM2 (its own test sets; Supplementary Table 10, Supplementary Note 4), in table order.
MU_DS = [(355, 'PlantSeg ovules', 'LM, cells'), (361, 'CShaper', 'LM, cells'), (360, 'MorphoNet Patiria miniata', 'LM, cells'),
         (362, 'BlastoSPIM', 'LM, nuclei'), (365, 'Fluo-N3DH-CE', 'LM, nuclei'),
         (366, 'ISBI 2012', 'EM, neurites'), (381, 'MICrONS', 'EM, neurites'),
         (386, 'EMNeuron (IonSEM volume)', 'EM, neurites'), (378, 'NISB', 'EM, neurites'),
         (399, 'MitoNet benchmark volumes', 'EM, mitochondria'), (410, 'MitoANF', 'EM, mitochondria'),
         (411, 'Cmito', 'EM, mitochondria'), (447, 'Human macrophage, mitochondria (our manual labels)', 'EM, mitochondria'),
         (442, 'Human liver, nuclei (32 nm)', 'EM, nuclei'), (440, 'AIVE (26 nm)', 'EM, nuclei'), (441, 'EtchACell (40 nm)', 'EM, nuclei'),
         (428, 'Placenta', 'EM, nuclei'), (429, 'Zheng CA3', 'EM, nuclei'), (371, 'Male CNS', 'EM, nuclei')]
MU_MODELS = [('nninteractive', 'nnInteractive, released model'), ('nninteractive_v1', 'nnInteractive, pre-release model'),
             ('usam2_t', 'µSAM2, hvit_t_cells'), ('usam2_l', 'µSAM2, hvit_l_cells'),
             ('usam2_s_em_mito', 'µSAM2, hvit_s_em_mito (organelle model)'),
             ('usam2_s_em_nuclei', 'µSAM2, hvit_s_em_nuclei (organelle model)'),
             ('rec_t', 'µSAM2, recommended model')]
METHOD = {'sam': 'SAM', 'sam2': 'SAM2', 'sam3': 'SAM3', 'sammed2d': 'SAM-Med2D', 'scribbleprompt': 'ScribblePrompt', 'medsam': 'MedSAM',
          'sam2video': 'SAM2 (video mode)', 'medsam2': 'MedSAM2', 'sammed3d': 'SAM-Med3D', 'segvol': 'SegVol',
          'vista3d': 'VISTA3D', 'usam2_t': 'µSAM2 (hvit_t_cells)', 'usam2_l': 'µSAM2 (hvit_l_cells)',
          'usam2_rec': 'µSAM2, organelle model on mitochondria', 'nninteractive': 'nnInteractive',
          'nninteractive_3dbbox': 'nnInteractive, 3D-box variant'}
TWO_D = ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt']
AX = 'point__interactive__3d__axial__axial_error__10steps'
POINT = {**{m: 'point__interactive__2d_slice_wise__axial__axial_error__10steps' for m in TWO_D},
         **{m: AX for m in ['sam2video', 'medsam2', 'sammed3d', 'vista3d', 'usam2_t', 'usam2_l', 'usam2_rec', 'nninteractive']},
         'segvol': 'point__interactive__3d__axial__axial_fn_error__10steps'}
# Every point run has its own timed run.
TIME_STRATEGY = {}
AXBOX = 'box__static__3d_single_slice__axial'
BOX = {m: 'box__static__2d_per_slice__3d__interpolation_1parts' for m in ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt', 'medsam']}
BOX.update({'sam2video': AXBOX, 'medsam2': AXBOX, 'usam2_t': AXBOX, 'usam2_l': AXBOX, 'nninteractive': AXBOX,
            'segvol': 'box__static__3d__3d', 'nninteractive_3dbbox': 'box__static__3d__3d'})
BOX_PROMPT = {m: '3D-box extent on every axial slice' for m in ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt', 'medsam']}
BOX_PROMPT.update({m: '2D box, largest axial cross-section' for m in ['sam2video', 'medsam2', 'usam2_t', 'usam2_l', 'nninteractive']})
BOX_PROMPT.update({'segvol': 'tight 3D box', 'nninteractive_3dbbox': 'tight 3D box'})
TYPES = [(AX, 'Point'),
         ('box__interactive__3d_single_slice__all_axes__all_axes_error__10steps', '2D bounding box'),
         ('scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps', 'Scribble'),
         ('lasso__interactive__3d_single_slice__all_axes__all_axes_error__10steps', 'Lasso'),
         ('lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps', 'Lasso, then scribbles'),
         ('random__interactive__3d_single_slice__random__3d_error__10steps', 'Random prompt type per step')]
STEPS = [f'iter_{i}' for i in range(11)]

FONT = 'Arial'
F = Font(name=FONT, size=10)
FB = Font(name=FONT, size=10, bold=True)
FT = Font(name=FONT, size=12, bold=True)
FI = Font(name=FONT, size=10, italic=True)
HEAD_FILL = PatternFill('solid', start_color='E7ECF2')
SUM_FILL = PatternFill('solid', start_color='F4F4F4')
THIN = Side(style='thin', color='999999')


def dsid(s):
    return s.replace('Dataset', '')


def header(ws, row, values, col=1):
    for j, v in enumerate(values):
        c = ws.cell(row=row, column=col + j, value=v)
        c.font = FB
        c.fill = HEAD_FILL
        c.alignment = Alignment(horizontal='center' if j else 'left', vertical='center', wrap_text=True)
        c.border = Border(bottom=THIN)


def title(ws, text, note):
    ws['A1'] = text
    ws['A1'].font = FT
    ws['A2'] = note
    ws['A2'].font = FI
    ws['A2'].alignment = Alignment(wrap_text=False)


def widths(ws, w):
    for j, x in enumerate(w, start=1):
        ws.column_dimensions[get_column_letter(j)].width = x


def pct(x):
    return round(float(x) * 100, 2)


def static_sheet(wb, name, ttl, note, df, spec, prompt_desc=None):
    ws = wb.create_sheet(name)
    title(ws, ttl, note)
    methods = list(spec)
    r0 = 4
    if prompt_desc:
        ws.cell(row=r0, column=1, value='Prompt').font = FI
        for j, m in enumerate(methods):
            c = ws.cell(row=r0, column=3 + j, value=prompt_desc[m])
            c.font = FI
            c.alignment = Alignment(wrap_text=True, horizontal='center', vertical='top')
        r0 += 1
    header(ws, r0, ['Dataset ID', 'Dataset'] + [METHOD[m] for m in methods])
    first = r0 + 1
    for i, d in enumerate(DS_ORDER):
        r = first + i
        ws.cell(row=r, column=1, value=d).font = F
        ws.cell(row=r, column=2, value=DS_NAMES[d]).font = F
        for j, m in enumerate(methods):
            row = df[(df.model == m) & (df.strategy == spec[m])]
            assert len(row) == 1, (m, spec[m])
            c = ws.cell(row=r, column=3 + j, value=pct(row.iloc[0][f'Dataset{d}']))
            c.font = F
            c.number_format = '0.00'
    last = first + len(DS_ORDER) - 1
    for k, (lab, fn) in enumerate((('Mean over datasets', 'AVERAGE'), ('Median over datasets', 'MEDIAN'))):
        r = last + 1 + k
        ws.cell(row=r, column=2, value=lab).font = FB
        for j in range(len(methods)):
            col = get_column_letter(3 + j)
            c = ws.cell(row=r, column=3 + j, value=f'={fn}({col}{first}:{col}{last})')
            c.font = FB
            c.number_format = '0.00'
            c.fill = SUM_FILL
        ws.cell(row=r, column=1).fill = SUM_FILL
        ws.cell(row=r, column=2).fill = SUM_FILL
    widths(ws, [11, 28] + [15] * len(methods))
    ws.freeze_panes = ws.cell(row=first, column=3)
    if prompt_desc:
        ws.row_dimensions[4].height = 42
    ws.row_dimensions[r0].height = 30
    return ws


def curve_sheet(wb, name, ttl, note, df, items, label_col):
    """items: list of (key, strategy, label); df rows have model, dataset, strategy, iter_*."""
    ws = wb.create_sheet(name)
    title(ws, ttl, note)
    r0 = 4
    header(ws, r0, [label_col, 'Dataset ID', 'Dataset'] + [f'Step {i}' for i in range(11)] + ['AUC'])
    r = r0 + 1
    blocks = []
    for model, strat, lab in items:
        first = r
        for d in DS_ORDER:
            row = df[(df.model == model) & (df.strategy == strat) & (df.dataset == f'Dataset{d}')]
            assert len(row) == 1, (model, strat, d)
            ws.cell(row=r, column=1, value=lab).font = F
            ws.cell(row=r, column=2, value=d).font = F
            ws.cell(row=r, column=3, value=DS_NAMES[d]).font = F
            for i, it in enumerate(STEPS):
                c = ws.cell(row=r, column=4 + i, value=pct(row.iloc[0][it]))
                c.font = F
                c.number_format = '0.00'
            c = ws.cell(row=r, column=15, value=f'=AVERAGE(D{r}:N{r})')
            c.font = F
            c.number_format = '0.00'
            r += 1
        last = r - 1
        ws.cell(row=r, column=1, value=lab).font = FB
        ws.cell(row=r, column=3, value='Mean over datasets').font = FB
        for i in range(12):
            col = get_column_letter(4 + i)
            c = ws.cell(row=r, column=4 + i, value=f'=AVERAGE({col}{first}:{col}{last})')
            c.font = FB
            c.number_format = '0.00'
        for j in range(1, 16):
            ws.cell(row=r, column=j).fill = SUM_FILL
        blocks.append((lab, r))
        r += 2
    widths(ws, [30, 11, 28] + [9] * 11 + [9])
    ws.freeze_panes = ws.cell(row=r0 + 1, column=4)
    return ws, blocks


def main():
    dice_static = pd.read_csv(SRC / 'main/dice_summary.csv', dtype={'seed': str})
    curves = pd.read_csv(SRC / 'main/dice_summary_interactive.csv')
    types = pd.read_csv(SRC / 'iteration_types/dice_summary_interactive.csv')
    pre = pd.read_csv(SRC / 'prerelease/dice_summary_interactive.csv')
    times = pd.read_csv(SRC / 'main/time_summary_interactive.csv')
    summ = pd.read_csv(SRC / 'main/summary.csv')
    micro = pd.read_csv(MICRO, sep='\t')
    # muSAM2 with its organelle model on the two mitochondria datasets of the benchmark (Supplementary Table 4): the
    # hvit_t_cells run with Dataset399 and Dataset410 taken from the muSAM2 comparison (same objects and prompts).
    rec = curves[(curves.model == 'usam2_t') & (curves.strategy == AX)].copy()
    rec['model'] = 'usam2_rec'
    for d in (399, 410):
        src = micro[(micro.model == 'usam2_s_em_mito') & (micro.prompt == 'point') & (micro.dataset == d)]
        assert len(src) == 1
        chk = micro[(micro.model == 'usam2_t') & (micro.prompt == 'point') & (micro.dataset == d)]
        tgt = rec.dataset == f'Dataset{d}'
        assert abs(float(rec.loc[tgt, 'iter_0'].iloc[0]) - float(chk.s0.iloc[0])) < 1e-3, d  # same objects/prompts
        for i in range(11):
            rec.loc[tgt, f'iter_{i}'] = float(src[f's{i}'].iloc[0])
    curves = pd.concat([curves, rec])
    # Modality, target wording, images and objects as in Supplementary Table 3 (datasets.tsv).
    t3 = {}
    with open(PAPER_DIR / 'datasets.tsv', newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            t3[row['name']] = (row['modality'], row['target'], int(row['images']), int(row['objects']))
    assert len(t3) == 31, len(t3)

    wb = Workbook()
    ws = wb.active
    ws.title = 'README'
    lines = [
        ('Supplementary Data 1. Per-dataset benchmark results', FT),
        ('nnInteractive: universal 3D segmentation from intuitive 2D prompts', FI),
        ('', F),
        ('Contents', FB),
        ('Datasets: the 31 evaluation datasets (Supplementary Table 3) with images, objects and the mean number of '
         'axial slices an object spans, which sets the number of prompts per step for 2D methods.', F),
        ('Single point (Fig. 3a): Dice score after the initial point prompt (step 0 of the point-refinement runs).', F),
        ('Single box (Fig. 3b): Dice score with a single box prompt. The prompt each method received is given above its column.', F),
        ('Point refinement (Fig. 3c, Supplementary Table 4): Dice score after the initial point (step 0) and after each of ten '
         'corrective points, with the area under the refinement curve (AUC). µSAM2 is given with both general-purpose models '
         'and with its organelle model on the two mitochondria datasets.', F),
        ('Prompt types (Fig. 3d): nnInteractive refined with one prompt type per step, and with a randomly selected prompt type at every step.', F),
        ('Prediction time (Fig. 4, Supplementary Fig. 3): mean model prediction time per object and step on NVIDIA L40S GPUs, '
         'in seconds. For 2D methods, the sum over all prompted slices of the step.', F),
        ('Pre-release model (Supplementary Fig. 10): the pre-release nnInteractive model with points and with a lasso followed by scribbles.', F),
        (f'µSAM2 test sets (Supplementary Note 4, Supplementary Fig. 9): the {len(MU_DS)} test sets of µSAM2 (its own test sets), with a point '
         'or a 2D box as the initial prompt followed by ten corrective points, for both nnInteractive models and all µSAM2 models.', F),
        ('', F),
        ('Definitions', FB),
        ('Dice scores are in percent. Each value is the mean over the images of a dataset of the mean Dice score over the '
         'objects of each image. An empty prediction scores 0.', F),
        ('Means over datasets weight every dataset equally (Methods). AUC is the mean Dice score over steps 0-10. '
         'Means, medians and AUCs in this file are formulas over the per-dataset values.', F),
        ('2D methods (SAM, SAM2, SAM3, SAM-Med2D, ScribblePrompt, MedSAM) received one prompt on every target-containing axial slice. '
         'Volumetric methods, including nnInteractive, received one prompt per volume and step. All point prompts were placed on '
         'axial slices. Prompting and checkpoints: Supplementary Note 1.', F),
        ('SegVol was corrected with positive points only. All other methods received positive and negative points.', F),
        ('HCC-TACE-Seg: the liver and liver-tumour annotations of the same scans form one dataset. Their objects are averaged per image.', F),
        ('', F),
        ('Source', FB),
        ('Benchmark framework interbench (https://github.com/MIC-DKFZ/interbench), seed 42. The per-dataset summaries were '
         'collected on 30 Nov 2026. µSAM2 was rerun with large slices tiled as in its annotation tool (Supplementary Table 9). '
         'Its values on the four datasets with slices larger than 768 pixels (291, 355, 362 and 399) come from these reruns, '
         'collected on 3 Dec 2026. All values of the µSAM2 test sets sheet were collected on 3 Dec 2026 as well.', F),
        ('The values are those plotted in Figs. 3 and 4 and Supplementary Figs. 1, 3, 4, 9 and 10. Of the four '
         'point-placement schemes of Supplementary Fig. 5, this file holds only the axial scheme, which Figs. 3 and 4 use.', F),
    ]
    for i, (t, f) in enumerate(lines, start=1):
        c = ws.cell(row=i, column=1, value=t)
        c.font = f
        c.alignment = Alignment(wrap_text=True, vertical='top')
    ws.column_dimensions['A'].width = 130

    # Datasets
    ws = wb.create_sheet('Datasets')
    title(ws, 'Evaluation datasets', 'Images, evaluated images; objects, evaluated objects; slices, mean number of '
          'axial slices spanned by an object (the number of prompts per step for 2D methods).')
    header(ws, 4, ['Dataset ID', 'Dataset', 'Modality', 'Targets', 'Images', 'Objects', 'Axial slices spanned by the object'])
    ns = summ[(summ.model == 'medsam') & (summ.strategy == BOX['medsam'])].set_index('dataset')
    for i, d in enumerate(DS_ORDER):
        r = 5 + i
        mod, tgt, n_img, n_obj = t3[DS_NAMES[d]]
        vals = [d, DS_NAMES[d], mod, tgt, n_img, n_obj, round(float(ns.loc[f'Dataset{d}', 'mean_n_x']), 1)]
        for j, v in enumerate(vals):
            c = ws.cell(row=r, column=1 + j, value=v)
            c.font = F
            c.alignment = Alignment(wrap_text=True, vertical='top')
        ws.cell(row=r, column=7).number_format = '0.0'
    last = 5 + len(DS_ORDER) - 1
    r = last + 1
    ws.cell(row=r, column=2, value='Total / mean').font = FB
    for col, fn, fmt in (('E', 'SUM', '#,##0'), ('F', 'SUM', '#,##0'), ('G', 'AVERAGE', '0.0')):
        c = ws[f'{col}{r}']
        c.value = f'={fn}({col}5:{col}{last})'
        c.font = FB
        c.number_format = fmt
    for j in range(1, 8):
        ws.cell(row=r, column=j).fill = SUM_FILL
    assert sum(v[2] for v in t3.values()) == 2573 and sum(v[3] for v in t3.values()) == 8191
    widths(ws, [11, 28, 34, 34, 9, 9, 16])

    # Single point / single box
    pt = curves[curves.strategy.isin(set(POINT.values()))]
    pt_wide = pt.pivot_table(index=['model', 'strategy'], columns='dataset', values='iter_0').reset_index()
    order_pt = ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt', 'sam2video', 'medsam2', 'sammed3d', 'segvol', 'vista3d',
                'usam2_t', 'usam2_l', 'usam2_rec', 'nninteractive']
    static_sheet(wb, 'Single point', 'Single point prompt (Fig. 3a)',
                 'Dice score (%) after the initial point. 2D methods received a point on every target-containing slice.',
                 pt_wide, {m: POINT[m] for m in order_pt})
    order_box = ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt', 'medsam', 'sam2video', 'medsam2', 'usam2_t', 'usam2_l',
                 'nninteractive', 'segvol', 'nninteractive_3dbbox']
    static_sheet(wb, 'Single box', 'Single box prompt (Fig. 3b)',
                 'Dice score (%) with one box prompt. The prompt is given above each column.',
                 dice_static, {m: BOX[m] for m in order_box}, BOX_PROMPT)

    # Point refinement
    items = [(m, POINT[m], METHOD[m]) for m in ['nninteractive', 'sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt', 'sam2video',
                                                 'medsam2', 'sammed3d', 'segvol', 'vista3d', 'usam2_t', 'usam2_l', 'usam2_rec']]
    curve_sheet(wb, 'Point refinement', 'Iterative point refinement (Fig. 3c)',
                'Dice score (%) after the initial point (step 0) and each corrective point; AUC = mean over steps 0-10.',
                curves, items, 'Method')
    titems = [('nninteractive', s_, lab) for s_, lab in TYPES]
    # Fig. 3d's point curve is the Fig. 3c run.
    types = pd.concat([types, curves[(curves.model == 'nninteractive') & (curves.strategy == AX)]])
    curve_sheet(wb, 'Prompt types', 'nnInteractive by prompt type (Fig. 3d)',
                'Dice score (%) with one prompt of the given type per step (point: the run of Fig. 3c); AUC = mean over steps 0-10.',
                types, titems, 'Prompt type')

    # Prediction time (the timed runs of Fig. 4; muSAM2 with hvit_t_cells as in Fig. 4)
    ws = wb.create_sheet('Prediction time')
    title(ws, 'Model prediction time per step (Fig. 4, Supplementary Fig. 3)',
          'Mean prediction time per object and step (s), NVIDIA L40S; 2D methods: sum over the prompted slices of the step. '
          'Image loading, whole-image preprocessing and model initialization excluded.')
    header(ws, 4, ['Method', 'Dataset ID', 'Dataset'] + [f'Step {i}' for i in range(11)] + ['Total, steps 0-10'])
    r = 5
    for m, strat, lab in [it for it in items if it[0] not in ('usam2_l', 'usam2_rec')]:
        first = r
        for d in DS_ORDER:
            row = times[(times.model == m) & (times.strategy == TIME_STRATEGY.get(m, strat)) & (times.dataset == f'Dataset{d}')]
            assert len(row) == 1, (m, d)
            ws.cell(row=r, column=1, value=lab).font = F
            ws.cell(row=r, column=2, value=d).font = F
            ws.cell(row=r, column=3, value=DS_NAMES[d]).font = F
            for i, it in enumerate(STEPS):
                c = ws.cell(row=r, column=4 + i, value=round(float(row.iloc[0][it]), 4))
                c.font = F
                c.number_format = '0.000'
            c = ws.cell(row=r, column=15, value=f'=SUM(D{r}:N{r})')
            c.font = F
            c.number_format = '0.00'
            r += 1
        last = r - 1
        ws.cell(row=r, column=1, value=lab).font = FB
        ws.cell(row=r, column=3, value='Mean over datasets').font = FB
        for i in range(12):
            col = get_column_letter(4 + i)
            c = ws.cell(row=r, column=4 + i, value=f'=AVERAGE({col}{first}:{col}{last})')
            c.font = FB
            c.number_format = '0.000' if i < 11 else '0.00'
        for j in range(1, 16):
            ws.cell(row=r, column=j).fill = SUM_FILL
        r += 2
    widths(ws, [22, 11, 28] + [9] * 11 + [12])
    ws.freeze_panes = 'D5'

    # Pre-release model (Supplementary Fig. 10)
    LS = 'lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps'
    pre_all = pd.concat([pre, curves[(curves.model == 'nninteractive') & (curves.strategy == AX)],
                         types[(types.model == 'nninteractive') & (types.strategy == LS)]])
    curve_sheet(wb, 'Pre-release model', 'Released and pre-release nnInteractive models (Supplementary Fig. 10)',
                'Dice score (%) with points (as in Fig. 3c) and with a lasso followed by scribbles (as in Fig. 3d); AUC = mean over steps 0-10.',
                pre_all, [('nninteractive', AX, 'Released model, points'), ('nninteractive_v1', AX, 'Pre-release model, points'),
                          ('nninteractive', LS, 'Released model, lasso then scribbles'),
                          ('nninteractive_v1', LS, 'Pre-release model, lasso then scribbles')], 'Model and prompts')

    # muSAM2 test sets (Supplementary Note 4)
    ws = wb.create_sheet('µSAM2 test sets')
    title(ws, f'Comparison with µSAM2 on its own {len(MU_DS)} test sets (Supplementary Note 4, Supplementary Fig. 9)',
          'Dice score (%) after the initial prompt (step 0) and each of ten corrective points; AUC = mean over steps 0-10. '
          'Recommended model: the organelle model on electron-microscopy mitochondria and nuclei, hvit_t_cells elsewhere. '
          'Organelle models were run on their structures only.')
    header(ws, 4, ['Initial prompt', 'Model', 'Dataset ID', 'Dataset', 'Structure'] + [f'Step {i}' for i in range(11)] + ['AUC'])
    r = 5
    for prompt, plab in (('point', 'Point'), ('box', '2D box')):
        for model, mlab in MU_MODELS:
            sub = micro[(micro.model == model) & (micro.prompt == prompt)].set_index('dataset')
            n = 0
            for d, name, grp in MU_DS:
                if d not in sub.index:
                    continue
                vals = [plab, mlab, d, name, grp]
                for j, v in enumerate(vals):
                    ws.cell(row=r, column=1 + j, value=v).font = F
                for i in range(11):
                    c = ws.cell(row=r, column=6 + i, value=round(float(sub.loc[d, f's{i}']) * 100, 2))
                    c.font = F
                    c.number_format = '0.00'
                c = ws.cell(row=r, column=17, value=f'=AVERAGE(F{r}:P{r})')
                c.font = F
                c.number_format = '0.00'
                r += 1
                n += 1
            assert n in (len(MU_DS), 4, 6), (model, prompt, n)
            r += 1
    widths(ws, [12, 38, 11, 46, 18] + [9] * 11 + [9])
    ws.freeze_panes = 'F5'

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
