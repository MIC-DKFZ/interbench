"""Configuration for the paper figures: paths, palettes and the model
and strategy definitions every figure draws from.

Everything a new figure needs to know about *what* to plot lives here; how it is
drawn lives in ``style.py`` and ``panels.py``, and how it is loaded in
``tables.py``.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# --- Inputs and outputs ---------------------------------------------------
# Inputs: the paper's result summaries (collect_results output, 137 + 139 merged per image), see ../README.md.
# Override the folder with INTERBENCH_PAPER_RESULTS, the output folder with INTERBENCH_PAPER_FIGURES.
PAPER_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("INTERBENCH_PAPER_RESULTS", PAPER_DIR / "results" / "merged"))

# Benchmark v3. Per-model results of the point and box runs: dice_summary*, time_summary*
INPUT_DIR = RESULTS_DIR / "main"

# nnInteractive's interaction-type curves (2D box, box + point, lasso, lasso then
# scribble, scribble, random).
ITERATION_TYPES_INPUT = RESULTS_DIR / "iteration_types" / "dice_summary_interactive_dense.csv"

# Supplementary figure 3 (point sampling schemes): the runs of every scheme.
POINT_SAMPLING_INPUT_DIR = RESULTS_DIR / "point_sampling"

# The human CT datasets of benchmark v3 (supplementary figure 4). Left out: the micro-CT
# datasets (81 mice, 341 ant heads), the pig cardiac CT (336) and dataset 751, which is
# FDG-PET (its dataset.json names the channels "CT"). Dataset 139 is merged into 137.
CT_DATASETS = [96, 137, 138, 140, 164, 285, 288, 294, 297, 331, 332]

OUTPUT_DIR = Path(os.environ.get("INTERBENCH_PAPER_FIGURES", PAPER_DIR / "output" / "figures"))

FIGURE_DPI = 150
PNG_EXPORT_DPI = 600

# --- Naming and colour ----------------------------------------------------
# Published spelling of each model
MODEL_DISPLAY = {'sam': 'SAM',
 'sam2': 'SAM2',
 'sam3': 'SAM3',
 'sam2video': 'SAM2 Video',
 'medsam': 'MedSAM',
 'medsam2': 'MedSAM2',
 'sammed2d': 'SAM-Med2D',
 'sammed3d': 'SAM-Med3D',
 'scribbleprompt': 'ScribblePrompt',
 'segvol': 'SegVol',
 'vista3d': 'VISTA3D',
 'nninteractive': 'nnInteractive',
 'nninteractive_3dbbox': 'nnInteractive',
 'usam2_t': 'µSAM2',
 'usam2_l': 'µSAM2 (hvit_l)',
 'nninteractive_v1': 'nnInteractive (pre-release)',
 'nninteractive_dev': 'nnInteractive_dev',
 'nninteractivev2': 'nnInteractivev2'}

# One distinct hue per model - used by the paper figures
MODEL_COLORS_CLASSIC = {'sam': '#4E9CB3',
 'sam2': '#4C78A8',
 'sam3': '#1B3F73',
 'sam2video': '#7E6AAE',
 'medsam': '#D8B365',
 'medsam2': '#D98E45',
 'sammed2d': '#A6A65A',
 'sammed3d': '#59A14F',
 'scribbleprompt': '#8D6E63',
 'segvol': '#8C8C8C',
 'vista3d': '#C77DAA',
 'usam2_t': '#00A087',
 'usam2_l': '#5B7A8C',
 'nninteractive_v1': '#E3A1A3',
 'nninteractive': '#C44E52',
 'nninteractive_3dbbox': '#C44E52',
 'nninteractive_dev': '#E3A1A3',
 'nninteractivev2': '#D88487'}

# Alternative: a green ramp for 2D models, a blue one for 3D
MODEL_COLORS_RAMP = {'sam': '#e6d24a',
 'sam2': '#b2c445',
 'sam3': '#98bd42',
 'sammed2d': '#7fb640',
 'scribbleprompt': '#4d903f',
 'medsam': '#1c6b3f',
 'sam2video': '#86dbb0',
 'medsam2': '#5ab5af',
 'sammed3d': '#2f8fae',
 'segvol': '#2c6490',
 'vista3d': '#2a3a72',
 'usam2_t': '#00A087',
 'usam2_l': '#5B7A8C',
 'nninteractive_v1': '#E3A1A3',
 'nninteractive': '#d14a61',
 'nninteractive_3dbbox': '#d14a61',
 'nninteractive_dev': '#e9825f',
 'nninteractivev2': '#9e3474'}

# What the paper uses: classic hues, with nnInteractive taken from the
# interaction ramp so it matches the Point curve
MODEL_COLORS_HYBRID = {'sam': '#4E9CB3',
 'sam2': '#4C78A8',
 'sam3': '#1B3F73',
 'sam2video': '#7E6AAE',
 'medsam': '#D8B365',
 'medsam2': '#D98E45',
 'sammed2d': '#A6A65A',
 'sammed3d': '#59A14F',
 'scribbleprompt': '#8D6E63',
 'segvol': '#8C8C8C',
 'vista3d': '#C77DAA',
 'usam2_t': '#00A087',
 'usam2_l': '#5B7A8C',
 'nninteractive_v1': '#E3A1A3',
 'nninteractive': '#d14a61',
 'nninteractive_3dbbox': '#d14a61',
 'nninteractive_dev': '#E3A1A3',
 'nninteractivev2': '#D88487'}

MODEL_COLORS = dict(MODEL_COLORS_HYBRID)

PROMPTING_STYLE_COLORS_CLASSIC = ['#586B88', '#4F8585', '#69A776', '#C4A84F', '#D08A58', '#B56F69']

# Keyed by interaction label so a style keeps its colour in any figure
PROMPTING_STYLE_COLORS = {'Scribble': '#f5bd8c',
 'Random interaction': '#e9825f',
 'Point': '#d14a61',
 'Lasso': '#9e3474',
 'Lasso + scribble': '#6b2a72',
 '2D box': '#2e1746'}

# --- Model groups ---------------------------------------------------------
THREE_D_POINT_MODELS = ['sam2video', 'medsam2', 'sammed3d', 'segvol', 'vista3d', 'usam2_t', 'nninteractive']

# 2D models with a per-slice point strategy
TWO_D_POINT_MODELS = ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt']

TWO_D_MODELS = ['sam', 'sam2', 'sam3', 'sammed2d', 'scribbleprompt']

TWO_D_BOX_MODELS = ['sam', 'sam2', 'sam3', 'medsam', 'sammed2d', 'scribbleprompt']

SINGLE_SLICE_BOX_MODELS = ['sam2video', 'medsam2', 'usam2_t', 'nninteractive']

BOX_3D_MODELS = ['segvol', 'nninteractive_3dbbox']

# Order of the shared model legend, and of the x groups in figure 2
LEGEND_MODEL_ORDER = ['sam',
 'sam2',
 'sam3',
 'sammed2d',
 'scribbleprompt',
 'medsam',
 'sam2video',
 'medsam2',
 'sammed3d',
 'segvol',
 'vista3d',
 'usam2_t',
 'nninteractive']

LEGEND_MODEL_ALIASES = {'nninteractive_3dbbox': 'nninteractive'}

# --- Strategies -----------------------------------------------------------
ITER_COLS = ['iter_0',
 'iter_1',
 'iter_2',
 'iter_3',
 'iter_4',
 'iter_5',
 'iter_6',
 'iter_7',
 'iter_8',
 'iter_9',
 'iter_10']

# 3D interactive point curves: (model, strategy, prompt type)
POINT_CURVES = [('sam2video', 'point__interactive__3d__axial__axial_error__10steps', 'Point'),
 ('medsam2', 'point__interactive__3d__axial__axial_error__10steps', 'Point'),
 ('sammed3d', 'point__interactive__3d__axial__axial_error__10steps', 'Point'),
 ('segvol', 'point__interactive__3d__axial__axial_fn_error__10steps', 'Point'),
 ('vista3d', 'point__interactive__3d__axial__axial_error__10steps', 'Point'),
 ('usam2_t', 'point__interactive__3d__axial__axial_error__10steps', 'Point'),
 ('nninteractive', 'point__interactive__3d__axial__axial_error__10steps', 'Point')]  # FINAL 30 Nov (author 26 Nov): one axial scheme for all; SegVol positive-only

# Box + point curves of the main results. Benchmark v3 has none: nnInteractive's
# box + point curve is read with the other interaction types (PROMPTING_STYLE_STRATEGIES).
BOX_CURVES = []

POINT_STRATEGIES_BY_MODEL = {'sam2video': 'point__interactive__3d__axial__axial_error__10steps',
 'medsam2': 'point__interactive__3d__axial__axial_error__10steps',
 'sammed3d': 'point__interactive__3d__axial__axial_error__10steps',
 'segvol': 'point__interactive__3d__axial__axial_fn_error__10steps',
 'vista3d': 'point__interactive__3d__axial__axial_error__10steps',
 'usam2_t': 'point__interactive__3d__axial__axial_error__10steps',
 'nninteractive': 'point__interactive__3d__axial__axial_error__10steps'}  # FINAL 30 Nov: axial for all

# (model, strategy) -> strategy whose inference time stands in for it: the figure
# strategy ran untimed (shared GPUs), the stand-in on the timed host group.
TIME_STRATEGY_OVERRIDES = {}  # FINAL 30 Nov: every point run is timed (clean L40S runs)

# Box + point refinement (development figure 1): step 0 is the model's box of figure 3b,
# the ten corrections are points placed as in its point strategy. All timed runs.
# nnInteractive corrects on all axes / 3D error, its point strategy when the runs
# were made.
BOX_POINT_STRATEGIES_BY_MODEL = {
    **{model: 'box_point__interactive__2d_slice_wise__axial__axial_error__10steps'
       for model in TWO_D_MODELS},
    'sam2video': 'box_point__interactive__3d_single_slice__axial__all_axes_error__10steps',
    'medsam2': 'box_point__interactive__3d_single_slice__axial__axial_error__10steps',
    'nninteractive': 'box_point__interactive__3d_single_slice__all_axes__3d_error__10steps',
}

# Static one-slice box runs (dice_summary.csv), on the slice choice of each model's
# point strategy.
# SAM2 Video takes the axial box: its wrapper turns a coronal or sagittal box into
# zero-height boxes on every axial slice.
SINGLE_SLICE_BOX_STRATEGIES_BY_MODEL = {'sam2video': 'box__static__3d_single_slice__axial',
 'medsam2': 'box__static__3d_single_slice__axial',
 'usam2_t': 'box__static__3d_single_slice__axial',
 'nninteractive': 'box__static__3d_single_slice__axial'}  # FINAL 30 Nov (author 27 Nov): nnInteractive's box axial too

BOX_3D_STRATEGY = 'box__static__3d__3d'

TWO_D_POINT_STRATEGY = 'point__interactive__2d_slice_wise__axial__axial_error__10steps'

# Seconds per human interaction, by type, in the development figures (box + point,
# best configuration). The paper figures use one cost for every interaction
# (SECONDS_PER_INTERACTION in figure4_annotation_time.py, 1 s), which equals the
# point cost here.
INTERACTION_SECONDS = {'point': 1.0, 'box': 2.0, 'scribble': 3.0, 'lasso': 4.0}

# The point run of each model that ran on the timed host group (the point_interactive
# batch of scripts/generate_lsf_runs.py). The other sampling schemes ran untimed.
TIMED_POINT_STRATEGIES_BY_MODEL = {
    **{model: TWO_D_POINT_STRATEGY for model in TWO_D_MODELS},
    **POINT_STRATEGIES_BY_MODEL,
    **{model: time_strategy for (model, _), time_strategy in TIME_STRATEGY_OVERRIDES.items()},
}
# Every timed refinement run per model: its point run, its box + point run and
# nnInteractive's lasso-then-scribble run (development figure 2).
TIMED_STRATEGIES = {
    model: {
        strategy,
        *([BOX_POINT_STRATEGIES_BY_MODEL[model]] if model in BOX_POINT_STRATEGIES_BY_MODEL else []),
    }
    for model, strategy in TIMED_POINT_STRATEGIES_BY_MODEL.items()
}
TIMED_STRATEGIES['nninteractive'].add(
    'lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps'
)

# One-box interpolation: the object's 3D bounding box as the same 2D box on every
# axial slice of its z-range (figure 3b, "2D box per slice").
TWO_D_ONE_BOX_STRATEGY = 'box__static__2d_per_slice__3d__interpolation_1parts'
TWO_D_ONE_BOX_STRATEGIES = {model: TWO_D_ONE_BOX_STRATEGY
                            for model in TWO_D_BOX_MODELS}

PROMPTING_STYLE_STRATEGIES = [('box__interactive__3d_single_slice__all_axes__all_axes_error__10steps', '2D box'),
 ('box_point__interactive__3d_single_slice__all_axes__all_axes_error__10steps', '2D box + point'),
 ('lasso__interactive__3d_single_slice__all_axes__all_axes_error__10steps', 'Lasso'),
 ('lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps',
  'Lasso + scribble'),
 ('point__interactive__3d__axial__axial_error__10steps', 'Point'),  # FINAL 30 Nov: axial (= Fig. 3c)
 ('scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps', 'Scribble')]

# The point curve is taken from the main results, so panel d shows the same run as panel c.
PROMPTING_STYLE_SUBPLOT_B_OVERRIDES = {'Point': 'Point'}

PROMPTING_STYLE_MAIN_RESULT_OVERRIDES = {}

RANDOM_PROMPT_MODEL = 'nninteractive'

RANDOM_PROMPT_STRATEGY = 'random__interactive__3d_single_slice__random__3d_error__10steps'

RANDOM_PROMPT_LABEL = 'Random interaction'

# Free slot left by the dropped '2D box + point' style
RANDOM_PROMPT_INTERACTION_INDEX = 1

# 3D point sampling schemes, compared per model in supplementary figure 3:
# (scheme, label). The scheme is the strategy name between "3d__" and the error
# suffix - where the initial point is placed / which error a correction targets.
POINT_SAMPLING_SCHEMES = [('3d__3d', '3D / 3D'),
 ('all_axes__3d', 'All axes / 3D'),
 ('all_axes__all_axes', 'All axes / all axes'),
 ('axial__axial', 'Axial / axial')]

# Each panel is drawn in its model's colour, so a scheme is told apart by its
# line style. Dash lengths are in line widths, so they stay long enough to read
# once the figure is scaled down.
POINT_SAMPLING_STYLES = {'3d__3d': '-',
 'all_axes__3d': (0, (6.0, 2.6)),
 'all_axes__all_axes': (0, (0.1, 2.2)),
 'axial__axial': (0, (7.0, 2.4, 0.1, 2.4))}

# Scheme colours for figures that encode the scheme rather than the model
# (Okabe-Ito, colour-blind safe)
POINT_SAMPLING_COLORS = {'3d__3d': '#0072B2',
 'all_axes__3d': '#E69F00',
 'all_axes__all_axes': '#009E73',
 'axial__axial': '#CC79A7'}

# Random point prompting, beside the sampling schemes: neutral, as a baseline
RANDOM_POINT_COLOR = '#5A5A5A'

# Models shown with their false-negative-only runs (positive clicks only), the
# better setting for them; every other model is shown with its mixed-error runs.
POINT_SAMPLING_FN_ONLY_MODELS = ['segvol']


def point_sampling_strategy(scheme: str, fn_only: bool) -> str:
    """Strategy name of one sampling scheme, mixed-error or false-negative-only."""
    return f"point__interactive__3d__{scheme}_{'fn_' if fn_only else ''}error__10steps"


# Mean number of annotated slices: one 2D refinement step costs this
# many human interactions
# (benchmark v3: mean over the 25 datasets of mean_n_x in summary.csv; v2 was 54.78)
TWO_D_INTERACTION_X = 68.03181141703365  # FINAL: mean over the 31 datasets of mean_n_x (137+139 merged); 25 datasets: 73.9


# --- Shared helpers -------------------------------------------------------


@dataclass(frozen=True)
class FigurePaths:
    png: Path
    pdf: Path
    csv: Path


@contextmanager
def model_palette(colors: dict[str, str]):
    """Swap MODEL_COLORS for the duration of one render.

    The drawing code holds a reference to this dict, so it is updated in place
    rather than rebound, and restored afterwards.
    """
    original = dict(MODEL_COLORS)
    MODEL_COLORS.clear()
    MODEL_COLORS.update(colors)
    try:
        yield
    finally:
        MODEL_COLORS.clear()
        MODEL_COLORS.update(original)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")
    return pd.read_csv(path)


def style_axis(ax: plt.Axes) -> None:
    """The shared axis look: white ground, soft grid, no top/right spines."""
    ax.set_facecolor("white")
    ax.grid(axis="y", color="#D4D4D4", linewidth=0.9)
    ax.grid(axis="x", color="#E2E2E2", linewidth=0.7)
    ax.tick_params(axis="both", colors="#222222", labelsize=11)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#333333")
        ax.spines[side].set_linewidth(0.9)
    for side in ["right", "top"]:
        ax.spines[side].set_visible(False)
