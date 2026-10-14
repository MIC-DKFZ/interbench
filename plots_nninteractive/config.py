"""Configuration for the paper figures: paths, palettes and the model
and strategy definitions every figure draws from.

Everything a new figure needs to know about *what* to plot lives here; how it is
drawn lives in ``style.py`` and ``panels.py``, and how it is loaded in
``tables.py``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# --- Inputs and outputs ---------------------------------------------------
# Per-model results: dice_summary*, time_summary*
INPUT_DIR = Path("/path/to/results/interbench_final/results_only")

# Interaction-type curves (lasso, lasso then scribble, scribble, random). These
# were run outside this repository, so collect_results cannot produce them; they
# are imported into results_only by interbench.evaluation.import_iteration_types.
ITERATION_TYPES_INPUT = INPUT_DIR / "dice_summary_interactive_dense_iteration_types.csv"


OUTPUT_DIR = Path("/path/to/plots/interbench_plots_final")

FIGURE_DPI = 150
PNG_EXPORT_DPI = 600

# --- Naming and colour ----------------------------------------------------
# Published spelling of each model
MODEL_DISPLAY = {'sam': 'SAM',
 'sam2': 'SAM2',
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
 'nninteractive_dev': 'nnInteractive_dev',
 'nninteractivev2': 'nnInteractivev2'}

# One distinct hue per model - used by the paper figures
MODEL_COLORS_CLASSIC = {'sam': '#4E9CB3',
 'sam2': '#4C78A8',
 'sam2video': '#7E6AAE',
 'medsam': '#D8B365',
 'medsam2': '#D98E45',
 'sammed2d': '#A6A65A',
 'sammed3d': '#59A14F',
 'scribbleprompt': '#8D6E63',
 'segvol': '#8C8C8C',
 'vista3d': '#C77DAA',
 'nninteractive': '#C44E52',
 'nninteractive_3dbbox': '#C44E52',
 'nninteractive_dev': '#E3A1A3',
 'nninteractivev2': '#D88487'}

# Alternative: a green ramp for 2D models, a blue one for 3D
MODEL_COLORS_RAMP = {'sam': '#e6d24a',
 'sam2': '#b2c445',
 'sammed2d': '#7fb640',
 'scribbleprompt': '#4d903f',
 'medsam': '#1c6b3f',
 'sam2video': '#86dbb0',
 'medsam2': '#5ab5af',
 'sammed3d': '#2f8fae',
 'segvol': '#2c6490',
 'vista3d': '#2a3a72',
 'nninteractive': '#d14a61',
 'nninteractive_3dbbox': '#d14a61',
 'nninteractive_dev': '#e9825f',
 'nninteractivev2': '#9e3474'}

# What the paper uses: classic hues, with nnInteractive taken from the
# interaction ramp so it matches the Point curve
MODEL_COLORS_HYBRID = {'sam': '#4E9CB3',
 'sam2': '#4C78A8',
 'sam2video': '#7E6AAE',
 'medsam': '#D8B365',
 'medsam2': '#D98E45',
 'sammed2d': '#A6A65A',
 'sammed3d': '#59A14F',
 'scribbleprompt': '#8D6E63',
 'segvol': '#8C8C8C',
 'vista3d': '#C77DAA',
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
THREE_D_POINT_MODELS = ['sam2video', 'medsam2', 'sammed3d', 'segvol', 'vista3d', 'nninteractive']

# 2D models with a per-slice point strategy
TWO_D_POINT_MODELS = ['sam', 'sam2', 'sammed2d', 'scribbleprompt']

TWO_D_MODELS = ['sam', 'sam2', 'sammed2d', 'scribbleprompt']

TWO_D_BOX_MODELS = ['sam', 'sam2', 'medsam', 'sammed2d', 'scribbleprompt']

SINGLE_SLICE_BOX_MODELS = ['sam2video', 'medsam2', 'nninteractive']

BOX_3D_MODELS = ['segvol', 'nninteractive_3dbbox']

# Order of the shared model legend, and of the x groups in figure 2
LEGEND_MODEL_ORDER = ['sam',
 'sam2',
 'sammed2d',
 'scribbleprompt',
 'medsam',
 'sam2video',
 'medsam2',
 'sammed3d',
 'segvol',
 'vista3d',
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
POINT_CURVES = [('sam2video', 'point__interactive__3d__all_axes__all_axes_error__10steps', 'Point'),
 ('medsam2', 'point__interactive__3d__axial__axial_error__10steps', 'Point'),
 ('sammed3d', 'point__interactive__3d__3d__3d_error__10steps', 'Point'),
 ('segvol', 'point__interactive__3d__3d__3d_fn_error__10steps', 'Point'),
 ('vista3d', 'point__interactive__3d__axial__axial_error__10steps', 'Point'),
 ('nninteractive', 'point__interactive__3d__all_axes__3d_error__10steps', 'Point')]

# Box + point curves, used when building the prompting-style reference table
BOX_CURVES = [('sam2video',
  'box_point__interactive__3d_single_slice__axial__axial_error__10steps',
  'Box + point'),
 ('medsam2',
  'box_point__interactive__3d_single_slice__axial__axial_fn_error__10steps',
  'Box + point'),
 ('nninteractive',
  'box_point__interactive__3d_single_slice__all_axes__all_axes_error__10steps',
  'Box + point')]

POINT_STRATEGIES_BY_MODEL = {'sam2video': 'point__interactive__3d__all_axes__all_axes_error__10steps',
 'medsam2': 'point__interactive__3d__axial__axial_error__10steps',
 'sammed3d': 'point__interactive__3d__3d__3d_error__10steps',
 'segvol': 'point__interactive__3d__3d__3d_fn_error__10steps',
 'vista3d': 'point__interactive__3d__axial__axial_error__10steps',
 'nninteractive': 'point__interactive__3d__all_axes__3d_error__10steps'}

# (model, strategy) -> strategy whose inference time stands in for it. MedSAM2's
# mixed-error run was timed on a different device than every other model, so its
# time comes from the false-negative-only run of the same scheme, which shares
# the hardware of the rest; its Dice still comes from the mixed-error run.
TIME_STRATEGY_OVERRIDES = {('medsam2', 'point__interactive__3d__axial__axial_error__10steps'):
 'point__interactive__3d__axial__axial_fn_error__10steps'}

SINGLE_SLICE_BOX_STRATEGIES_BY_MODEL = {'sam2video': 'box_point__interactive__3d_single_slice__axial__axial_error__10steps',
 'medsam2': 'box_point__interactive__3d_single_slice__axial__axial_fn_error__10steps',
 'nninteractive': 'box_point__interactive__3d_single_slice__all_axes__all_axes_error__10steps'}

BOX_3D_STRATEGY = 'box__static__3d__3d'

TWO_D_POINT_STRATEGY = 'point__interactive__2d_slice_wise__axial__axial_error__10steps'

# One-box interpolation, one box per slice. SAM and SAM2 ran under an earlier name
# for the same strategy (...interpolation_1parts__from_3d, identical prompts); they
# were renamed when copied into results_only, so every model now shares this one.
TWO_D_ONE_BOX_STRATEGY = 'box__static__2d_per_slice__3d__interpolation_1parts'
TWO_D_ONE_BOX_STRATEGIES = {model: TWO_D_ONE_BOX_STRATEGY
                            for model in ['sam', 'sam2', 'medsam', 'sammed2d', 'scribbleprompt']}

PROMPTING_STYLE_STRATEGIES = [('box__interactive__3d_single_slice__stochastic__3d_error__10steps', '2D box'),
 ('box_point__interactive__3d_single_slice__stochastic__3d_error__10steps', '2D box + point'),
 ('lasso__interactive__3d_single_slice__all_axes__all_axes_error__10steps', 'Lasso'),
 ('lasso_then_scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps',
  'Lasso + scribble'),
 ('point__interactive__3d__stochastic__3d_error__10steps', 'Point'),
 ('scribble__interactive__3d_single_slice__all_axes__all_axes_error__10steps', 'Scribble')]

PROMPTING_STYLE_SUBPLOT_B_OVERRIDES = {'2D box + point': 'Box + point', 'Point': 'Point'}

PROMPTING_STYLE_MAIN_RESULT_OVERRIDES = {'2D box': 'box__interactive__3d_single_slice__all_axes__all_axes_error__10steps'}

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
TWO_D_INTERACTION_X = 54.7786997515219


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
