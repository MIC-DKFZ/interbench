# Third-party code and weights

interbench contains wrappers around the benchmarked methods, not the methods themselves. Their code is installed as a
package or fetched from the official repository at a pinned commit (`interbench fetch-upstream`), and keeps its own
license. Model weights are downloaded from the official releases and are subject to their own licenses and terms of
use, which can differ from those of the code.

## Code

| Method | Wrapper | Code | Version used | How it is obtained | Code license |
|---|---|---|---|---|---|
| Segment Anything | `sam` | [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything) | 1.0 | `pip install segment_anything` (extra `sam`) | Apache-2.0 |
| SAM 2.1 | `sam2`, `sam2video` | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) | `2b90b9f` | pinned in the extras `sam2`, `sam2video`, `medsam2`, `usam2` | Apache-2.0 |
| SAM 3 (tracker) | `sam3`, `sam3video` | Hugging Face transformers (`Sam3Tracker*`) | transformers 5.24 | `pip install transformers` (extra `sam3`) | Apache-2.0 |
| MedSAM | `medsam` | [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM) | `f56b3f7` | `interbench fetch-upstream medsam` | Apache-2.0 |
| MedSAM2 | `medsam2` | [bowang-lab/MedSAM2](https://github.com/bowang-lab/MedSAM2) (model config) on the SAM 2 package | `0037c91` | `interbench fetch-upstream medsam2` | Apache-2.0 |
| SAM-Med2D | `sammed2d` | [OpenGVLab/SAM-Med2D](https://github.com/OpenGVLab/SAM-Med2D) | `b2e2188` | `interbench fetch-upstream sammed2d` | Apache-2.0 |
| SAM-Med3D | `sammed3d` | [uni-medical/SAM-Med3D](https://github.com/uni-medical/SAM-Med3D) | `1ebf2fe` | `interbench fetch-upstream sammed3d` | Apache-2.0 |
| SegVol | `segvol` | [BAAI-DCAI/SegVol](https://github.com/BAAI-DCAI/SegVol), tokenizer files of the Hugging Face release `BAAI/SegVol` | `733f71f` | `interbench fetch-upstream segvol` | MIT |
| VISTA3D | `vista3d` | [Project-MONAI/VISTA](https://github.com/Project-MONAI/VISTA) | `f73d7c2` | `interbench fetch-upstream vista3d` | Apache-2.0 |
| ScribblePrompt | `scribbleprompt` | [halleewong/ScribblePrompt](https://github.com/halleewong/ScribblePrompt) | `182c449` | pinned in the extra `scribbleprompt` | Apache-2.0 |
| µSAM2 | `usam2_*` | [computational-cell-analytics/micro-sam](https://github.com/computational-cell-analytics/micro-sam) | 2.0.1 | `pip install --no-deps micro_sam==2.0.1` | MIT |
| nnInteractive | `nninteractive*` | [MIC-DKFZ/nnInteractive](https://github.com/MIC-DKFZ/nnInteractive) | 2.7.1 | `pip install nninteractive` (extra `nninteractive`) | Apache-2.0 |

The upstream code is used unmodified. Where a wrapper needs a different behaviour (a renamed library argument, a
checkpoint loading option, a patched helper), the change is made at runtime in the wrapper and documented in
[`src/interbench/models/README.md`](src/interbench/models/README.md).

## Code adapted from the methods

A few pieces of interbench follow upstream code closely. Each file names its source.

| interbench | Adapted from | License |
|---|---|---|
| `src/interbench/models/sam2_npz_predictor.py` | `SAM2VideoPredictorNPZ` of MedSAM2, itself based on SAM 2's `SAM2VideoPredictor`: a SAM 2 video predictor that takes preprocessed frames instead of a video file | Apache-2.0 |
| `src/interbench/models/medsam2_build.py` | MedSAM2's `build_sam2_video_predictor_npz` | Apache-2.0 |
| `_ResizeLongestSide` in `src/interbench/models/sam.py` | Segment Anything's `ResizeLongestSide` | Apache-2.0 |
| `_SAM2Transforms` in `src/interbench/models/sam2.py` | SAM 2's `SAM2Transforms` | Apache-2.0 |

## Weights

The sources of the model weights and where interbench expects them are listed in
[`src/interbench/models/README.md`](src/interbench/models/README.md#weights). Several of them come with terms that
differ from the code license (for example non-commercial or research-only use, or gated access). Check the terms at
each source before using the weights.
