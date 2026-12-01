# Third-party code and weights

interbench contains wrappers around the benchmarked methods, not the methods themselves. Their code is installed as a
package or fetched from the official repository at a pinned commit (`interbench fetch-upstream`), and keeps its own
license. Model weights are downloaded from the official releases and are subject to their own licenses and terms of
use, which can differ from those of the code.

| Method | Wrapper | Code | How it is obtained | Code license |
|---|---|---|---|---|
| Segment Anything | `sam` | facebookresearch/segment-anything | `pip install segment_anything` | Apache-2.0 |
| SAM 2.1 | `sam2`, `sam2video` | facebookresearch/sam2 | `pip install` from GitHub (extra `sam2`) | Apache-2.0 |
| SAM 3 (tracker) | `sam3`, `sam3video` | Hugging Face transformers (`Sam3Tracker*`) | `pip install transformers` | Apache-2.0 |
| MedSAM | `medsam` | [bowang-lab/MedSAM](https://github.com/bowang-lab/MedSAM) @ `f56b3f7` | `interbench fetch-upstream medsam` | Apache-2.0 |
| MedSAM2 | `medsam2` | [bowang-lab/MedSAM2](https://github.com/bowang-lab/MedSAM2) @ `0037c91` (model config) on the SAM 2 package | `interbench fetch-upstream medsam2` | Apache-2.0 |
| SAM-Med2D | `sammed2d` | [OpenGVLab/SAM-Med2D](https://github.com/OpenGVLab/SAM-Med2D) @ `b2e2188` | `interbench fetch-upstream sammed2d` | Apache-2.0 |
| SAM-Med3D | `sammed3d` | [uni-medical/SAM-Med3D](https://github.com/uni-medical/SAM-Med3D) @ `1ebf2fe` | `interbench fetch-upstream sammed3d` | Apache-2.0 |
| SegVol | `segvol` | [BAAI-DCAI/SegVol](https://github.com/BAAI-DCAI/SegVol) @ `733f71f`; tokenizer files of the Hugging Face release `BAAI/SegVol` | `interbench fetch-upstream segvol` | MIT |
| VISTA3D | `vista3d` | [Project-MONAI/VISTA](https://github.com/Project-MONAI/VISTA) @ `f73d7c2` | `interbench fetch-upstream vista3d` | Apache-2.0 |
| ScribblePrompt | `scribbleprompt` | halleewong/ScribblePrompt | `pip install` from GitHub (extra `scribbleprompt`) | Apache-2.0 |
| µSAM2 | `usam2_*` | computational-cell-analytics/micro-sam 2.0.1 | `pip install --no-deps micro_sam==2.0.1` | MIT |
| nnInteractive | `nninteractive*` | MIC-DKFZ/nnInteractive | `pip install nninteractive` | Apache-2.0 |

Where a wrapper adapts upstream behaviour (a renamed library argument, a checkpoint loading option), the adaptation is
made in the wrapper and documented there; the upstream code itself is used unmodified.
`src/interbench/models/sam2_npz_predictor.py` follows `SAM2VideoPredictorNPZ` of MedSAM2 (Apache-2.0): a SAM 2 video
predictor that takes preprocessed frames instead of a video file.
