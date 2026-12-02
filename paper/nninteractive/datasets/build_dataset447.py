"""Build Dataset447_MacrophageA431_mito_manual: the bundled manual mitochondria annotations plus their image tiles.

    python paper/nninteractive/datasets/build_dataset447.py [--out $INTERBENCH_DATA] [--download-dir DIR]

The images are crops of the FIB-SEM volume of EMPIAR-13420 (data/FIB/240801_HumanMP_Control, 2888 slices of
1054 x 5408 px, uint8, 6 x 6 x 12 nm). The script downloads the 2,123 slices the 14 tiles need (about 3 GB, over https,
resumable: slices already in the download folder are not fetched again), crops each tile as listed in tiles.tsv
(zero-based, stop exclusive), checks every crop against the checksum of the image we benchmarked, and writes the
dataset in nnU-Net layout to ``<out>/Dataset447_MacrophageA431_mito_manual`` (images as we used them: uint8, spacing
(6, 6, 12) nm, origin 0, identity direction), next to the annotations from this folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent / "Dataset447_MacrophageA431_mito_manual"
NAME = HERE.name
URL = ("https://ftp.ebi.ac.uk/empiar/world_availability/13420/data/FIB/240801_HumanMP_Control/dataset/TIFs/"
       "240801_HumanMP_Control_{:04d}.tif")  # file number = zero-based slice + 1
SLICE_SHAPE = (1054, 5408)
SPACING_XYZ_NM = (6.0, 6.0, 12.0)


def tiles() -> list[dict]:
    with open(HERE / "tiles.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        for k in ("z0", "z1", "y0", "y1", "x0", "x1"):
            r[k] = int(r[k])
    return rows


def slice_path(download_dir: Path, z: int) -> Path:
    return download_dir / os.path.basename(URL.format(z + 1))


def read_slice(path: Path) -> np.ndarray:
    a = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    if a.shape != SLICE_SHAPE or a.dtype != np.uint8:
        raise ValueError(f"{path}: {a.shape} {a.dtype}, expected {SLICE_SHAPE} uint8")
    return a


def fetch(z: int, download_dir: Path, tries: int = 10) -> None:
    path = slice_path(download_dir, z)
    if path.is_file():
        return
    tmp = path.with_suffix(".part")
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(URL.format(z + 1), timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            read_slice(tmp)  # complete and decodable
            tmp.rename(path)
            return
        except Exception as e:  # network errors, truncated files
            if attempt == tries - 1:
                raise RuntimeError(f"slice {z}: {URL.format(z + 1)} failed: {e}") from e
            time.sleep(min(60, 5 * (attempt + 1)))


def build(out: Path, download_dir: Path, workers: int, cases: list[str] | None = None) -> Path:
    rows = [r for r in tiles() if not cases or r["case"] in cases]
    if cases and len(rows) != len(set(cases)):
        raise ValueError(f"unknown cases: {sorted(set(cases) - {r['case'] for r in rows})}")
    needed = sorted({z for r in rows for z in range(r["z0"], r["z1"])})
    download_dir.mkdir(parents=True, exist_ok=True)
    todo = [z for z in needed if not slice_path(download_dir, z).is_file()]
    print(f"{len(needed)} slices needed, {len(todo)} to download to {download_dir}", flush=True)
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(lambda z: fetch(z, download_dir), todo), 1):
            if i % 100 == 0 or i == len(todo):
                print(f"  downloaded {i}/{len(todo)}", flush=True)

    ds = out / NAME
    (ds / "imagesTr").mkdir(parents=True, exist_ok=True)
    (ds / "labelsTr").mkdir(parents=True, exist_ok=True)
    for r in rows:
        case = r["case"]
        image_path = ds / "imagesTr" / f"{case}_0000.nii.gz"
        with ThreadPoolExecutor(workers) as pool:
            crops = list(pool.map(lambda z: read_slice(slice_path(download_dir, z))[r["y0"]:r["y1"], r["x0"]:r["x1"]],
                                  range(r["z0"], r["z1"])))
        arr = np.ascontiguousarray(np.stack(crops))
        md5 = hashlib.md5(arr.tobytes()).hexdigest()
        if md5 != r["image_md5"]:
            raise ValueError(f"{case}: image checksum {md5}, expected {r['image_md5']} (source changed?)")
        im = sitk.GetImageFromArray(arr)
        im.SetSpacing(SPACING_XYZ_NM)
        im.SetOrigin((0.0, 0.0, 0.0))
        im.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
        sitk.WriteImage(im, str(image_path), useCompression=True)
        shutil.copy(HERE / r["label_file"], ds / "labelsTr" / f"{case}.nii.gz")
        print(f"  {case}: {arr.shape}, checksum ok", flush=True)
    for name in ("dataset.json", "dataset_interbench.json", "tiles.tsv", "README.md", "LICENSE"):
        if (HERE / name).is_file():
            shutil.copy(HERE / name, ds / name)
    print(f"done: {ds}")
    return ds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=os.environ.get("INTERBENCH_DATA"),
                   help="datasets folder (default: $INTERBENCH_DATA)")
    p.add_argument("--download-dir", type=Path, default=None,
                   help="where the source slices go (default: <out>/.downloads/EMPIAR-13420; delete it afterwards)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--cases", nargs="*", default=None, help="only these tiles (case names in tiles.tsv)")
    a = p.parse_args()
    if a.out is None:
        p.error("--out or $INTERBENCH_DATA is required")
    out = Path(a.out)
    build(out, a.download_dir or out / ".downloads" / "EMPIAR-13420", a.workers, a.cases)


if __name__ == "__main__":
    main()
