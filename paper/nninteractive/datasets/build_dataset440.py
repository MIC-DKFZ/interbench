"""Build Dataset440_AIVE_HeLa_nuclei_26nm: the bundled nucleus labels plus their images, downloaded from EMPIAR-12885.

    python paper/nninteractive/datasets/build_dataset440.py [--out $INTERBENCH_DATA] [--download-dir DIR]

The images are the three HeLa FIB-SEM overview volumes of EMPIAR-12885 (uint8 ImageJ TIFF stacks, 6.5104 x 6.5104 x
10 nm, about 5 GB in total; downloads resume where they stopped). Each volume is cropped to a multiple of (3, 4, 4)
(z, y, x; at most 2 / 3 voxels dropped at the high end of an axis) and reduced by the mean of each 3 x 4 x 4 block,
rounded, to 30 x 26 x 26 nm. Every image is checked against the checksum of the one we benchmarked and written in
nnU-Net layout to ``<out>/Dataset440_AIVE_HeLa_nuclei_26nm`` (spacing x the factors, origin at the centre of the
first block), next to the labels from this folder.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent / "Dataset440_AIVE_HeLa_nuclei_26nm"
NAME = HERE.name
URLS = (  # EBI, then the PDBj mirror
    "https://ftp.ebi.ac.uk/empiar/world_availability/12885/data/{}",
    "https://ftp.empiar.pdbj.org/archive/12885/data/{}",
)
FACTORS = (3, 4, 4)  # z, y, x
SPACING_XYZ_NM = tuple(float(np.float32(v)) for v in (6.5104, 6.5104, 10.0))  # as stored in the full-resolution files


def cases() -> list[dict]:
    with open(HERE / "cases.tsv") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _remote_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=120) as r:
        return int(r.headers["Content-Length"])


def fetch(source_file: str, download_dir: Path, tries: int = 20) -> Path:
    """Download one source file (resumable with range requests); returns its path."""
    path = download_dir / source_file.split("/")[-1].replace("%20", "_")
    if path.is_file():
        return path
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(tries):
        url = URLS[attempt % len(URLS)].format(source_file)
        try:
            size = _remote_size(url)
            have = part.stat().st_size if part.exists() else 0
            if have < size:
                req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
                with urllib.request.urlopen(req, timeout=300) as r, open(part, "ab") as f:
                    if r.status != 206 and have:  # no range support: start over
                        f.truncate(0)
                    shutil.copyfileobj(r, f, length=1 << 22)
            if part.stat().st_size != size:
                raise IOError(f"{part.stat().st_size} of {size} bytes")
            part.rename(path)
            return path
        except Exception as e:  # network errors, short reads
            if attempt == tries - 1:
                raise RuntimeError(f"{source_file}: download failed: {e}") from e
            print(f"  retry {attempt + 1} {source_file}: {e}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    raise AssertionError


def read_stack(path: Path, shape_zyx: tuple) -> np.ndarray:
    try:
        import tifffile
    except ImportError as e:
        raise ImportError("reading the source TIFF stacks needs tifffile: pip install tifffile") from e
    arr = tifffile.memmap(str(path), mode="r")  # uncompressed ImageJ stack
    if arr.shape != shape_zyx or arr.dtype != np.uint8:
        raise ValueError(f"{path}: {arr.shape} {arr.dtype}, expected {shape_zyx} uint8")
    return arr


def block_mean(arr: np.ndarray, f: tuple, chunk: int = 16) -> np.ndarray:
    """Mean over blocks of f (shape a multiple of f), in z chunks: as skimage's downscale_local_mean."""
    nz, ny, nx = (s // k for s, k in zip(arr.shape, f))
    out = np.empty((nz, ny, nx), dtype=np.float64)
    for z0 in range(0, nz, chunk):
        z1 = min(nz, z0 + chunk)
        blk = np.asarray(arr[z0 * f[0]:z1 * f[0]]).astype(np.float32)
        out[z0:z1] = blk.reshape(z1 - z0, f[0], ny, f[1], nx, f[2]).mean(axis=(1, 3, 5), dtype=np.float64)
    return out


def downscale(raw: np.ndarray) -> sitk.Image:
    crop = tuple(slice(0, (s // k) * k) for s, k in zip(raw.shape, FACTORS))
    small = np.clip(np.round(block_mean(raw[crop], FACTORS)), 0, 255).astype(np.uint8)
    fx = np.array(FACTORS[::-1], dtype=float)  # x, y, z
    im = sitk.GetImageFromArray(small)
    im.SetSpacing(tuple(np.array(SPACING_XYZ_NM) * fx))
    im.SetOrigin(tuple((fx - 1) / 2 * np.array(SPACING_XYZ_NM)))  # centre of the first block (identity direction)
    im.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    return im


def build(out: Path, download_dir: Path, selected: list[str] | None = None) -> Path:
    rows = [r for r in cases() if not selected or r["case"] in selected]
    if selected and len(rows) != len(set(selected)):
        raise ValueError(f"unknown cases: {sorted(set(selected) - {r['case'] for r in rows})}")
    download_dir.mkdir(parents=True, exist_ok=True)
    ds = out / NAME
    (ds / "imagesTr").mkdir(parents=True, exist_ok=True)
    (ds / "labelsTr").mkdir(parents=True, exist_ok=True)
    for r in rows:
        case = r["case"]
        print(f"{case}: downloading {r['source_file']}", flush=True)
        path = fetch(r["source_file"], download_dir)
        shape = tuple(int(v) for v in r["source_shape_zyx"].split("x"))
        im = downscale(read_stack(path, shape))
        md5 = hashlib.md5(sitk.GetArrayViewFromImage(im).tobytes()).hexdigest()
        if md5 != r["image_md5"]:
            raise ValueError(f"{case}: image checksum {md5}, expected {r['image_md5']} (source changed?)")
        sitk.WriteImage(im, str(ds / "imagesTr" / f"{case}_0000.nii.gz"), useCompression=True)
        shutil.copy(HERE / r["label_file"], ds / "labelsTr" / f"{case}.nii.gz")
        print(f"  {case}: {im.GetSize()[::-1]}, checksum ok", flush=True)
    for name in ("dataset.json", "dataset_interbench.json", "cases.tsv", "README.md"):
        shutil.copy(HERE / name, ds / name)
    print(f"done: {ds}")
    return ds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=os.environ.get("INTERBENCH_DATA"),
                   help="datasets folder (default: $INTERBENCH_DATA)")
    p.add_argument("--download-dir", type=Path, default=None,
                   help="where the source files go (default: <out>/.downloads/EMPIAR-12885; delete it afterwards)")
    p.add_argument("--cases", nargs="*", default=None, help="only these cases (names in cases.tsv)")
    a = p.parse_args()
    if a.out is None:
        p.error("--out or $INTERBENCH_DATA is required")
    out = Path(a.out)
    build(out, a.download_dir or out / ".downloads" / "EMPIAR-12885", a.cases)


if __name__ == "__main__":
    main()
