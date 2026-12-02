"""Build Dataset441_EtchACell_HeLa_nuclei_40nm from its public sources: images and labels are both downloaded.

    python paper/nninteractive/datasets/build_dataset441.py [--out $INTERBENCH_DATA] [--download-dir DIR]

Sources: the 18 regions of interest (ROIs) of the HeLa SBF-SEM benchmark EMPIAR-10478 (uncompressed TIFF stacks, uint8,
10 x 10 x 50 nm, about 17 GB) and the consensus nuclear envelope traces of BioStudies S-BSST448 (Aggregations.zip,
28 MB). The labels are not redistributed here (their licence is unknown); this script rebuilds them. Per ROI (see
README.md and cases.tsv):

1. nucleus = the envelope (trace > 0) closed per slice with a disk of radius 5 and filled per slice and in 3D (the
   procedure of µSAM2's evaluation data), on the y/x bounding box of the envelope plus a 16 px margin;
2. crop in z to the traced slices, minus the wrong end slices of four ROIs (``z0``, ``z1`` in cases.tsv);
3. target = the 26-connected components of >= 100 voxels (one per ROI), labelled 1;
4. 40 nm in-plane: y and x cropped to a multiple of 4, image = mean of each 1 x 4 x 4 block rounded to uint8, label =
   1 where at least half of the block is nucleus; spacing (40, 40, 50) nm, origin at the centre of the first block.

Every image and label array is checked against the checksums of the dataset we benchmarked (cases.tsv). Downloads are
resumable: files already in the download folder are not fetched again.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
from skimage.morphology import disk

HERE = Path(__file__).resolve().parent / "Dataset441_EtchACell_HeLa_nuclei_40nm"
NAME = HERE.name
RAW_URL = "https://ftp.ebi.ac.uk/empiar/world_availability/10478/data/ROIs/{roi}.tiff"
LABEL_URL = "https://ftp.ebi.ac.uk/biostudies/fire/S-BSST/S-BSSTxxx448/S-BSST448/Files/Aggregations.zip"
SPACING_XYZ_NM = (10.0, 10.0, 50.0)  # EMPIAR-10478: 10 nm pixels, 50 nm slices
FACTORS = (1, 4, 4)  # z, y, x
CLOSING_RADIUS = 5
BBOX_MARGIN = 16
MIN_VOXELS = 100
USER_AGENT = "interbench-dataset-builder"


def cases() -> list[dict]:
    with open(HERE / "cases.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        for k in ("z0", "z1", "traced_z0", "traced_z1"):
            r[k] = int(r[k])
    return rows


# ---------------------------------------------------------------------------------------------------------------- #
# Downloads
# ---------------------------------------------------------------------------------------------------------------- #


def fetch(url: str, dest: Path, tries: int = 20) -> Path:
    """Download *url* to *dest* (resumable, retried); the size must match the server's."""
    if dest.is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(tries):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {"User-Agent": USER_AGENT}
            if have:
                headers["Range"] = f"bytes={have}-"
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=300) as r:
                if have and r.status == 206:
                    total = int(r.headers["Content-Range"].rsplit("/", 1)[1])
                    mode = "ab"
                else:  # a full response (also when the server ignores the range)
                    total = int(r.headers["Content-Length"])
                    mode = "wb"
                with open(part, mode) as f:
                    shutil.copyfileobj(r, f, length=1 << 22)
            size = part.stat().st_size
            if size != total:
                raise OSError(f"incomplete: {size} of {total} bytes")
            part.rename(dest)
            return dest
        except Exception as e:  # network errors, truncated transfers
            if attempt == tries - 1:
                raise RuntimeError(f"{url} failed: {e}") from e
            print(f"  retry {attempt + 1} {url}: {e}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    return dest


def fetch_labels(download_dir: Path) -> Path:
    zp = fetch(LABEL_URL, download_dir / "Aggregations.zip")
    with zipfile.ZipFile(zp) as z:
        bad = z.testzip()
        if bad is not None:
            zp.unlink()
            raise OSError(f"{zp}: corrupt member {bad}; deleted, run again")
    return zp


def read_stack(path: Path) -> np.ndarray:
    a = sitk.GetArrayFromImage(sitk.ReadImage(str(path)))
    if a.ndim != 3 or a.dtype != np.uint8:
        raise ValueError(f"{path}: {a.shape} {a.dtype}, expected a uint8 stack")
    return a


def read_envelope(zp: Path, roi: str, work: Path) -> np.ndarray:
    tif = work / f"{roi}_envelope.tiff"
    with zipfile.ZipFile(zp) as z, z.open(f"{roi}.tiff") as src, open(tif, "wb") as dst:
        shutil.copyfileobj(src, dst)
    try:
        return read_stack(tif) > 0
    finally:
        tif.unlink()


# ---------------------------------------------------------------------------------------------------------------- #
# Labels and images
# ---------------------------------------------------------------------------------------------------------------- #


def fill_nucleus(envelope: np.ndarray) -> np.ndarray:
    """Envelope -> nucleus: per-slice closing (disk 5), then per-slice and 3D hole filling, on the y/x bounding box
    of the envelope plus a margin (the same result as on the whole array: margin > 2 x closing radius)."""
    yy = np.nonzero(envelope.any(axis=(0, 2)))[0]
    xx = np.nonzero(envelope.any(axis=(0, 1)))[0]
    y0, y1 = max(yy[0] - BBOX_MARGIN, 0), min(yy[-1] + 1 + BBOX_MARGIN, envelope.shape[1])
    x0, x1 = max(xx[0] - BBOX_MARGIN, 0), min(xx[-1] + 1 + BBOX_MARGIN, envelope.shape[2])
    env = ndimage.binary_closing(envelope[:, y0:y1, x0:x1], structure=disk(CLOSING_RADIUS)[None])
    filled = np.stack([ndimage.binary_fill_holes(plane) for plane in env])
    filled |= ndimage.binary_fill_holes(env)
    out = np.zeros(envelope.shape, bool)
    out[:, y0:y1, x0:x1] = filled
    return out


def target(seg: np.ndarray) -> np.ndarray:
    """26-connected components of >= MIN_VOXELS voxels as label 1 (smaller specks of the closing dropped), computed on
    the bounding box of the mask (bounded memory)."""
    nz = [np.flatnonzero(seg.any(axis=tuple(a for a in range(3) if a != ax))) for ax in range(3)]
    box = tuple(slice(int(i[0]), int(i[-1]) + 1) for i in nz)
    cc, n = ndimage.label(seg[box], structure=np.ones((3, 3, 3), bool))
    sizes = np.bincount(cc.ravel(), minlength=n + 1)
    keep = np.flatnonzero(sizes >= MIN_VOXELS)
    keep = keep[keep > 0]
    if len(keep) != 1:
        raise ValueError(f"expected one nucleus of >= {MIN_VOXELS} voxels, found {len(keep)}")
    out = np.zeros(seg.shape, np.uint8)
    out[box] = cc == keep[0]
    return out


def block_mean(arr: np.ndarray, f: tuple, chunk: int = 16) -> np.ndarray:
    """Mean of every f-block of an array whose shape is a multiple of f, in z chunks (bounded memory)."""
    nz, ny, nx = (s // k for s, k in zip(arr.shape, f))
    out = np.empty((nz, ny, nx), dtype=np.float64)
    for z0 in range(0, nz, chunk):
        z1 = min(nz, z0 + chunk)
        blk = arr[z0 * f[0]:z1 * f[0]].astype(np.float32)
        out[z0:z1] = blk.reshape(z1 - z0, f[0], ny, f[1], nx, f[2]).mean(axis=(1, 3, 5), dtype=np.float64)
    return out


def downscale(img: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    crop = tuple(slice(0, (s // k) * k) for s, k in zip(img.shape, FACTORS))
    img, lab = img[crop], lab[crop]
    small_img = np.clip(np.round(block_mean(img, FACTORS)), 0, 255).astype(np.uint8)
    small_lab = (block_mean((lab == 1).view(np.uint8), FACTORS) >= 0.5).astype(np.uint8)
    return small_img, small_lab


def write(arr: np.ndarray, path: Path) -> None:
    fx = np.array(FACTORS[::-1], dtype=float)  # x, y, z
    spacing = np.array(SPACING_XYZ_NM)
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing(tuple(spacing * fx))
    im.SetOrigin(tuple((fx - 1) / 2 * spacing))  # centre of the first block (identity direction)
    im.SetDirection((1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    sitk.WriteImage(im, str(path), useCompression=True)


def md5(arr: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


def build_case(r: dict, zp: Path, download_dir: Path, ds: Path) -> None:
    roi, case = r["roi"], r["case"]
    filled = fill_nucleus(read_envelope(zp, roi, download_dir))
    zs = np.flatnonzero(filled.any(axis=(1, 2)))
    if (int(zs[0]), int(zs[-1]) + 1) != (r["traced_z0"], r["traced_z1"]) or len(zs) != zs[-1] + 1 - zs[0]:
        raise ValueError(f"{roi}: traced slices {zs[0]}-{zs[-1]}, expected {r['traced_z0']}-{r['traced_z1'] - 1}")
    lab = target(filled[r["z0"]:r["z1"]])
    del filled
    img = read_stack(download_dir / f"{roi}.tiff")[r["z0"]:r["z1"]]
    if img.shape != lab.shape:
        raise ValueError(f"{roi}: image {img.shape} and label {lab.shape} differ")
    small_img, small_lab = downscale(img, lab)
    for what, arr in (("image", small_img), ("label", small_lab)):
        if md5(arr) != r[f"{what}_md5"]:
            raise ValueError(f"{case}: {what} checksum {md5(arr)}, expected {r[what + '_md5']} (source changed?)")
    write(small_img, ds / "imagesTr" / f"{case}_0000.nii.gz")
    write(small_lab, ds / "labelsTr" / f"{case}.nii.gz")
    print(f"  {case}: {small_img.shape}, checksums ok", flush=True)


def build(out: Path, download_dir: Path, workers: int, selected: list[str] | None = None) -> Path:
    rows = [r for r in cases() if not selected or r["case"] in selected or r["roi"] in selected]
    if selected and len(rows) != len(set(selected)):
        known = {r["case"] for r in rows} | {r["roi"] for r in rows}
        raise ValueError(f"unknown cases: {sorted(set(selected) - known)}")
    download_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading to {download_dir}", flush=True)
    zp = fetch_labels(download_dir)
    with ThreadPoolExecutor(workers) as pool:
        for path in pool.map(lambda r: fetch(RAW_URL.format(roi=r["roi"]), download_dir / f"{r['roi']}.tiff"), rows):
            print(f"  {path.name}", flush=True)
    ds = out / NAME
    (ds / "imagesTr").mkdir(parents=True, exist_ok=True)
    (ds / "labelsTr").mkdir(parents=True, exist_ok=True)
    for r in rows:  # one ROI at a time: a 300 x 2000 x 2000 ROI and its masks take up to ~8 GB of memory
        build_case(r, zp, download_dir, ds)
    for name in ("dataset.json", "dataset_interbench.json", "cases.tsv", "README.md"):
        shutil.copy(HERE / name, ds / name)
    print(f"done: {ds}")
    return ds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=os.environ.get("INTERBENCH_DATA"),
                   help="datasets folder (default: $INTERBENCH_DATA)")
    p.add_argument("--download-dir", type=Path, default=None,
                   help="where the source files go (default: <out>/.downloads/EMPIAR-10478; delete it afterwards)")
    p.add_argument("--workers", type=int, default=2, help="parallel downloads")
    p.add_argument("--cases", nargs="*", default=None, help="only these cases or ROIs (names in cases.tsv)")
    a = p.parse_args()
    if a.out is None:
        p.error("--out or $INTERBENCH_DATA is required")
    out = Path(a.out)
    build(out, a.download_dir or out / ".downloads" / "EMPIAR-10478", a.workers, a.cases)


if __name__ == "__main__":
    main()
