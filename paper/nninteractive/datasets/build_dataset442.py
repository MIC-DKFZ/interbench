"""Build Dataset442_Xing_human_liver_nuclei_32nm: the bundled nucleus labels plus their image crops at 32 nm.

    python paper/nninteractive/datasets/build_dataset442.py [--out $INTERBENCH_DATA] [--download-dir DIR]

The images are crops of the SBF-SEM volume of human liver in EMPIAR-13356 (597 sections of 20000 x 20000 px, uint16, 8
nm pixels, ~55 nm sections; one LZW-compressed TIFF per section with one row per strip). The three crops share the rows
1024-5119 of sections 206-461, so the script fetches exactly these rows of these 256 sections with HTTP range requests:
about 48 GB, which can take a day. It is resumable: the rows are processed in chunks of 1024 and every finished chunk is
kept in the download folder (about 1.5 GB in total), so a rerun continues where it stopped. Every chunk is reduced to 32
nm right away (block mean of 4 x 4 pixels, rounded), each crop is checked against the checksum of the image we
benchmarked (cases.tsv), and the dataset is written in nnU-Net layout to
``<out>/Dataset442_Xing_human_liver_nuclei_32nm`` (uint16, spacing (32, 32, 55) nm, origin at the centre of the first 4
x 4 block in source coordinates), next to the labels from this folder.

Needs ``pip install tifffile imagecodecs`` (to read the TIFF strip tables and decode the LZW rows).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent / "Dataset442_Xing_human_liver_nuclei_32nm"
NAME = HERE.name
URL = "https://ftp.ebi.ac.uk/empiar/world_availability/13356/data/humanliver_raw_images/humanliver_raw_{:03d}.tif"
HEADERS = {"User-Agent": "interbench-dataset-builder"}
NYX = 20000  # source slice size (px)
F = 4  # 8 nm -> 32 nm in x and y; sections stay as they are
CHUNK = 1024  # source rows per range request (~47 MB)
SPACING_XYZ_NM = (32.0, 32.0, 55.0)


def cases() -> list[dict]:
    with open(HERE / "cases.tsv") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        for k in ("z0", "z1", "y0", "y1", "x0", "x1", "n_targets"):
            r[k] = int(r[k])
        assert (r["y1"] - r["y0"]) % CHUNK == 0 and (r["x1"] - r["x0"]) % F == 0, r["case"]
    return rows


def http_get(url: str, start: int | None = None, stop: int | None = None, tries: int = 12) -> bytes:
    """GET (or a range GET of bytes [start, stop)) with retries; EBI now and then sends truncated bodies, error pages
    or 403s, which are retried."""
    headers = dict(HEADERS)
    if start is not None:
        headers["Range"] = f"bytes={start}-{stop - 1}"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=300) as r:
                data = r.read()
                if start is not None and (r.status != 206 or len(data) != stop - start):
                    raise OSError(f"range reply {r.status}, {len(data)} of {stop - start} bytes")
                n = r.headers.get("Content-Length")
                if n is not None and int(n) != len(data):
                    raise OSError(f"short body {len(data)} of {n} bytes")
            if b"<Error><Code>" in data[:4096]:
                raise OSError("error body")
            return data
        except Exception as e:  # network errors, truncated or error bodies
            if attempt == tries - 1:
                raise RuntimeError(f"{url} [{start}, {stop}) failed: {e}") from e
            time.sleep(min(120, 5 * 2 ** attempt))


def http_size(url: str) -> int:
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers=HEADERS, method="HEAD")
            with urllib.request.urlopen(req, timeout=300) as r:
                return int(r.headers["Content-Length"])
        except Exception as e:
            if attempt == 11:
                raise RuntimeError(f"{url}: {e}") from e
            time.sleep(min(120, 5 * 2 ** attempt))


class HttpFile:
    """A seekable read-only file over HTTP range requests (256 KB blocks), enough for tifffile to read the header and
    the strip tables of a section without downloading the image data."""

    block = 1 << 18

    def __init__(self, url: str):
        self.url, self.pos, self.cache, self.size = url, 0, {}, http_size(url)

    def _block(self, i: int) -> bytes:
        if i not in self.cache:
            start = i * self.block
            self.cache[i] = http_get(self.url, start, min(start + self.block, self.size))
        return self.cache[i]

    def read(self, n: int = -1) -> bytes:
        stop = self.size if n < 0 else min(self.pos + n, self.size)
        if stop <= self.pos:
            return b""
        a, b = self.pos // self.block, (stop - 1) // self.block
        data = b"".join(self._block(i) for i in range(a, b + 1))[self.pos - a * self.block: stop - a * self.block]
        self.pos = stop
        return data

    def seek(self, pos: int, whence: int = 0) -> int:
        self.pos = pos if whence == 0 else (self.pos + pos if whence == 1 else self.size + pos)
        return self.pos

    def tell(self) -> int:
        return self.pos

    def seekable(self) -> bool:
        return True


def strip_table(z: int):
    """Strip offsets, byte counts and the strip decoder of section z (one row per strip)."""
    try:
        import tifffile
        import imagecodecs  # noqa: F401  (tifffile decodes LZW with it)
    except ImportError as e:
        raise ImportError("build_dataset442.py needs tifffile and imagecodecs: pip install tifffile imagecodecs") from e
    with tifffile.TiffFile(HttpFile(URL.format(z))) as t:
        p = t.pages[0]
        if p.shape != (NYX, NYX) or p.dtype != np.uint16 or p.rowsperstrip != 1:
            raise ValueError(f"section {z}: {p.shape} {p.dtype}, {p.rowsperstrip} rows per strip")
        return np.asarray(p.dataoffsets), np.asarray(p.databytecounts), p.decode


def read_rows(z: int, y0: int, y1: int, table) -> np.ndarray:
    """Rows [y0, y1) of section z at 8 nm: one range request over their strips, LZW decoded row by row."""
    offs, counts, decode = table
    if not np.all(offs[y0 + 1:y1] == offs[y0:y1 - 1] + counts[y0:y1 - 1]):
        raise ValueError(f"section {z}: strips {y0}-{y1} not contiguous")
    data = http_get(URL.format(z), int(offs[y0]), int(offs[y1 - 1] + counts[y1 - 1]))
    out = np.empty((y1 - y0, NYX), np.uint16)
    for i in range(y0, y1):
        o = int(offs[i] - offs[y0])
        out[i - y0] = decode(data[o:o + int(counts[i])], i)[0].reshape(-1)
    return out


def block_mean(rows: np.ndarray, x0: int, x1: int) -> np.ndarray:
    """4 x 4 block mean of rows[:, x0:x1], rounded to uint16 (as the benchmark build)."""
    blk = rows[:, x0:x1].astype(np.float64)
    mean = blk.reshape(rows.shape[0] // F, F, (x1 - x0) // F, F).mean(axis=(1, 3))
    return np.clip(np.round(mean), 0, 65535).astype(np.uint16)


def chunk_path(download_dir: Path, case: str, z: int, c: int) -> Path:
    return download_dir / case / f"z{z:03d}_c{c}.npy"


def download(rows: list[dict], download_dir: Path, workers: int) -> None:
    """For every section of the crops: the 32 nm rows of every crop, one file per (crop, section, row chunk)."""
    bands: dict[tuple, list[dict]] = {}
    for r in rows:
        bands.setdefault((r["z0"], r["z1"], r["y0"], r["y1"]), []).append(r)
    jobs = []
    for (z0, z1, y0, y1), crops in bands.items():
        for z in range(z0, z1):
            todo = [c for c in range((y1 - y0) // CHUNK)
                    if not all(chunk_path(download_dir, r["case"], z, c).is_file() for r in crops)]
            if todo:
                jobs.append((z, y0, crops, todo))
    for r in rows:
        (download_dir / r["case"]).mkdir(parents=True, exist_ok=True)
    n_chunks = sum(len(j[3]) for j in jobs)
    print(f"{n_chunks} row chunks to download (~{n_chunks * 0.047:.1f} GB) to {download_dir}", flush=True)
    lock, done, t0 = threading.Lock(), [0], time.time()

    def one(job):
        z, y0, crops, todo = job
        table = strip_table(z)
        for c in todo:
            data = read_rows(z, y0 + c * CHUNK, y0 + (c + 1) * CHUNK, table)
            for r in crops:
                path = chunk_path(download_dir, r["case"], z, c)
                tmp = path.with_name(path.name + f".part{threading.get_ident()}.npy")
                np.save(tmp, block_mean(data, r["x0"], r["x1"]))
                os.replace(tmp, path)
            with lock:
                done[0] += 1
                if done[0] % 20 == 0 or done[0] == n_chunks:
                    rate = done[0] / (time.time() - t0) * 3600
                    print(f"  {done[0]}/{n_chunks} chunks ({rate:.0f} per hour)", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, jobs))


def assemble(r: dict, download_dir: Path) -> np.ndarray:
    rpc = CHUNK // F
    arr = np.empty((r["z1"] - r["z0"], (r["y1"] - r["y0"]) // F, (r["x1"] - r["x0"]) // F), np.uint16)
    for z in range(r["z0"], r["z1"]):
        for c in range((r["y1"] - r["y0"]) // CHUNK):
            arr[z - r["z0"], c * rpc:(c + 1) * rpc] = np.load(chunk_path(download_dir, r["case"], z, c))
    return arr


def write_image(arr: np.ndarray, r: dict, path: Path) -> None:
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing(SPACING_XYZ_NM)
    # the centre of the first 4 x 4 block of 8 nm pixels: + 1.5 px * 8 nm in x and y
    im.SetOrigin((r["x0"] * 8.0 + 12.0, r["y0"] * 8.0 + 12.0, r["z0"] * 55.0))
    sitk.WriteImage(im, str(path), useCompression=True)


def build(out: Path, download_dir: Path, workers: int, selected: list[str] | None = None) -> Path:
    rows = [r for r in cases() if not selected or r["case"] in selected]
    if selected and len(rows) != len(set(selected)):
        raise ValueError(f"unknown cases: {sorted(set(selected) - {r['case'] for r in rows})}")
    download(rows, download_dir, workers)
    ds = out / NAME
    (ds / "imagesTr").mkdir(parents=True, exist_ok=True)
    (ds / "labelsTr").mkdir(parents=True, exist_ok=True)
    for r in rows:
        arr = assemble(r, download_dir)
        md5 = hashlib.md5(arr.tobytes()).hexdigest()
        if md5 != r["image_md5"]:
            raise ValueError(f"{r['case']}: image checksum {md5}, expected {r['image_md5']} (source changed?)")
        write_image(arr, r, ds / "imagesTr" / f"{r['case']}_0000.nii.gz")
        shutil.copy(HERE / r["label_file"], ds / "labelsTr" / f"{r['case']}.nii.gz")
        print(f"  {r['case']}: {arr.shape}, checksum ok", flush=True)
    for name in ("dataset.json", "dataset_interbench.json", "cases.tsv", "README.md"):
        shutil.copy(HERE / name, ds / name)
    print(f"done: {ds}")
    return ds


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=os.environ.get("INTERBENCH_DATA"),
                   help="datasets folder (default: $INTERBENCH_DATA)")
    p.add_argument("--download-dir", type=Path, default=None,
                   help="where the 32 nm row chunks go (default: <out>/.downloads/EMPIAR-13356; delete it afterwards)")
    p.add_argument("--workers", type=int, default=8, help="sections downloaded in parallel")
    p.add_argument("--cases", nargs="*", default=None, help="only these crops (case names in cases.tsv)")
    a = p.parse_args()
    if a.out is None:
        p.error("--out or $INTERBENCH_DATA is required")
    out = Path(a.out)
    build(out, a.download_dir or out / ".downloads" / "EMPIAR-13356", a.workers, a.cases)


if __name__ == "__main__":
    main()
