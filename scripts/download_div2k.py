"""Download and unzip the DIV2K high-resolution images into data/DIV2K/.

    python scripts/download_div2k.py            # train (~3.5 GB) + valid (~0.4 GB)
    python scripts/download_div2k.py --valid-only

DIV2K is from Agustsson & Timofte, "NTIRE 2017 Challenge on Single Image
Super-Resolution: Dataset and Study", CVPR Workshops 2017. Check the terms of
use on https://data.vision.ee.ethz.ch/cvl/DIV2K/ before using the data.
The images are NOT redistributed in this repository.
"""
import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://data.vision.ee.ethz.ch/cvl/DIV2K/"
FILES = {"train": "DIV2K_train_HR.zip", "valid": "DIV2K_valid_HR.zip"}


def download(url, dest):
    def hook(blocks, bsize, total):
        if total > 0:
            done = min(blocks * bsize, total)
            sys.stdout.write(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB")
            sys.stdout.flush()
    urllib.request.urlretrieve(url, dest, hook)
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/DIV2K")
    ap.add_argument("--valid-only", action="store_true")
    args = ap.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    splits = ["valid"] if args.valid_only else ["train", "valid"]
    for s in splits:
        name = FILES[s]
        folder = root / name.replace(".zip", "")
        if folder.exists() and any(folder.iterdir()):
            print(f"{folder} already exists, skipping")
            continue
        zpath = root / name
        if not zpath.exists():
            print(f"downloading {BASE + name}")
            download(BASE + name, zpath)
        print(f"extracting {zpath}")
        with zipfile.ZipFile(zpath) as z:
            for m in z.namelist():  # refuse paths that would escape the data folder
                if m.startswith("/") or ".." in Path(m).parts:
                    raise RuntimeError(f"unsafe path in zip: {m}")
            z.extractall(root)
    print("done")


if __name__ == "__main__":
    main()
