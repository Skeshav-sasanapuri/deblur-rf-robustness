"""Convert DIV2K HR images to grayscale .npy files (fast loading for training).

    python scripts/prepare_data.py

Reads data/DIV2K/DIV2K_{train,valid}_HR and writes data/DIV2K_gray/{train,valid}.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deblur.data import gray_to_npy  # noqa: E402


def main():
    for split in ["train", "valid"]:
        src = Path(f"data/DIV2K/DIV2K_{split}_HR")
        files = gray_to_npy(src, f"data/DIV2K_gray/{split}")
        print(f"{split}: {len(files)} images")


if __name__ == "__main__":
    main()
