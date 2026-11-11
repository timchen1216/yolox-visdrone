"""
Build the INT8 calibration set from the VisDrone *train* split.

Calibration only estimates activation ranges, so it must see the same input
distribution as inference. Preprocessing therefore calls YOLOX's own `preproc`
(the function ValTransform uses at eval time):
    BGR (cv2 default), aspect-preserving resize (INTER_LINEAR), top-left
    letterbox padded with 114, HWC -> CHW, float32 in 0..255 (no /255, no mean/std).

Val images are never used: calibrating on the test set leaks it into the
quantization scales and makes the INT8 AP look better than it really is.

Usage (env yolox-int8):
    python yolox-visdrone/scripts/make_calib.py --n 500 --seed 0
Outputs:
    weights/calib_500.npy   (N, 3, 800, 800) float32
    weights/calib_list.txt  the sampled file names, for reproducibility
"""
import argparse
import os
import random

import cv2
import numpy as np
from yolox.data.data_augment import preproc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", default=os.path.join(ROOT, "YOLOX", "datasets", "VisDrone", "train2017"))
    ap.add_argument("--val-dir", default=os.path.join(ROOT, "YOLOX", "datasets", "VisDrone", "val2017"))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=800)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "weights"))
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.img_dir) if f.lower().endswith(".jpg"))
    picked = sorted(random.Random(args.seed).sample(files, args.n))

    # Guard against leakage: no sampled name may exist in val.
    overlap = set(picked) & set(os.listdir(args.val_dir))
    assert not overlap, f"calibration images overlap val: {sorted(overlap)[:5]}"

    out_npy = os.path.join(args.out_dir, f"calib_{args.n}.npy")
    # open_memmap writes straight to disk, so the ~3.8 GB array never sits in RAM at once.
    arr = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.float32,
                                    shape=(args.n, 3, args.size, args.size))
    for i, f in enumerate(picked):
        img = cv2.imread(os.path.join(args.img_dir, f))
        arr[i], _ = preproc(img, (args.size, args.size))
    arr.flush()

    with open(os.path.join(args.out_dir, "calib_list.txt"), "w") as fh:
        fh.write("\n".join(picked) + "\n")

    print(f"{out_npy}: shape {arr.shape}, value range [{arr.min():.0f}, {arr.max():.0f}], "
          f"mean {arr.mean():.1f}; {len(picked)} train images, 0 overlap with val")


if __name__ == "__main__":
    main()
