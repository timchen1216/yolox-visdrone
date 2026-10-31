"""
Convert VisDrone2019-DET to COCO format for YOLOX.

Output layout (what YOLOX's COCODataset expects):
  <out>/train2017/*.jpg
  <out>/val2017/*.jpg
  <out>/annotations/instances_train2017.json
  <out>/annotations/instances_val2017.json

VisDrone line format:
  bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion
  category 0 = ignored region, 11 = others, 1..10 = real classes

Usage:
  python visdrone2coco.py --root /path/to/VisDrone --out datasets/VisDrone --vis 5
"""
import argparse
import json
import os

import cv2
from tqdm import tqdm

CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor",
]

SPLITS = {
    "train2017": "VisDrone2019-DET-train",
    "val2017": "VisDrone2019-DET-val",
}


def convert_split(src_dir, dst_img_dir, ann_out, mask_ignored, vis_n, vis_dir):
    img_dir = os.path.join(src_dir, "images")
    ann_dir = os.path.join(src_dir, "annotations")
    os.makedirs(dst_img_dir, exist_ok=True)

    images, annotations = [], []
    ann_id = 1
    n_ignored = 0
    files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".jpg"))

    for img_id, fname in enumerate(tqdm(files, desc=os.path.basename(src_dir)), 1):
        img = cv2.imread(os.path.join(img_dir, fname))
        h, w = img.shape[:2]
        boxes = []

        txt = os.path.join(ann_dir, os.path.splitext(fname)[0] + ".txt")
        with open(txt) as f:
            for line in f:
                vals = [v for v in line.strip().split(",") if v.strip() != ""]
                if len(vals) < 6:
                    continue
                x, y, bw, bh, _score, cat = map(int, vals[:6])

                # clip to image
                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(w, x + bw), min(h, y + bh)
                bw, bh = x2 - x1, y2 - y1
                if bw <= 0 or bh <= 0:
                    continue

                if cat == 0:  # ignored region: paint gray so it is not a false negative
                    if mask_ignored:
                        img[y1:y2, x1:x2] = 114
                    n_ignored += 1
                    continue
                if cat == 11:  # "others"
                    continue

                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat,  # 1..10
                    "bbox": [x1, y1, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                })
                boxes.append((x1, y1, x2, y2, cat))
                ann_id += 1

        cv2.imwrite(os.path.join(dst_img_dir, fname), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        images.append({"id": img_id, "file_name": fname, "width": w, "height": h})

        if img_id <= vis_n:
            os.makedirs(vis_dir, exist_ok=True)
            v = img.copy()
            for x1, y1, x2, y2, c in boxes:
                cv2.rectangle(v, (x1, y1), (x2, y2), (0, 255, 0), 1)
                cv2.putText(v, CLASSES[c - 1], (x1, max(0, y1 - 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            cv2.imwrite(os.path.join(vis_dir, fname), v)

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)],
    }
    os.makedirs(os.path.dirname(ann_out), exist_ok=True)
    with open(ann_out, "w") as f:
        json.dump(coco, f)

    print(f"{ann_out}: {len(images)} images, {len(annotations)} boxes, "
          f"{n_ignored} ignored regions")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True,
                    help="folder containing VisDrone2019-DET-train / -val")
    ap.add_argument("--out", default="datasets/VisDrone")
    ap.add_argument("--no-mask", action="store_true",
                    help="do not gray out ignored regions")
    ap.add_argument("--vis", type=int, default=0,
                    help="save N images with drawn boxes for a sanity check")
    args = ap.parse_args()

    for split, folder in SPLITS.items():
        convert_split(
            src_dir=os.path.join(args.root, folder),
            dst_img_dir=os.path.join(args.out, split),
            ann_out=os.path.join(args.out, "annotations", f"instances_{split}.json"),
            mask_ignored=not args.no_mask,
            vis_n=args.vis,
            vis_dir=os.path.join(args.out, "vis", split),
        )


if __name__ == "__main__":
    main()
