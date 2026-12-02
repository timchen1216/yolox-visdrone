"""
Before vs after fine-tuning: evaluate the COCO-pretrained YOLOX-S (zero-shot) and the
VisDrone fine-tuned YOLOX-S on VisDrone val with the SAME protocol.

The COCO model has no van / tricycle / awning-tricycle classes, so both models are scored
on the 6 classes the two label sets share:

    merged class   VisDrone GT            COCO prediction    fine-tuned prediction
    person         pedestrian + people    person             pedestrian, people
    bicycle        bicycle                bicycle            bicycle
    car            car + van              car                car, van
    truck          truck                  truck              truck
    bus            bus                    bus                bus
    motor          motor                  motorcycle         motor

tricycle / awning-tricycle GT boxes become "don't care" regions (iscrowd=1, copied into
every merged class): a detection on one is neither TP nor FP, whatever class it predicts.
This is the same idea as VisDrone's ignored regions. All other COCO classes are dropped.
After the class mapping, NMS is re-run per merged class (IoU 0.65), so a car+van double
detection from the fine-tuned model does not count as a false positive.

Run from the YOLOX/ folder (env yolox-deploy):
    # 0) pipeline check: fine-tuned model, original 10 classes -> should reproduce AP 21.7
    python ../yolox-visdrone/scripts/eval_baseline.py --model finetuned --no-merge
    # 1) before: COCO weights, zero-shot
    python ../yolox-visdrone/scripts/eval_baseline.py --model coco --tsize 800
    python ../yolox-visdrone/scripts/eval_baseline.py --model coco --tsize 640   # its native size
    # 2) after: fine-tuned, same 6 merged classes
    python ../yolox-visdrone/scripts/eval_baseline.py --model finetuned
"""
import argparse
import contextlib
import copy
import io
import json
import os

import cv2
import torch
import torchvision
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from yolox.data.data_augment import preproc
from yolox.exp import get_exp
from yolox.utils import postprocess

HERE = os.path.dirname(os.path.abspath(__file__))
EXP_FILE = os.path.join(HERE, "..", "exps", "yolox_s_visdrone.py")

MERGED = ["person", "bicycle", "car", "truck", "bus", "motor"]  # merged category id = index + 1
# VisDrone category id (1..10) -> merged id; None = don't-care region
VD2M = {1: 1, 2: 1, 3: 2, 4: 3, 5: 3, 6: 4, 7: None, 8: None, 9: 5, 10: 6}
# COCO class index (0..79) -> merged id; others dropped
COCO2M = {0: 1, 1: 2, 2: 3, 7: 4, 5: 5, 3: 6}
# fine-tuned class index (0..9) -> merged id
FT2M = {k - 1: v for k, v in VD2M.items() if v is not None}


def build_model(which, ckpt):
    exp = get_exp(None, "yolox-s") if which == "coco" else get_exp(EXP_FILE, None)
    model = exp.get_model().cuda().eval()
    # weights_only=False: our own checkpoints store a numpy scalar (see README Issues)
    state = torch.load(ckpt, map_location="cuda", weights_only=False)
    model.load_state_dict(state["model"])
    return model, exp.num_classes


def merged_gt(coco_gt):
    """Rewrite the 10-class GT into the 6 merged classes plus don't-care boxes."""
    d = copy.deepcopy(coco_gt.dataset)
    anns, nid = [], 1
    for a in d["annotations"]:
        m = VD2M[a["category_id"]]
        targets = [m] if m is not None else range(1, len(MERGED) + 1)
        for c in targets:
            anns.append({**a, "id": nid, "category_id": c,
                         "iscrowd": 0 if m is not None else 1})
            nid += 1
    d["annotations"] = anns
    d["categories"] = [{"id": i + 1, "name": n} for i, n in enumerate(MERGED)]
    gt = COCO()
    with contextlib.redirect_stdout(io.StringIO()):
        gt.dataset = d
        gt.createIndex()
    return gt


def per_class_ap(ev, gt):
    prec = ev.eval["precision"]  # [iou, recall, class, area, maxDets]
    res = {}
    for k, cid in enumerate(ev.params.catIds):
        p = prec[:, :, k, 0, -1]
        res[gt.cats[int(cid)]["name"]] = round(float(p[p > -1].mean() * 100), 2)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["coco", "finetuned"], required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--tsize", type=int, default=800)
    ap.add_argument("--no-merge", action="store_true", help="fine-tuned only: original 10 classes")
    ap.add_argument("--data", default="datasets/VisDrone")
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--nms", type=float, default=0.65)
    args = ap.parse_args()
    if args.no_merge and args.model == "coco":
        ap.error("--no-merge only makes sense for the fine-tuned model")

    ckpt = args.ckpt or ("../weights/yolox_s.pth" if args.model == "coco"
                         else "YOLOX_outputs/yolox_s_visdrone/best_ckpt.pth")
    model, num_classes = build_model(args.model, ckpt)
    cls_map = None if args.no_merge else (COCO2M if args.model == "coco" else FT2M)

    with contextlib.redirect_stdout(io.StringIO()):
        gt10 = COCO(os.path.join(args.data, "annotations", "instances_val2017.json"))
    gt = gt10 if args.no_merge else merged_gt(gt10)
    img_dir = os.path.join(args.data, "val2017")
    size = (args.tsize, args.tsize)

    dets = []
    with torch.no_grad():
        for img_id in sorted(gt.getImgIds()):
            info = gt.loadImgs(img_id)[0]
            x, r = preproc(cv2.imread(os.path.join(img_dir, info["file_name"])), size)
            out = model(torch.from_numpy(x[None]).cuda())
            out = postprocess(out, num_classes, args.conf, args.nms)[0]
            if out is None:
                continue
            boxes, scores, cls = out[:, :4] / r, out[:, 4] * out[:, 5], out[:, 6].long()
            if cls_map is None:
                cat = cls + 1
            else:
                lut = torch.zeros(num_classes, dtype=torch.long, device=cls.device)
                for k, v in cls_map.items():
                    lut[k] = v
                cat = lut[cls]
                keep = cat > 0
                boxes, scores, cat = boxes[keep], scores[keep], cat[keep]
                keep = torchvision.ops.batched_nms(boxes, scores, cat, args.nms)
                boxes, scores, cat = boxes[keep], scores[keep], cat[keep]
            boxes[:, 2:] -= boxes[:, :2]  # xyxy -> xywh
            for b, s, c in zip(boxes.tolist(), scores.tolist(), cat.tolist()):
                dets.append({"image_id": img_id, "category_id": int(c),
                             "bbox": [round(v, 2) for v in b], "score": round(s, 5)})

    tag = f"{args.model}_{args.tsize}" + ("_10cls" if args.no_merge else "_6cls")
    print(f"[{tag}] {len(dets)} detections")
    ev = COCOeval(gt, gt.loadRes(dets), "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100",
            "AR_small", "AR_medium", "AR_large"]
    metrics = {k: round(float(v) * 100, 2) for k, v in zip(keys, ev.stats)}
    metrics["per_class_AP"] = per_class_ap(ev, gt)
    print("\nper-class AP:")
    for k, v in metrics["per_class_AP"].items():
        print(f"  {k:<16} {v:5.1f}")

    os.makedirs("YOLOX_outputs/baseline", exist_ok=True)
    path = f"YOLOX_outputs/baseline/{tag}.json"
    with open(path, "w") as f:
        json.dump({"model": args.model, "ckpt": ckpt, "tsize": args.tsize, **metrics}, f, indent=2)
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
