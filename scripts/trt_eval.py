"""
COCO evaluation of a TensorRT engine on VisDrone val.

Pipeline (kept identical to YOLOX's PyTorch eval so the only difference is the
numeric precision inside the engine):
  1. preprocess   yolox.data.data_augment.preproc (BGR, top-left letterbox 114, 0..255 float)
  2. engine       raw output [1, N, 5+C]; the ONNX was exported with decode_in_inference=False
  3. grid decode  xy = (xy + grid) * stride, wh = exp(wh) * stride   (= YOLOXHead.decode_outputs)
  4. NMS          yolox.utils.postprocess: score = obj * cls, conf >= 0.001, class-aware IoU 0.65
  5. COCO json    boxes / r (no pad offset: letterbox is top-left), xyxy -> xywh
  6. pycocotools  COCOeval bbox, plus per-class AP

Usage (env yolox-int8, any working directory):
    python yolox-visdrone/scripts/trt_eval.py --engine weights/yolox_s_visdrone_fp16.engine
    python yolox-visdrone/scripts/trt_eval.py --engine ... --parity 20   # raw-output check vs ONNX Runtime FP32
"""
import argparse
import contextlib
import io
import json
import os
import time

import cv2
import numpy as np
import tensorrt as trt
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from yolox.data.data_augment import preproc
from yolox.utils import postprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "YOLOX", "datasets", "VisDrone")
STRIDES = (8, 16, 32)
TRT2TORCH = {trt.float32: torch.float32, trt.float16: torch.float16,
             trt.int8: torch.int8, trt.int32: torch.int32}


class TRTModel:
    """Runs a TensorRT engine with torch CUDA tensors as I/O buffers (no pycuda needed)."""

    def __init__(self, path):
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.bufs = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = TRT2TORCH[self.engine.get_tensor_dtype(name)]
            mode = self.engine.get_tensor_mode(name)
            # Buffers are allocated once and reused: fixed addresses, like a CUDA Graph deployment.
            self.bufs[name] = torch.empty(shape, dtype=dtype, device="cuda")
            self.ctx.set_tensor_address(name, self.bufs[name].data_ptr())
            if mode == trt.TensorIOMode.INPUT:
                self.in_name = name
            else:
                self.out_name = name
        self.stream = torch.cuda.Stream()

    def io_desc(self):
        return {n: (tuple(b.shape), str(b.dtype)) for n, b in self.bufs.items()}

    def __call__(self, x):
        with torch.cuda.stream(self.stream):
            self.bufs[self.in_name].copy_(x)  # cast to engine input dtype if needed
            self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return self.bufs[self.out_name].float()


def make_grids(h, w, device):
    grids, strides = [], []
    for s in STRIDES:
        yv, xv = torch.meshgrid(torch.arange(h // s), torch.arange(w // s), indexing="ij")
        g = torch.stack((xv, yv), 2).view(1, -1, 2)  # (x, y) order, row-major: same as the head
        grids.append(g)
        strides.append(torch.full((1, g.shape[1], 1), s))
    return torch.cat(grids, 1).float().to(device), torch.cat(strides, 1).float().to(device)


def decode(raw, grids, strides):
    out = raw.clone()
    out[..., 0:2] = (raw[..., 0:2] + grids) * strides
    out[..., 2:4] = torch.exp(raw[..., 2:4]) * strides
    return out  # cx, cy, w, h, obj, cls...  (obj/cls already sigmoided inside the model)


def per_class_ap(coco_eval, coco_gt):
    # precision: [T(iou), R(recall), K(class), A(area), M(maxDets)]; area 'all', maxDets 100
    prec = coco_eval.eval["precision"]
    res = {}
    for k, cat_id in enumerate(coco_eval.params.catIds):
        p = prec[:, :, k, 0, -1]
        name = coco_gt.cats[int(cat_id)]["name"]  # catIds may be numpy ints
        res[name] = float(p[p > -1].mean() * 100) if (p > -1).any() else float("nan")
    return res


def parity(model, files, img_dir, size, onnx_path, n):
    """Compare raw engine output to ONNX Runtime FP32 on n images (before any decode/NMS)."""
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    diffs, coss = [], []
    for f in files[:n]:
        x, _ = preproc(cv2.imread(os.path.join(img_dir, f)), size)
        ref = sess.run(None, {sess.get_inputs()[0].name: x[None]})[0]
        out = model(torch.from_numpy(x[None]).cuda()).cpu().numpy()
        diffs.append(np.abs(out - ref).max())
        a, b = out.ravel().astype(np.float64), ref.ravel().astype(np.float64)
        coss.append(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"parity vs ORT FP32 on {n} imgs: max|diff| mean {np.mean(diffs):.4f} (worst {np.max(diffs):.4f}), "
          f"cosine mean {np.mean(coss):.6f} (worst {np.min(coss):.6f})")
    return {"max_abs_diff_mean": float(np.mean(diffs)), "cosine_min": float(np.min(coss))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--ann", default=os.path.join(DATA, "annotations", "instances_val2017.json"))
    ap.add_argument("--img-dir", default=os.path.join(DATA, "val2017"))
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--nms", type=float, default=0.65)
    ap.add_argument("--parity", type=int, default=0, help="N images for raw-output check vs ORT FP32")
    ap.add_argument("--onnx", default=os.path.join(ROOT, "weights", "yolox_s_visdrone.onnx"))
    ap.add_argument("--out", default=None, help="metrics json (default: next to the engine)")
    args = ap.parse_args()

    model = TRTModel(args.engine)
    print("engine I/O:", model.io_desc())
    in_shape = model.bufs[model.in_name].shape
    size = (in_shape[2], in_shape[3])
    num_classes = model.bufs[model.out_name].shape[2] - 5
    grids, strides = make_grids(*size, "cuda")

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(args.ann)
    class_ids = sorted(coco_gt.getCatIds())  # model class index k -> COCO category id
    img_ids = sorted(coco_gt.getImgIds())

    dets, t_model = [], 0.0
    for img_id in img_ids:
        info = coco_gt.loadImgs(img_id)[0]
        img = cv2.imread(os.path.join(args.img_dir, info["file_name"]))
        x, r = preproc(img, size)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw = model(torch.from_numpy(x[None]).cuda())
        t_model += time.perf_counter() - t0
        out = postprocess(decode(raw, grids, strides), num_classes, args.conf, args.nms)[0]
        if out is None:
            continue
        out = out.cpu().numpy()
        boxes = out[:, :4] / r
        boxes[:, 2:] -= boxes[:, :2]  # xyxy -> xywh
        scores = out[:, 4] * out[:, 5]
        for b, s, c in zip(boxes, scores, out[:, 6]):
            dets.append({"image_id": img_id, "category_id": class_ids[int(c)],
                         "bbox": [round(float(v), 2) for v in b], "score": round(float(s), 5)})

    print(f"{len(img_ids)} images, {len(dets)} detections, engine call (incl. H2D/D2H, sync) "
          f"{t_model / len(img_ids) * 1000:.2f} ms/img")

    coco_dt = coco_gt.loadRes(dets)
    ev = COCOeval(coco_gt, coco_dt, "bbox")
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    keys = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100",
            "AR_small", "AR_medium", "AR_large"]
    metrics = {k: round(float(v) * 100, 2) for k, v in zip(keys, ev.stats)}
    metrics["per_class_AP"] = {k: round(v, 2) for k, v in per_class_ap(ev, coco_gt).items()}

    print("\nper-class AP:")
    for k, v in metrics["per_class_AP"].items():
        print(f"  {k:<16} {v:5.1f}")

    if args.parity:
        files = [coco_gt.loadImgs(i)[0]["file_name"] for i in img_ids]
        metrics["parity"] = parity(model, files, args.img_dir, size, args.onnx, args.parity)

    out_path = args.out or os.path.splitext(args.engine)[0] + "_eval.json"
    with open(out_path, "w") as f:
        json.dump({"engine": os.path.basename(args.engine), **metrics}, f, indent=2)
    with open(os.path.splitext(out_path)[0] + "_dets.json", "w") as f:
        json.dump(dets, f)
    print(f"\nsaved {out_path}")


if __name__ == "__main__":
    main()
