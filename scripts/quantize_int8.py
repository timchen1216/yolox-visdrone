"""
INT8 post-training quantization with NVIDIA ModelOpt (explicit quantization).

ModelOpt runs the FP32 ONNX on the calibration set (ONNX Runtime), records the
activation range of every quantizable tensor, and inserts QuantizeLinear /
DequantizeLinear (Q/DQ) pairs carrying the scales into the graph. TensorRT then
reads the Q/DQ nodes and fuses them into INT8 kernels. Where layers are quantized
is fixed in the ONNX itself, instead of being left to the builder (implicit mode,
deprecated since TRT 10.1).

  weights:      per-channel symmetric scales, computed from the weights themselves
  activations:  per-tensor scales from calibration ('entropy' = KL-divergence
                clipping, 'max' = absolute max range)

Usage (env yolox-int8):
    python yolox-visdrone/scripts/quantize_int8.py --method entropy
    python yolox-visdrone/scripts/quantize_int8.py --method entropy --exclude stem head
Output: weights/yolox_s_visdrone_int8_<method>[_<excluded>].onnx
"""
import argparse
import os

import numpy as np
from modelopt.onnx.quantization import quantize

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Node-name regexes (confirmed from the exported ONNX graph) for mixed precision.
EXCLUDE_PRESETS = {
    # first conv: sees raw 0..255 pixels, only 12 input channels (Focus), tiny share of FLOPs
    "stem": [r"/backbone/backbone/stem/conv/conv/Conv"],
    # last 1x1 convs of the head: box regression / objectness / class logits
    "head": [r"/head/(cls|reg|obj)_preds\.\d+/Conv"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=os.path.join(ROOT, "weights", "yolox_s_visdrone.onnx"))
    ap.add_argument("--calib", default=os.path.join(ROOT, "weights", "calib_500.npy"))
    ap.add_argument("--method", choices=["entropy", "max"], default="entropy")
    ap.add_argument("--exclude", nargs="*", default=[], choices=list(EXCLUDE_PRESETS))
    ap.add_argument("--high-precision", choices=["fp16", "fp32"], default="fp16",
                    help="dtype written into the ONNX for ops that are not quantized")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    tag = args.method + ("_no-" + "-".join(args.exclude) if args.exclude else "")
    if args.high_precision == "fp32":
        tag += "_fp32rest"
    out = args.out or os.path.join(ROOT, "weights", f"yolox_s_visdrone_int8_{tag}.onnx")
    nodes_to_exclude = [p for k in args.exclude for p in EXCLUDE_PRESETS[k]] or None

    calib = np.load(args.calib, mmap_mode="r")
    print(f"calibration data {calib.shape}, method={args.method}, exclude={nodes_to_exclude}")

    quantize(
        onnx_path=args.onnx,
        quantize_mode="int8",
        calibration_data=calib,
        calibration_method=args.method,
        calibration_eps=["cuda:0", "cpu"],   # run calibration on the GPU through ORT's CUDA EP
        nodes_to_exclude=nodes_to_exclude,
        # Non-quantized ops (SiLU's Sigmoid*Mul, Concat, head tail) get this dtype in the ONNX.
        # Build with `trtexec --stronglyTyped`: TRT then follows these types exactly, so fp16
        # here is what makes them run in FP16 (the --fp16 flag is ignored when strongly typed).
        high_precision_dtype=args.high_precision,
        output_path=out,
    )
    print("saved", out)


if __name__ == "__main__":
    main()
