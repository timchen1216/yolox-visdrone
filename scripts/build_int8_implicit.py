"""
INT8 engine via TensorRT *implicit* quantization (IInt8EntropyCalibrator2), the
fallback path when the ModelOpt Q/DQ + FP16 graph cannot be built.

Implicit mode: the ONNX stays plain FP32; the builder runs the calibration batches,
stores one activation scale per tensor (calibration cache), and then, with both
INT8 and FP16 flags set, picks per layer whichever precision is fastest. Deprecated
since TRT 10.1 but still functional in 10.16.

Usage (env yolox-int8):
    python yolox-visdrone/scripts/build_int8_implicit.py
Outputs: weights/yolox_s_visdrone_int8_implicit.engine, weights/int8_implicit.cache
"""
import argparse
import os

import numpy as np
import tensorrt as trt
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = os.path.join(ROOT, "weights")


class EntropyCalibrator(trt.IInt8EntropyCalibrator2):
    """Feeds calibration images one batch at a time from a memory-mapped .npy."""

    def __init__(self, npy, cache, batch=1):
        super().__init__()
        self.data = np.load(npy, mmap_mode="r")
        self.cache, self.batch, self.i = cache, batch, 0
        self.buf = torch.empty((batch, *self.data.shape[1:]), dtype=torch.float32, device="cuda")

    def get_batch_size(self):
        return self.batch

    def get_batch(self, names):
        if self.i + self.batch > len(self.data):
            return None  # signals end of calibration
        self.buf.copy_(torch.from_numpy(np.ascontiguousarray(self.data[self.i:self.i + self.batch])))
        self.i += self.batch
        return [self.buf.data_ptr()]

    def read_calibration_cache(self):
        if os.path.exists(self.cache):
            with open(self.cache, "rb") as f:
                return f.read()
        return None

    def write_calibration_cache(self, cache):
        with open(self.cache, "wb") as f:
            f.write(cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=os.path.join(W, "yolox_s_visdrone.onnx"))
    ap.add_argument("--calib", default=os.path.join(W, "calib_500.npy"))
    ap.add_argument("--cache", default=os.path.join(W, "int8_implicit.cache"))
    ap.add_argument("--out", default=os.path.join(W, "yolox_s_visdrone_int8_implicit.engine"))
    args = ap.parse_args()

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(args.onnx, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))

    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.INT8)
    config.set_flag(trt.BuilderFlag.FP16)  # layers without a fast INT8 kernel fall back to FP16
    config.int8_calibrator = EntropyCalibrator(args.calib, args.cache)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise SystemExit("engine build failed (see TensorRT errors above)")
    with open(args.out, "wb") as f:
        f.write(serialized)
    print(f"saved {args.out} ({os.path.getsize(args.out) / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
