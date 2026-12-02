# YOLOX-S Fine-tuning on VisDrone

Fine-tuning a COCO-pretrained **YOLOX-S** on the **VisDrone2019-DET** drone dataset, analysing where the detector succeeds and fails on small, dense aerial objects, then deploying the result with **TensorRT FP16 + CUDA Graph**.

The deployment pipeline is the one built in [yolox-deploy](https://github.com/timchen1216/yolox-deploy); this repo covers the training side: data preparation, training, evaluation and analysis.

![detection result](results/demo.jpg)

* * *

## Results

YOLOX-S (8.94M params), input 800×800, 20 epochs from COCO weights, single RTX 5070 Ti, about 1 hour of training. Evaluated on VisDrone2019-DET **val** (548 images) with COCO metrics.

### Accuracy over training

| Epoch | AP | AP50 | AP75 | AP_small | AP_medium | AP_large | AR@100 |
|------:|---:|-----:|-----:|---------:|----------:|---------:|-------:|
| 10 | 17.0 | 33.8 | 15.5 | 10.0 | 24.9 | 38.5 | 30.2 |
| 15 | 21.5 | 38.5 | 20.4 | 12.4 | 32.3 | 50.5 | 34.9 |
| **20 (final)** | **21.7** | **38.7** | **20.9** | **12.4** | **32.5** | **49.5** | **35.0** |

### Before vs after fine-tuning

The COCO-pretrained YOLOX-S has no `van`, `tricycle` or `awning-tricycle` class, so both models are scored on the 6 classes the two label sets share (`scripts/eval_baseline.py`): `pedestrian` + `people` → person, `car` + `van` → car, `bicycle`, `truck`, `bus`, `motor` (COCO `motorcycle`). `tricycle` / `awning-tricycle` boxes become don't-care regions, so a detection on them is neither TP nor FP. NMS is re-run after the class mapping. The script reproduces the fine-tuned 10-class AP (21.71 vs 21.7) before any merging.

| Model | Input | AP | AP50 | AP75 | AP_small | AP_medium | AP_large | AR@100 | AR_small |
|-------|------:|---:|-----:|-----:|---------:|----------:|---------:|-------:|---------:|
| COCO weights (zero-shot) | 640 | 9.0 | 16.3 | 8.5 | 3.0 | 14.9 | 52.6 | 18.1 | 6.3 |
| COCO weights (zero-shot) | 800 | 11.8 | 20.9 | 11.4 | 5.1 | 18.9 | 56.2 | 22.5 | 10.8 |
| **Fine-tuned** | 800 | **26.2** | **46.8** | **24.8** | **14.9** | **38.2** | **59.9** | **36.7** | **24.2** |

Per-class AP (6 merged classes, 800):

| Class | COCO | Fine-tuned | Gain |
|-------|-----:|-----------:|-----:|
| car | 33.6 | 53.5 | +19.9 |
| bus | 13.9 | 33.2 | +19.4 |
| truck | 6.0 | 22.6 | +16.6 |
| motor | 5.0 | 20.7 | +15.7 |
| person | 10.3 | 20.4 | +10.2 |
| bicycle | 1.8 | 6.4 | +4.6 |

The 6-class numbers are higher than the 10-class ones (26.2 vs 21.7) because the two hardest classes are excluded and confusable pairs are merged; compare rows within this table only.

### Per-class AP (final)

| Class | AP | Class | AP |
|-------|---:|-------|---:|
| car | 52.5 | motor | 19.9 |
| bus | 33.0 | pedestrian | 19.5 |
| van | 27.7 | people | 13.9 |
| truck | 22.4 | tricycle | 13.7 |
| awning-tricycle | 7.9 | bicycle | 6.2 |

### Deployment speed (TensorRT, batch 1)

| Model | Input | Backend | GPU compute (ms) | Incl. H2D/D2H (ms) |
|-------|-------|---------|-----------------:|-------------------:|
| YOLOX-S COCO (from yolox-deploy) | 640 | TRT FP16 | 1.18 | 1.33 |
| YOLOX-S COCO (from yolox-deploy) | 640 | TRT FP16 + CUDA Graph | 0.61 | 0.75 |
| **YOLOX-S VisDrone** | 800 | TRT FP16 | 1.30 | 1.45 |
| **YOLOX-S VisDrone** | 800 | **TRT FP16 + CUDA Graph** | **0.81** | **0.97** |

Mean values from `trtexec`. Model time only; preprocessing, box decoding and NMS run outside the engine.

### INT8 post-training quantization

Calibration: 500 random **train** images (seed 0, list in `scripts/calib_list.txt`), preprocessed with YOLOX's own `preproc` so the calibration input distribution matches inference exactly. Accuracy is measured on the engines themselves with `scripts/trt_eval.py` (same decode and NMS as YOLOX's PyTorch eval). Speed is from `trtexec`; both engines were re-measured in the same session.

| Engine | Non-INT8 layers | Build | GPU compute (ms) | + CUDA Graph (ms) | AP | AP50 | AP_small | Output cosine vs FP32 | Size |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| FP16 | FP16 | ✅ | 1.298 | **0.791** | **21.72** | 38.72 | 12.50 | 0.999995 | 18.3 MiB |
| INT8 explicit (ModelOpt Q/DQ, entropy) | FP32 | ✅ | 1.293 | **0.784** | 20.90 | 38.22 | 11.86 | 0.963 | 13.3 MiB |
| INT8 explicit (ModelOpt Q/DQ, entropy) | FP16 | ❌ Myelin error | – | – | – | – | – | – | – |
| INT8 implicit (`IInt8EntropyCalibrator2`) | FP16 | ❌ Myelin error | – | – | – | – | – | – | – |

The FP16 engine evaluated through TensorRT reproduces the PyTorch AP (21.72 vs 21.7), which validates the evaluation script before comparing INT8. "Output cosine" compares raw engine output with ONNX Runtime FP32 on 20 val images.

Per-class AP, FP16 → INT8 (FP32 non-quantized layers):

| Class | FP16 | INT8 | Δ | Class | FP16 | INT8 | Δ |
|-------|-----:|-----:|--:|-------|-----:|-----:|--:|
| car | 52.46 | 50.84 | −1.62 | motor | 19.86 | 18.92 | −0.94 |
| bus | 33.39 | 32.08 | −1.31 | tricycle | 13.63 | 12.76 | −0.87 |
| van | 27.80 | 27.11 | −0.69 | people | 14.00 | 13.41 | −0.59 |
| truck | 22.26 | 21.27 | −0.99 | bicycle | 6.26 | 5.94 | −0.32 |
| pedestrian | 19.63 | 18.88 | −0.75 | awning-tricycle | 7.95 | 7.83 | −0.12 |

* * *

## Analysis

**0. Fine-tuning closes a domain gap, and the gap is mostly about small objects.** On the shared classes, fine-tuning raises AP from 11.8 to 26.2 at the same 800 input. The gain is uneven by size: AP_small nearly triples (5.1 → 14.9) and AP_medium doubles (18.9 → 38.2), but AP_large barely moves (56.2 → 59.9), and the COCO model even has slightly higher AR_large (68.2 vs 66.7). Large objects in VisDrone, such as a bus filling part of the frame, already look like COCO objects. Small ones are seen from above, a few pixels wide, in crowds, which COCO rarely contains. Resolution alone is not the answer: moving the COCO model from 640 to 800 adds only 2.7 AP, while fine-tuning at 800 adds 14.4. Vehicle classes gain the most (+16 to +20); `person` gains less (+10), since a pedestrian seen from directly above is only a head and shoulders.

**1. Small objects are the bottleneck.** AP_small (12.4) is a quarter of AP_large (49.5). From epoch 10 to 15, AP_large rose by 12 points but AP_small by only 2.4, so longer training mainly helps objects that are already easy. A 1920×1080 frame resized to 800 shrinks every object by about 0.42×, so a 30-pixel motorbike reaches the network at roughly 12 pixels, only one or two cells on the stride-8 feature map. Improving small objects needs more resolution or a finer feature level, not more epochs.

**2. The model finds objects but localises them loosely.** AP50 (38.7) is almost twice AP75 (20.9). For a tiny box, a 2-pixel offset already costs a large fraction of IoU, so strict IoU thresholds hit small objects hardest.

**3. Per-class results follow data volume, size and visual ambiguity.**
- `car` is best: most annotations and relatively large.
- `bicycle` and `awning-tricycle` are worst: rare, small, and `awning-tricycle` differs from `tricycle` only by its canopy.
- `people` scores below `pedestrian`. In VisDrone, `pedestrian` is a person standing or walking and `people` is a person riding or sitting; the two look alike from above and riders are partly occluded by their vehicle.

**4. `maxDets=100` is not what limits recall.** VisDrone val averages about 70 objects per image and crowded frames exceed 100, so the COCO default of 100 detections per image looked like a possible cap on recall. Re-evaluating with `maxDets=500`:

| maxDets | AP50 | AP75 | AR (all) | AR_small |
|--------:|-----:|-----:|---------:|---------:|
| 100 | 38.7 | 20.9 | 35.0 | 23.0 |
| 500 | 38.9 | 20.8 | 35.5 | 23.5 |

AR rose by only 0.5, so the missed objects are mostly never detected rather than detected and then cut off. This rules out the evaluation setting and points back to the model's small-object capacity.

**5. Training loss is a poor progress signal here; AP is the one to watch.** Total loss dropped quickly in the first epochs (7.2 → about 4.7 by epoch 5) and then fluctuated between 4.5 and 5.0, while val AP still rose from 17.0 (epoch 10) to 21.5 (epoch 15). Mosaic batches vary widely in difficulty (an empty highway vs. a packed street) and the input size changes every 10 iterations, so per-iteration loss is noisy. The final 5 epochs without mosaic added only 0.2 AP, suggesting the model was close to converged for this resolution and schedule.

**6. Deployment: the same launch-bound pattern as in yolox-deploy.** Without CUDA Graph, enqueue time (1.33 ms) exceeds GPU compute time (1.30 ms) and `trtexec` warns that throughput is bound by enqueue. CUDA Graph cuts enqueue to about 0.005 ms and GPU compute to 0.81 ms. Going from 640 to 800 raises compute by 1.56× (about 26.8 → 41.8 GFLOPs) but latency only by 1.33×: at batch 1 a small model does not saturate the GPU's 70 SMs, so part of the extra work uses otherwise idle capacity. H2D time rose by 1.5×, matching the pixel ratio (800² / 640² = 1.56).

**7. INT8: the build that works is no faster than FP16, and the faster combination does not build.** Explicit quantization (ModelOpt inserts Q/DQ nodes carrying the calibrated scales into the ONNX) was chosen over TensorRT's implicit calibrator, which is deprecated since TRT 10.1. With explicit Q/DQ, the placement of INT8 layers is fixed by the graph rather than left to the builder. Two findings:
- *Only INT8 + FP32 builds.* The non-quantized ops (every SiLU's Sigmoid×Mul, Concat, Resize, the head's tail) then run in FP32. These element-wise layers are memory-bound and move twice the bytes of FP16, which cancels what the convolutions gain from INT8. At batch 1 the small convolutions do not saturate the GPU anyway. Result: 0.784 vs 0.791 ms with CUDA Graph, i.e. no speed-up, for −0.82 AP.
- *INT8 + FP16 fails inside TensorRT's Myelin graph compiler* (see Issues), both with ModelOpt Q/DQ and with the implicit calibrator, whose ONNX has no Q/DQ nodes at all. So the cause is not the ModelOpt graph but TRT 10.16's handling of INT8 activations mixed with FP16 layers on this network and GPU. Bisection: weights-only Q/DQ builds and a single activation Q/DQ builds. The first activation Q/DQ that breaks the build is the one after a CSP block's Concat (`dark2.1/conv3` input), but removing all of those is not enough.

On accuracy, the largest per-class drops are `car` (−1.6) and `bus` (−1.3), not the small, rare classes. Their high AP depends on precise boxes at strict IoU, which is where quantization error in box regression shows. `bicycle` and `awning-tricycle` already score only 6–8 AP, because the model mostly fails to detect them at all. With so few instances, their small deltas are within noise and do not prove robustness.

* * *

## Data Preparation

`scripts/visdrone2coco.py` converts VisDrone annotations to the COCO layout YOLOX expects.

VisDrone stores one `.txt` per image with lines `x, y, w, h, score, category, truncation, occlusion`:

| Category | Handling |
|----------|----------|
| 1–10 (pedestrian … motor) | kept as COCO categories 1–10 |
| 0 (ignored region) | **painted gray (114)** in the image, no box |
| 11 (others) | dropped |

Ignored regions are areas the annotators left unlabelled because they are too dense or too small, yet they still contain real objects. Leaving them untouched would teach the model to treat those objects as background, and detections there would count as false positives at evaluation time. Masking them with the same gray value YOLOX uses for padding removes them from both training and evaluation. Boxes are also clipped to the image so no coordinates are negative or zero-sized.

| Split | Images | Boxes | Ignored regions |
|-------|-------:|------:|----------------:|
| train | 6,471 | 343,204 | 8,811 |
| val | 548 | 38,759 | 1,378 |

`--vis N` draws the converted boxes on the first N images of each split. This is worth checking before training: a wrong conversion does not show up clearly in the loss curve.

* * *

## Training Configuration

`exps/yolox_s_visdrone.py`, starting from the official COCO `yolox_s.pth`. The 80-class classification layers do not match the 10-class head and are skipped automatically when the checkpoint loads; every other layer is reused.

| Setting | Value | Reason |
|---------|-------|--------|
| Input size | 800×800 (multiscale ±3×32) | VisDrone objects are tiny; 640 loses more detail |
| Epochs | 20 (last 5 without mosaic) | Fine-tuning from COCO converges quickly |
| Mosaic | on | Standard YOLOX augmentation |
| MixUp | **off** | Overlaying two dense VisDrone images multiplies the box count per sample, slowing label assignment for little benefit in a short schedule |
| Batch size | 16, FP16 | Fits in about 6.4 GB of GPU memory |

### Training speed notes

The first run reported 2.5 s/iter and an 8.5-hour ETA. `data_time` was about 0.02 s, so data loading was not the bottleneck. Two changes brought it down:

- **Dropped `-o` (occupy).** YOLOX's `-o` flag pre-allocates a large block of GPU memory. Reported memory fell from 13 GB to 5.5 GB after removing it.
- **Turned off MixUp and cut epochs from 30 to 20.**

After warm-up, iterations settled at about 0.33 s. The early iterations were slow mainly because of cuDNN autotuning: with `cudnn.benchmark` on and multiscale training changing the input size every 10 iterations, every new size triggers a fresh algorithm search until each size has been seen once. The same effect appeared at evaluation time (34 ms/img forward on the first eval in a new process, about 3 ms/img afterwards), which is why benchmarks must include warm-up runs.

A secondary cost on this dataset is SimOTA label assignment. Its cost matrix scales with the number of ground-truth boxes, and the official implementation runs a per-GT `topk` in a Python loop. COCO averages about 7 boxes per image; a VisDrone mosaic can hold several hundred.

* * *

## Environment

| Item | Version |
|------|---------|
| OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 5070 Ti 16 GB (Blackwell) |
| Python | 3.10 (conda) |
| PyTorch | 2.11.0+cu128 |
| TensorRT | 10.16.1 |

Same environment as [yolox-deploy](https://github.com/timchen1216/yolox-deploy).

* * *

## Project Structure

```
yolo_deploy/
├── YOLOX/                    # official repo (cloned separately, not tracked)
│   ├── datasets/VisDrone/    # converted dataset (not tracked)
│   └── YOLOX_outputs/        # checkpoints and logs (not tracked)
├── weights/                  # .pth / .onnx / .engine (not tracked)
└── yolox-visdrone/           # this repo
    ├── scripts/
    │   ├── visdrone2coco.py        # VisDrone → COCO conversion
    │   ├── eval_baseline.py        # before vs after fine-tuning on the 6 shared classes
    │   ├── trt_eval.py             # COCO eval of a TensorRT engine (+ raw-output parity vs ORT)
    │   ├── make_calib.py           # INT8 calibration set from train
    │   ├── calib_list.txt          # the 500 sampled calibration images
    │   ├── quantize_int8.py        # ModelOpt explicit Q/DQ PTQ
    │   └── build_int8_implicit.py  # implicit-calibrator INT8 engine (fallback)
    ├── exps/
    │   └── yolox_s_visdrone.py
    ├── results/
    └── README.md
```

* * *

## Reproduce

All commands run from the `YOLOX/` folder with the conda environment active.

### 1. Convert the dataset

Download VisDrone2019-DET train and val, then:

```bash
pip install pycocotools tqdm opencv-python
python ../yolox-visdrone/scripts/visdrone2coco.py --root path/to/VisDrone --out datasets/VisDrone --vis 5
```

### 2. Train

```bash
python tools/train.py -f ../yolox-visdrone/exps/yolox_s_visdrone.py -d 1 -b 16 --fp16 -c ../weights/yolox_s.pth
```

Resume after an interruption (do not pass `-c`, or training restarts from the COCO weights):

```bash
python tools/train.py -f ../yolox-visdrone/exps/yolox_s_visdrone.py -d 1 -b 16 --fp16 --resume
```

### 3. Evaluate

```bash
python tools/eval.py -f ../yolox-visdrone/exps/yolox_s_visdrone.py -c YOLOX_outputs/yolox_s_visdrone/best_ckpt.pth -b 16 -d 1 --conf 0.001 --fp16 --fuse
```

Before vs after fine-tuning (6 shared classes):

```bash
python ../yolox-visdrone/scripts/eval_baseline.py --model finetuned --no-merge   # check: reproduces 10-class AP 21.7
python ../yolox-visdrone/scripts/eval_baseline.py --model coco --tsize 640
python ../yolox-visdrone/scripts/eval_baseline.py --model coco --tsize 800
python ../yolox-visdrone/scripts/eval_baseline.py --model finetuned
```

### 4. Demo

Replace `COCO_CLASSES` with the VisDrone class names where `tools/demo.py` builds the `Predictor` (see Issues), then:

```bash
python tools/demo.py image -f ../yolox-visdrone/exps/yolox_s_visdrone.py -c YOLOX_outputs/yolox_s_visdrone/best_ckpt.pth --path <image> --conf 0.3 --nms 0.45 --tsize 800 --save_result --device gpu
```

### 5. Export and benchmark

```bash
python tools/export_onnx.py --output-name ../weights/yolox_s_visdrone.onnx -f ../yolox-visdrone/exps/yolox_s_visdrone.py -c YOLOX_outputs/yolox_s_visdrone/best_ckpt.pth

trtexec --onnx=../weights/yolox_s_visdrone.onnx --saveEngine=../weights/yolox_s_visdrone_fp16.engine --fp16
trtexec --loadEngine=../weights/yolox_s_visdrone_fp16.engine --useCudaGraph
```

ONNX output: `[1, 13125, 15]`, where 13125 = 100² + 50² + 25² grid points (strides 8 / 16 / 32 at 800×800) and 15 = 4 box offsets + 1 objectness + 10 class scores.

### 6. INT8 and engine evaluation

These steps run in a separate env, because ModelOpt pins an older onnxruntime-gpu. Paths are resolved from the script location, so run them from `yolo_deploy/`:

```bash
conda create -n yolox-int8 --clone yolox-deploy -y && conda activate yolox-int8
pip install C:\TensorRT-10.16.1.11\python\tensorrt-10.16.1.11-cp310-none-win_amd64.whl "nvidia-modelopt[onnx]"

python yolox-visdrone/scripts/trt_eval.py --engine weights/yolox_s_visdrone_fp16.engine --parity 20   # FP16 baseline
python yolox-visdrone/scripts/make_calib.py --n 500 --seed 0
python yolox-visdrone/scripts/quantize_int8.py --method entropy --high-precision fp32
trtexec --onnx=weights/yolox_s_visdrone_int8_entropy_fp32rest.onnx --saveEngine=weights/yolox_s_visdrone_int8_entropy_fp32rest.engine --stronglyTyped
python yolox-visdrone/scripts/trt_eval.py --engine weights/yolox_s_visdrone_int8_entropy_fp32rest.engine --parity 20
```

`quantize_int8.py --high-precision fp16` and `build_int8_implicit.py` reproduce the Myelin build error described in Issues.

* * *

## Issues Encountered

| Problem | Cause | Fix |
|---------|-------|-----|
| Training crashed at the first evaluation: `Command 'where cl' returned non-zero exit status 1` | YOLOX's fast COCO evaluator is a C++ extension JIT-compiled on first use, which needs the MSVC compiler (`cl.exe`) on `PATH` | In `yolox/evaluators/coco_evaluator.py`, import `COCOeval` from `pycocotools.cocoeval` directly. Same AP, slightly slower |
| `UnpicklingError: Weights only load failed ... numpy._core.multiarray.scalar` when loading a trained checkpoint | PyTorch 2.6 changed `torch.load` to `weights_only=True` by default; YOLOX checkpoints also store the best AP as a numpy scalar. The official COCO weights do not, so they load fine | Pass `weights_only=False` to `torch.load` in `tools/eval.py`, `tools/demo.py` and `tools/export_onnx.py` (only for checkpoints you trained yourself) |
| Demo labels show COCO class names | `tools/demo.py` hard-codes `COCO_CLASSES` | Define the 10 VisDrone class names and pass them to the `Predictor` |
| 2.5 s/iter and 13 GB GPU memory at the start of training | `-o` pre-allocates GPU memory, plus cuDNN autotuning for each new multiscale input size | Drop `-o`; the autotuning cost disappears once every input size has been seen |
| `trtexec` not found in a new terminal | `PATH` set with `set` lasts only for that terminal session | Re-run `set PATH=<TensorRT>\bin;<TensorRT>\lib;%PATH%`, or add it to the system environment variables |
| pycocotools prints `-1.000` for overall AP when `maxDets` is changed | Its summary hard-codes `maxDets=100` for the first line | Average the per-class AP table instead |
| INT8 engine build fails: `MyelinCheckException ... utils.cpp:4054: CHECK(0) failed`, `Could not find any implementation for node {ForeignNode[...]}` | TRT 10.16 Myelin fails to compile this network when INT8 activations and FP16 layers coexist (explicit Q/DQ with FP16 scales, or implicit calibrator with `--int8 --fp16`). Weights-only Q/DQ, a single activation Q/DQ, or INT8 + FP32 all build. The first trigger found was the Q/DQ after the CSP Concat (`conv3` input), but not the only one | Not resolved. Workaround: Q/DQ ONNX with FP32 non-quantized ops (`high_precision_dtype=fp32`) + `--stronglyTyped` builds, but runs no faster than FP16 |
| `--fp16` has no effect on a Q/DQ model built with `--stronglyTyped` | Strongly typed networks take every tensor's precision from the ONNX types | Set the non-quantized dtype in the ONNX itself (ModelOpt `high_precision_dtype`) |
| `pip install nvidia-modelopt[onnx]` downgrades onnxruntime-gpu 1.23.2 → 1.22.0 | ModelOpt pins its ORT version | Install into a cloned env (`conda create -n yolox-int8 --clone yolox-deploy`) |

* * *

## Future Work

- **Tiled (sliced) inference** such as SAHI, to keep small objects at native resolution; must be weighed against the extra inference passes on an edge device
- **P2 detection head** (stride 4) for tiny objects
- **Higher input resolution** (e.g. 1024) and a speed/accuracy comparison
- **Vectorise SimOTA's per-GT `topk` loop** to speed up training on dense datasets
- [x] ~~**INT8 quantisation** with calibration on VisDrone images, checking the AP drop against FP16~~. Done (see [INT8 post-training quantization](#int8-post-training-quantization)). INT8 + FP32 costs −0.8 AP for no speed-up. INT8 + FP16 is blocked by a TensorRT 10.16 Myelin build error. Worth retrying on another TensorRT version or GPU.
- **Rebuild and benchmark on a Jetson** device (engines are tied to the GPU architecture)
- **Multi-object tracking** on VisDrone-MOT using this detector