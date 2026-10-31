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

* * *

## Analysis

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
    │   └── visdrone2coco.py  # VisDrone → COCO conversion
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

* * *

## Future Work

- **Tiled (sliced) inference** such as SAHI, to keep small objects at native resolution; must be weighed against the extra inference passes on an edge device
- **P2 detection head** (stride 4) for tiny objects
- **Higher input resolution** (e.g. 1024) and a speed/accuracy comparison
- **Vectorise SimOTA's per-GT `topk` loop** to speed up training on dense datasets
- **INT8 quantisation** with calibration on VisDrone images, checking the AP drop against FP16
- **Rebuild and benchmark on a Jetson** device (engines are tied to the GPU architecture)
- **Multi-object tracking** on VisDrone-MOT using this detector
