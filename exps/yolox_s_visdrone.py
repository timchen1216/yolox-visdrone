#!/usr/bin/env python3
# YOLOX-S fine-tuned on VisDrone2019-DET (10 classes)
# Put this file at: YOLOX/exps/custom/yolox_s_visdrone.py
import os

from yolox.exp import Exp as MyExp


class Exp(MyExp):
    def __init__(self):
        super().__init__()
        # ---- model: YOLOX-S ----
        self.depth = 0.33
        self.width = 0.50
        self.num_classes = 10
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]

        # ---- data ----
        self.data_dir = "datasets/VisDrone"           # relative to YOLOX root
        self.train_ann = "instances_train2017.json"   # under data_dir/annotations/
        self.val_ann = "instances_val2017.json"
        self.data_num_workers = 4

        # VisDrone has many tiny objects, so use a larger input than 640.
        # If you run out of GPU memory, drop to (640, 640) or lower batch size.
        self.input_size = (800, 800)
        self.test_size = (800, 800)
        self.multiscale_range = 3   # train sizes vary around input_size (x32 steps)

        # ---- augmentation ----
        self.mosaic_prob = 1.0
        self.mixup_prob = 0.5
        self.mosaic_scale = (0.5, 1.5)

        # ---- schedule (short fine-tune) ----
        self.max_epoch = 20
        self.enable_mixup = False   
        self.no_aug_epochs = 5      # last 5 epochs without mosaic/mixup
        self.warmup_epochs = 1
        self.eval_interval = 5
        self.print_interval = 50

        # ---- eval ----
        self.test_conf = 0.001
        self.nmsthre = 0.65
